"""v0 en PyTorch (encodeur frequentiel + precodeur v2 inp="norm" + 2e passe phase 15) avec emplacements de
quantification ART (quantificateurs LSQ du labo, mMIMO-ART-FPGA), et comptage d'energie (Moons v5).

Reecriture de :
    models/delay_domain.py  DelayEstimator (banded, oversample 2)      -> torch_port.models.DelayEstimator
    models/gram_precoder.py GramPrecoder(inp="norm", triangular_g)    -> torch_port.models.PairPrecoder
    models/refine.py        RefineNet._delta_from                      -> RefinePass (ici)
Les blocs sont recalcules ici (memes poids, memes operations) pour inserer un quantificateur devant chaque
operande de produit sans poids appris (option --qprod d'art_stecath, etendue a la passe et a l'encodeur).
Sans quantificateur installe, la sortie est celle de Keras (controle : torch_port/art_v0.py --check).

Politique v0 (experiments/dense_curves_dec1.py) : la 2e passe n'est appliquee que si snr > 20 dB.

Conventions de quantification (choix documentes, voir FINDINGS) :
  * couches denses : QuanLinear du labo (poids 1-8 bits, activations 2-8 bits, LSQ a bits appris) ;
  * produits sans poids : LSQ 2-8 bits sur chaque operande (complexes : meme echelle Re / Im) ;
  * IDFT / DFT de l'encodeur : matrices constantes quantifiees comme des poids (LSQ 1-8 bits) ;
  * NON quantifie (flottant, non compte -- meme convention que l'audit pour LN / GELU / rsqrt / log) :
    LayerNorm, GELU, softmax, normalisations par utilisateur (rsqrt, log de la puissance relative),
    normalisation de puissance de W ;
  * chemin lineaire du signal dans l'encodeur (pilotes y, retards g, g filtre, avant la DFT) : exposant de
    bloc par utilisateur (puissance de 2 tiree de la puissance des pilotes, un decalage), car les puissances
    reelles s'etalent sur ~60 dB entre utilisateurs d'un meme tirage (mediane 26 dB) : une seule echelle
    LSQ ecraserait les utilisateurs faibles. Le reste de l'encodeur (flux residuel, attention) a une
    dynamique bornee (dominee par biais + position + log-puissance) : LSQ a echelle unique.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from torch_port.models import DelayEstimator, PairPrecoder, TriangularBlock, _cplx, _real, normalize_power

F_SC, K_U, M_A, D_P, H_P = 612, 4, 8, 16, 32


class RefinePass(nn.Module):
    """2e passe (models/refine.py) : init (10 caracteristiques par paire), 4 blocs triangulaires, lecture."""

    def __init__(self, d=D_P, hidden=H_P, layers=4):
        super().__init__()
        self.init = nn.Linear(10, 2 * d)
        self.blocks = nn.ModuleList([TriangularBlock(d, hidden) for _ in range(layers)])
        self.read = nn.Linear(2 * d, 2)


def _normp(w):
    """normalize_power avec plancher (un C quantifie tout a zero donnerait 0/0 = NaN a l'entrainement)."""
    p = (w.abs() ** 2).sum(dim=(-2, -1), keepdim=True)
    return w / torch.sqrt(p.clamp_min(1e-20)).to(w.dtype)


def rate_per_sample(h, w, nv):
    """h [N,K,M], w [N,M,K], nv [N] -> debit somme [N] (bps/Hz), comme train.rate_per_sample."""
    p = (h @ w).abs() ** 2
    sig = torch.diagonal(p, dim1=-2, dim2=-1)
    sinr = sig / (p.sum(-1) - sig + nv[:, None])
    return torch.log2(1 + sinr).sum(-1)


class V0(nn.Module):
    def __init__(self):
        super().__init__()
        self.estimator = DelayEstimator(F_SC, K_U, M_A, d=32)
        self.precoder = PairPrecoder(D_P, H_P, 8, inp="norm")
        self.refine = RefinePass()
        self.qp = nn.ModuleDict()        # quantificateurs d'operandes de produits (nom -> LsqQuan)
        self.qwc = nn.ModuleDict()       # quantificateurs des matrices constantes IDFT / DFT

    # ---------------------------------------------------------------- quantification
    def qz(self, name, z):
        q = self.qp[name] if name in self.qp else None
        if q is None:
            return z
        return torch.complex(q(z.real), q(z.imag)) if z.is_complex() else q(z)

    def qc(self, name, z):
        q = self.qwc[name] if name in self.qwc else None
        return z if q is None else torch.complex(q(z.real), q(z.imag))

    # ---------------------------------------------------------------- encodeur
    def _block(self, i, blk, x):
        N, T, _ = x.shape
        dh = blk.d // blk.heads
        q, k, v = (t.reshape(N, T, blk.heads, dh).transpose(1, 2) for t in blk.qkv(blk.ln1(x)).split(blk.d, -1))
        a = torch.softmax(self.qz(f"enc{i}_q", q) @ self.qz(f"enc{i}_k", k).transpose(-1, -2) / dh ** 0.5, dim=-1)
        o = self.qz(f"enc{i}_att", a) @ self.qz(f"enc{i}_v", v)
        x = x + blk.out(o.transpose(1, 2).reshape(N, T, blk.d))
        return x + blk.ffn2(Fn.gelu(blk.ffn1(blk.ln2(x))))

    def qzu(self, name, z, r):
        """Quantification a exposant de bloc PAR UTILISATEUR (chemin lineaire du signal de l'encodeur) :
        z / r quantifie puis remis a l'echelle, r = 2^round(log2(rms des pilotes de l'utilisateur)) (un
        decalage). Identite sans quantificateur."""
        return self.qz(name, z / r) * r                    # r puissance de 2 : exact en flottant

    def encode(self, h_ls):
        """[B, F, K, M] LS -> h^ [B, F, K, M] (meme calcul que DelayEstimator.forward)."""
        est = self.estimator
        B, K, T = h_ls.shape[0], est.K, est.T
        hk = h_ls.permute(0, 2, 1, 3)
        y = torch.stack([hk[:, k, est.pilot_idx[k]] for k in range(K)], 1)            # [B, K, N, M]
        rms = torch.sqrt((y.abs() ** 2).mean(dim=(2, 3), keepdim=True)).detach()
        r = torch.exp2(torch.round(torch.log2(rms.clamp_min(1e-30)))).to(y.dtype)     # [B, K, 1, 1]
        g = torch.einsum("ktn,bknm->bktm", self.qc("idft", est.idft), self.qzu("y", y, r))
        g = self.qzu("g", g, r)
        p = (g.abs() ** 2).mean(-1, keepdim=True)
        feats = torch.cat([g.real, g.imag, torch.log(p + 1e-9) / 10.0], -1)
        x = est.embed(feats.reshape(B * K, T, -1)) + est.pos.weight[None]
        for i, blk in enumerate(est.blocks):
            x = self._block(i, blk, x)
        o = est.gain(x).reshape(B, K, T, 6)
        c0 = torch.complex(torch.sigmoid(o[..., 0]), o[..., 1])
        cm, cp = torch.complex(o[..., 2], o[..., 3]), torch.complex(o[..., 4], o[..., 5])
        c0, cm, cp = self.qz("coef", c0), self.qz("coef", cm), self.qz("coef", cp)
        g_hat = c0[..., None] * g + cm[..., None] * torch.roll(g, 1, 2) + cp[..., None] * torch.roll(g, -1, 2)
        return torch.einsum("ft,bktm->bfkm", self.qc("dft", est.dft), self.qzu("ghat", g_hat, r))

    # ---------------------------------------------------------------- precodeur + passe
    def _tri(self, tag, i, blk, e, ef):
        x = torch.cat([blk.norm(_real(e)), ef], -1)
        a = self.qz(f"{tag}{i}_a", _cplx(blk.a(x)))
        b = self.qz(f"{tag}{i}_b", _cplx(blk.b(x)))
        m = torch.einsum("njlc,nlkc->njkc", a, b) / e.shape[1]
        return e + _cplx(blk.f2(Fn.gelu(blk.f1(torch.cat([x, _real(m)], -1)))))

    def _trunk(self, tag, mod, f, ef):
        e = _cplx(mod.init(f))
        for i, blk in enumerate(mod.blocks):
            e = self._tri(tag, i, blk, e, ef)
        return _cplx(mod.read(_real(e)))[..., 0]

    def precode(self, h, snr_db, policy=True):
        """h [N, K, M] (sortie de l'encodeur), snr_db [N] -> (W v0 [N, M, K], W v2 seul, W v2+passe).
        policy=True : W v0 = passe si snr > 20, v2 sinon."""
        pre = self.precoder
        hp, extra = pre.prepare(h)                          # normalisation par utilisateur (flottant)
        hq = self.qz("h", hp)
        g = hq @ hq.conj().transpose(-1, -2)                # produit G
        K = g.shape[1]
        ef = torch.stack([g.real, g.imag, g.abs()], -1)
        eye = torch.eye(K, device=g.device).expand(g.shape)[..., None]
        snr = (snr_db / 10.0)[:, None, None, None].expand(*g.shape, 1)
        c1 = self._trunk("p", pre, torch.cat([ef, eye, snr, extra], -1), ef)
        w1 = hq.conj().transpose(-1, -2) @ self.qz("c1", c1)               # produit W1 = h~^H C1
        pw = (w1.abs() ** 2).sum(dim=(-2, -1), keepdim=True)
        w1n = w1 / torch.sqrt(pw.clamp_min(1e-30)).to(w1.dtype)
        ee = hq @ self.qz("w1n", w1n)                                      # produit E = h~ W1n
        f2 = torch.cat([ef, eye, snr, extra, torch.stack([ee.real, ee.imag, ee.abs()], -1)], -1)
        c2 = c1 + self._trunk("r", self.refine, f2, ef)
        w2 = hq.conj().transpose(-1, -2) @ self.qz("c2", c2)               # produit W2 = h~^H C2
        wa, wb = _normp(w1), _normp(w2)
        if not policy:
            return None, wa, wb
        return torch.where((snr_db > 20)[:, None, None], wb, wa), wa, wb

    def forward(self, h_ls, snr_db):
        B = h_ls.shape[0]
        h = self.encode(h_ls)
        w = self.precode(h.reshape(B * F_SC, K_U, M_A), snr_db.repeat_interleave(F_SC))[0]
        return w.reshape(B, F_SC, M_A, K_U)


def load_v0(path):
    """Poids exportes par torch_port/export_v0.py (noyaux Keras [in, out])."""
    net = V0()
    z = np.load(path)
    sd = {}
    for k in z.files:
        v = torch.tensor(z[k])
        sd[k] = v.T.contiguous() if k.endswith(".weight") and v.ndim == 2 and not k.endswith("pos.weight") else v
    missing, unexpected = net.load_state_dict(sd, strict=False)
    missing = [m for m in missing if not m.endswith(("pilot_idx", "idft", "dft"))]
    assert not missing and not unexpected, (missing, unexpected)
    return net


# ==================================================================== quantification ART
def install_quantizers(net, LsqQuan, QuanLinear, which=("precoder", "refine"), wmax=8):
    """Remplace les nn.Linear des modules `which` par QuanLinear (labo) et installe les quantificateurs de
    produits correspondants. Renvoie (qs, prods) : {nom couche: (q_w, q_a)}, {nom produit: [quantificateurs]}."""
    qs = {}
    for top in which:
        mod0 = getattr(net, top)
        for name, mod in list(mod0.named_modules()):
            for cname, child in list(mod.named_children()):
                if type(child) is nn.Linear:
                    full = f"{top}.{name}.{cname}" if name else f"{top}.{cname}"
                    qw = LsqQuan(bit=wmax, min_bit=1, max_bit=wmax)
                    qa = LsqQuan(bit=8, min_bit=2, max_bit=8, all_positive=False)
                    setattr(mod, cname, QuanLinear(child, quan_w_fn=qw, quan_a_fn=qa))
                    qs[full] = (qw, qa)
    mk = lambda: LsqQuan(bit=8, min_bit=2, max_bit=8, all_positive=False)
    names = []
    if "precoder" in which:
        names += ["h", "c1"] + [f"p{i}_{s}" for i in range(len(net.precoder.blocks)) for s in "ab"]
    if "refine" in which:
        names += ["w1n", "c2"] + [f"r{i}_{s}" for i in range(len(net.refine.blocks)) for s in "ab"]
    if "estimator" in which:
        names += ["y", "g", "coef", "ghat"] + [f"enc{i}_{s}" for i in range(len(net.estimator.blocks))
                                               for s in ("q", "k", "att", "v")]
        for c in ("idft", "dft"):
            net.qwc[c] = LsqQuan(bit=wmax, min_bit=1, max_bit=wmax)
            m = getattr(net.estimator, c)
            net.qwc[c].init_from(torch.cat([m.real.flatten(), m.imag.flatten()])[None])
    for n in names:
        net.qp[n] = mk()
    return qs, names


def collect_stats(net, run):
    """A appeler AVANT install_quantizers, en flottant : moyenne |x| a l'entree de chaque nn.Linear et de
    chaque operande de produit (nom de net.qz). run() fait passer quelques lots."""
    stats, hooks = {}, []
    for full, mod in net.named_modules():
        if isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(
                lambda m, i, o, n=full: stats.setdefault(n, []).append(i[0].detach().abs().mean().item())))

    def spy(name, z):
        stats.setdefault(name, []).append((torch.cat([z.real.flatten(), z.imag.flatten()]) if z.is_complex()
                                           else z.flatten()).abs().mean().item())
        return z
    net.qz = spy
    with torch.no_grad():
        run()
    del net.qz
    for hk in hooks:
        hk.remove()
    return {k: float(np.mean(v)) for k, v in stats.items()}


def set_scales(net, qs, names, stats):
    """Echelle initiale des activations / operandes : moyenne |x| * 2 / sqrt(255), comme le labo."""
    dev = next(net.parameters()).device
    sc = lambda v: nn.Parameter(torch.tensor(v * 2 / 255 ** 0.5, device=dev))
    for full, (qw, qa) in qs.items():
        qa.s = sc(stats[full])
    for n in names:
        net.qp[n].s = sc(stats[n])


def bit_values(qs, names, net, hard=True, ceil_pass=None):
    """{cle: bits} : 'couche.w', 'couche.a', noms de produits, 'idft', 'dft'. hard : arrondi vers le haut
    detache ; sinon ceil_pass (gradient direct, pour la perte d'energie)."""
    f = (lambda b: b.detach().ceil()) if hard else ceil_pass
    out = {}
    for n, (qw, qa) in qs.items():
        out[f"{n}.w"], out[f"{n}.a"] = f(qw.bit), f(qa.bit)
    for n in names:
        out[n] = f(net.qp[n].bit)
    for n in net.qwc:
        out[n] = f(net.qwc[n].bit)
    return out


# ==================================================================== comptage (MAC, poids, activations)
def linear_counts(net, top, tokens):
    out = {}
    for name, mod in getattr(net, top).named_modules():
        if isinstance(mod, nn.Linear):
            nw = mod.in_features * mod.out_features + (mod.out_features if mod.bias is not None else 0)
            out[f"{top}.{name}"] = (tokens * mod.in_features * mod.out_features, nw, tokens * mod.out_features)
    return out


def counts(net, fft=True):
    """{groupe: {nom: (MAC, poids, activations, bits_key)}} ; groupes 'enc' (PAR BANDE, K utilisateurs),
    'base' et 'refine' (PAR SC). bits_key : (cle q_w, cle q_a) dans le dict de bits ('const:16' = fixe)."""
    K, M, d = K_U, M_A, D_P
    T2 = K * K
    base = {n: (*v, (n + ".w", n + ".a")) for n, v in linear_counts(net, "precoder", T2).items()}
    base["prod.G"] = (4 * K * K * M, 0, 2 * K * K, ("h", "h"))
    base["prod.W1"] = (4 * M * K * K, 0, 2 * M * K, ("c1", "h"))
    for i in range(len(net.precoder.blocks)):
        base[f"prod.p{i}"] = (4 * K ** 3 * d, 0, 2 * K * K * d, (f"p{i}_a", f"p{i}_b"))
    ref = {n: (*v, (n + ".w", n + ".a")) for n, v in linear_counts(net, "refine", T2).items()}
    ref["prod.E"] = (4 * K * K * M, 0, 2 * K * K, ("w1n", "h"))
    ref["prod.W2"] = (4 * M * K * K, 0, 2 * M * K, ("c2", "h"))
    for i in range(len(net.refine.blocks)):
        ref[f"prod.r{i}"] = (4 * K ** 3 * d, 0, 2 * K * K * d, (f"r{i}_a", f"r{i}_b"))
    est = net.estimator
    T, N, F, O = est.T, F_SC // K, F_SC, 2
    enc = {n: (K * v[0], v[1], K * v[2], (n + ".w", n + ".a")) for n, v in linear_counts(net, "estimator", T).items()}
    for i, blk in enumerate(est.blocks):
        enc[f"prod.enc{i}.qk"] = (K * T * T * blk.d, 0, K * blk.heads * T * T, (f"enc{i}_q", f"enc{i}_k"))
        enc[f"prod.enc{i}.av"] = (K * T * T * blk.d, 0, K * T * blk.d, (f"enc{i}_att", f"enc{i}_v"))
    flen = lambda n: 2 * n * math.log2(n)
    if fft:
        enc["prod.idft"] = (K * M * flen(O * N), K * O * N, K * 2 * T * M, ("idft", "y"))
        enc["prod.dft"] = (K * M * flen(O * F), O * F, K * 2 * F * M, ("dft", "ghat"))
    else:
        enc["prod.idft"] = (K * 4 * T * N * M, K * 2 * T * N, K * 2 * T * M, ("idft", "y"))
        enc["prod.dft"] = (K * 4 * F * T * M, 2 * F * T, K * 2 * F * M, ("dft", "ghat"))
    enc["prod.filtre"] = (K * 12 * M * T, 0, K * 2 * M * T, ("coef", "g"))
    return {"enc": enc, "base": base, "refine": ref}


def group_energy(group, bits, energy_fn, plus=0.0, default=32.0):
    """Somme des energies d'un groupe. bits : {cle: b} ; cle absente (partie flottante) -> default bits ;
    energy_fn(mac, w, a, qw, qa). plus = 1 : convention b+1 bits signes de l'audit (LSQ borne a
    +-(2^b - 1)), appliquee aux seuls bits appris."""
    e = 0.0
    for n, (mac, w, a, (kw, ka)) in group.items():
        qw = bits[kw] + plus if kw in bits else default
        qa = bits[ka] + plus if ka in bits else default
        e = e + energy_fn(mac, w, a, qw, qa)
    return e
