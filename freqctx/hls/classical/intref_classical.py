"""Reference ENTIERE de RZF et de R-WMMSE (WMMSE en forme Gram, Zhao et al. 2023) : exactement les calculs du C++ HLS
(hls/classical/gen.py ecrit le C++ et les tables a partir des memes parametres). Meme algorithme que
torch_port/fixedpoint_classical.py (variante 'peruser', retenue) ecrit en entiers :

  * virgule flottante par bloc : valeur = m * 2^e, mantisse m sur b bits signes (|m| <= 2^(b-1) - 1, saturation
    symetrique), exposant entier (EMIN pour un bloc nul). Normalisation d'un bloc = longueur binaire du max de
    max(|Re|, |Im|) puis decalage arrondi (rnd_shift : au plus proche, vers le haut) : le max occupe b - 1 bits ;
  * produits exacts (2b bits) ; sommes de termes d'exposants differents : alignement sur l'exposant max avec
    GB bits de garde (decalage a droite par troncature, plafonne), puis normalisation ;
  * H normalise par utilisateur (h'_k = mantisse / 2^15, la puissance par utilisateur passe dans le bruit
    nu_k = N0 / d_k^2) ; G' = h' h'^H une fois par SC, exposant par colonne ; G' aussi aligne sur un exposant
    unique (decalages <= 10 bits, exacts) pour les produits G C ;
  * equilibrage de Jacobi : B'' = U^H (G' + diag) U en virgule fixe Q1.(b-2) (diagonale ~ 1) ; LDL^H avec V = L D,
    colonnes de L et V a exposant de bloc ; inverse triangulaire unitaire par lignes ; X = L^-H D^-1 L^-1
    (exposant par colonne) ; reciproques et rsqrt : table de 256 valeurs + un tour de Newton, aucune division ;
  * RZF : rho = rsqrt(G'_kk + K nu_k), C' = diag(rho) X diag(rho) D^-1 ; WMMSE : initialise par RZF, puis I
    iterations en forme Gram (T = G' C carre avec C, garde : puissance <= 0 -> on garde l'iteree precedente) ;
  * normalisation de puissance en forme Gram (tr C^H G' C, rsqrt) ; sortie W = h'^H C en virgule fixe
    (FO bits fractionnaires, |W| <= 1).

    python -m hls.classical.intref_classical --n 20000 --bits 13 14 15 16
"""
import argparse
import json
import os
import time

import numpy as np

K, M = 4, 64
EMIN = -4096                     # exposant d'un bloc nul (ne domine jamais un alignement)
SCAP = 62                        # plafond des decalages (int64)
TBL = 8                          # bits d'index des tables (256 valeurs)
I64 = np.int64


def bitlen(a):
    """Longueur binaire (0 pour 0) de a >= 0, exacte."""
    x = np.asarray(a, dtype=I64).copy()
    n = np.zeros(x.shape, dtype=I64)
    for s in (32, 16, 8, 4, 2, 1):
        m = x >= (I64(1) << s)
        n += np.where(m, s, 0)
        x = np.where(m, x >> s, x)
    return n + (x > 0)


def rnd_shift(x, s):
    """round(x / 2^s) (au plus proche, vers le haut) pour s > 0, x * 2^-s pour s <= 0 ; s scalaire ou tableau."""
    x = np.asarray(x, dtype=I64)
    s = np.asarray(s, dtype=I64)
    sp = np.clip(s, 1, SCAP)
    r = (x + (I64(1) << (sp - 1))) >> sp
    left = x << np.clip(-s, 0, SCAP)
    return np.where(s > 0, np.where(s > SCAP, 0, r), left)


def fshift(x, s):
    """floor(x / 2^s), s >= 0 (plafonne)."""
    return np.asarray(x, dtype=I64) >> np.minimum(np.asarray(s, dtype=I64), SCAP)


class Fx:
    """Arithmetique a exposant de bloc sur b bits, vectorisee sur les echantillons (axe 0)."""

    def __init__(self, b, gb=3, fo=None):
        assert 10 <= b <= 18
        self.b, self.B, self.GB = b, b - 1, gb
        self.FN = b - 2                                          # Newton : Q.(b-2)
        self.FB = b - 2                                          # B'' : Q1.(b-2)
        self.FO = fo if fo is not None else b + 2                # sortie W : FO bits fractionnaires
        self.WO = self.FO + 2
        self.lim = (1 << self.B) - 1
        c = (np.arange(1 << TBL) + 0.5) / (1 << TBL) + 1.0
        self.RCP = np.floor(2.0 ** self.FN / c + 0.5).astype(I64)
        self.RSE = np.floor(2.0 ** self.FN / np.sqrt(c) + 0.5).astype(I64)
        self.RSO = np.floor(2.0 ** self.FN / np.sqrt(2 * c) + 0.5).astype(I64)
        self.peak = {}

    def track(self, name, *xs):
        v = max(int(np.max(np.abs(x))) if np.size(x) else 0 for x in xs)
        self.peak[name] = max(self.peak.get(name, 0), v)

    def sat(self, x):
        return np.clip(x, -self.lim, self.lim)

    # ---- normalisation d'un bloc --------------------------------------------------------------------------
    def norm(self, e, re, im=None, axes=()):
        """Bloc (re, im) d'exposant e (diffusable) -> (e', mre, mim), max sur `axes` (() = par element)."""
        a = np.abs(re) if im is None else np.maximum(np.abs(re), np.abs(im))
        if axes:
            a = a.max(axis=axes, keepdims=True)
        sh = bitlen(a) - self.B
        mr = self.sat(rnd_shift(re, sh))
        mi = None if im is None else self.sat(rnd_shift(im, sh))
        e2 = np.where(a == 0, EMIN, np.asarray(e, dtype=I64) + sh)
        return e2, mr, mi

    def align(self, terms, axes=()):
        """Somme de termes (e, re, im|None) alignes sur l'exposant max (GB bits de garde) -> (e, sre, sim)
        non normalises. `axes` : axes sur lesquels l'exposant max est partage (bloc)."""
        emax = None
        for e, _, _ in terms:
            e = np.asarray(e, dtype=I64)
            if axes:
                e = np.broadcast_to(e, np.broadcast_shapes(e.shape, terms[0][1].shape)).max(axis=axes, keepdims=True)
            emax = e if emax is None else np.maximum(emax, e)
        sr = si = 0
        cplx = terms[0][2] is not None
        for e, re, im in terms:
            s = emax - np.asarray(e, dtype=I64)
            sr = sr + fshift(np.asarray(re, dtype=I64) << self.GB, s)
            if cplx:
                si = si + fshift(np.asarray(im, dtype=I64) << self.GB, s)
        return emax - self.GB, sr, (si if cplx else None)

    def to_fix(self, e, m, F):
        """m * 2^e -> entier en unites 2^-F (arrondi), sature sur b bits."""
        return self.sat(rnd_shift(m, np.maximum(-(np.asarray(e, dtype=I64) + F), -(self.B + 1))))

    # ---- reciproque et inverse de racine (table + Newton, sans division) ----------------------------------
    def _fix_m(self, m):
        return np.where(m <= 0, I64(1) << (self.B - 1), m)

    def recip(self, e, m):
        """1 / (m 2^e), m normalise (b - 1 bits) -> (e', m') normalise."""
        m = self._fix_m(m)
        FN = self.FN
        idx = (m >> (FN - TBL)) & ((1 << TBL) - 1)
        y = self.RCP[idx]
        p = rnd_shift(m * y, FN)
        y = rnd_shift(y * ((I64(2) << FN) - p), FN)
        return self.norm(-2 * FN - np.asarray(e, dtype=I64), y)[:2]

    def rsqrt(self, e, m):
        """1 / sqrt(m 2^e), m normalise -> (e', m') normalise."""
        m = self._fix_m(m)
        FN = self.FN
        e1 = np.asarray(e, dtype=I64) + FN                        # x = (m 2^-FN) 2^e1, m 2^-FN dans [1, 2)
        odd = e1 & 1
        idx = (m >> (FN - TBL)) & ((1 << TBL) - 1)
        y = np.where(odd == 1, self.RSO[idx], self.RSE[idx])
        mq = np.where(odd == 1, m << 1, m)
        yy = rnd_shift(y * y, FN)
        p = rnd_shift(mq * yy, FN + 1)
        y = rnd_shift(y * ((I64(3) << (FN - 1)) - p), FN)
        return self.norm(-FN - ((e1 - odd) >> 1), y)[:2]


class IntClassical:
    """RZF (iters = 0) et R-WMMSE (iters > 0) en entiers. Entrees : mantisses 16 bits mr, mi [N, K, M],
    exposants ex [N, K] (h_k = mantisse * 2^ex_k), bruit n0 = n0m * 2^n0e [N]. Sortie : W [N, M, K] en unites 2^-FO."""

    def __init__(self, b, gb=3, fo=None):
        self.fx = Fx(b, gb, fo)

    # ---- preparation : h' quantifie, G' (par colonne et aligne), nu ------------------------------------
    def prep(self, mr, mi, ex, n0m, n0e):
        fx, b = self.fx, self.fx.b
        if b < 16:
            hr, hi = fx.sat(rnd_shift(mr, 16 - b)), fx.sat(rnd_shift(mi, 16 - b))
        else:
            hr, hi = fx.sat(np.asarray(mr, I64) << (b - 16)), fx.sat(np.asarray(mi, I64) << (b - 16))
        gr = np.einsum("nim,njm->nij", hr, hr) + np.einsum("nim,njm->nij", hi, hi)
        gi = np.einsum("nim,njm->nij", hi, hr) - np.einsum("nim,njm->nij", hr, hi)
        fx.track("g_acc", gr, gi)
        Ge, Gr, Gi = fx.norm(np.full((1, 1, 1), -2 * fx.B, I64), gr, gi, axes=(1,))      # Ge [N, 1, K]
        Ge = Ge[:, 0, :]
        gmin = Ge.min(-1, keepdims=True)
        sh = Ge - gmin
        fx.track("g_shift", sh)
        Gar, Gai = Gr << sh[:, None, :], Gi << sh[:, None, :]
        fx.track("ga", Gar, Gai)
        eye = np.arange(K)
        Gd = Gr[:, eye, eye]                                     # diagonale (exposant Ge[k])
        en0, mn0 = fx.norm(n0e, np.asarray(n0m, I64))[:2]
        nue = en0[:, None] - 2 * (np.asarray(ex, I64) + 15)
        num = np.broadcast_to(mn0[:, None], nue.shape)
        S = dict(hr=hr, hi=hi, Gr=Gr, Gi=Gi, Ge=Ge, Gar=Gar, Gai=Gai, gmin=gmin[:, 0], Gd=Gd, nue=nue, num=num,
                 ex=np.asarray(ex, I64))
        return S

    # ---- inversion de B'' (Q1.(b-2), triangle inferieur + diagonale) --------------------------------------
    def ldl_inv(self, Bd, Bre, Bim):
        """Bd [N, K] diagonale reelle, Bre/Bim [N, K, K] (i > j utilises). Renvoie X par colonnes (eX [N, K], Xr, Xi)."""
        fx = self.fx
        N = Bd.shape[0]
        FB, B = fx.FB, fx.B
        Lr = np.zeros((N, K, K), I64); Li = np.zeros((N, K, K), I64); eL = np.zeros((N, K), I64)
        Vr = np.zeros((N, K, K), I64); Vi = np.zeros((N, K, K), I64); eV = np.zeros((N, K), I64)
        dm = np.zeros((N, K), I64); de = np.zeros((N, K), I64)
        im_ = np.zeros((N, K), I64); ie = np.zeros((N, K), I64)
        for j in range(K):
            rows = np.arange(j, K)
            # S_ij = B_ij - sum_{l<j} V_il conj(L_jl), i >= j ; alignement commun a la colonne
            terms = []
            br = np.where(rows[None, :] == j, Bd[:, j:j + 1], Bre[:, j:, j])
            bi = np.where(rows[None, :] == j, 0, Bim[:, j:, j])
            terms.append((np.full((N, 1), -FB, I64), br, bi))
            for l in range(j):
                pr = Vr[:, j:, l] * Lr[:, j:j + 1, l] + Vi[:, j:, l] * Li[:, j:j + 1, l]
                pi = Vi[:, j:, l] * Lr[:, j:j + 1, l] - Vr[:, j:, l] * Li[:, j:j + 1, l]
                terms.append(((eV[:, l] + eL[:, l])[:, None], -pr, -pi))
            es, sr, si = fx.align(terms)
            fx.track("ldl_s", sr, si)
            # d_j (reel), plancher 2^-b
            e_d, m_d, _ = fx.norm(es[:, 0], sr[:, 0])
            low = (m_d <= 0) | (e_d + B <= -fx.b)
            m_d = np.where(low, I64(1) << (B - 1), m_d)
            e_d = np.where(low, -fx.b - (B - 1), e_d)
            dm[:, j], de[:, j] = m_d, e_d
            ie[:, j], im_[:, j] = fx.recip(e_d, m_d)
            if j < K - 1:
                en, nr, ni = fx.norm(es, sr[:, 1:], si[:, 1:], axes=(1,))            # colonne de num (i > j)
                e1, lr, li = fx.norm(en + ie[:, j:j + 1], nr * im_[:, j:j + 1], ni * im_[:, j:j + 1], axes=(1,))
                Lr[:, j + 1:, j], Li[:, j + 1:, j], eL[:, j] = lr, li, e1[:, 0]
                e2, vr, vi = fx.norm(e1 + de[:, j:j + 1], lr * dm[:, j:j + 1], li * dm[:, j:j + 1], axes=(1,))
                Vr[:, j + 1:, j], Vi[:, j + 1:, j], eV[:, j] = vr, vi, e2[:, 0]
        # lignes de L^-1 (unitaire), exposant par ligne
        one = I64(1) << (B - 1)
        Ur = np.zeros((N, K, K), I64); Ui = np.zeros((N, K, K), I64); eU = np.zeros((N, K), I64)
        Ur[:, 0, 0], eU[:, 0] = one, -(B - 1)
        for i in range(1, K):
            idr = np.zeros((N, K), I64); idr[:, i] = one
            terms = [(np.full((N, 1), -(B - 1), I64), idr, np.zeros((N, K), I64))]
            for l in range(i):
                ar, ai = Lr[:, i, l:l + 1], Li[:, i, l:l + 1]
                pr = ar * Ur[:, l, :] - ai * Ui[:, l, :]
                pi = ar * Ui[:, l, :] + ai * Ur[:, l, :]
                terms.append(((eL[:, l] + eU[:, l])[:, None], -pr, -pi))
            es, sr, si = fx.align(terms)
            e1, ur, ui = fx.norm(es, sr, si, axes=(1,))
            Ur[:, i, :], Ui[:, i, :], eU[:, i] = ur, ui, e1[:, 0]
        # Y = D^-1 L^-1 (lignes)
        eY, Yr, Yi = fx.norm((eU + ie)[:, :, None], Ur * im_[:, :, None], Ui * im_[:, :, None], axes=(2,))
        eY = eY[:, :, 0]
        # X_ij = sum_{l >= max(i,j)} conj(U_li) Y_lj ; alignement par colonne j sur l >= j
        Xr = np.zeros((N, K, K), I64); Xi = np.zeros((N, K, K), I64); eX = np.zeros((N, K), I64)
        for j in range(K):
            terms = []
            for l in range(j, K):
                msk = (np.arange(K) <= l)[None, :]                                  # i <= l
                ar, ai = Ur[:, l, :], -Ui[:, l, :]                                  # conj(U_li), i = 0..K-1
                pr = np.where(msk, ar * Yr[:, l, j:j + 1] - ai * Yi[:, l, j:j + 1], 0)
                pi = np.where(msk, ar * Yi[:, l, j:j + 1] + ai * Yr[:, l, j:j + 1], 0)
                terms.append(((eU[:, l] + eY[:, l])[:, None], pr, pi))
            es, sr, si = fx.align(terms)
            fx.track("x_acc", sr, si)
            e1, xr, xi = fx.norm(es, sr, si, axes=(1,))
            Xr[:, :, j], Xi[:, :, j], eX[:, j] = xr, xi, e1[:, 0]
        return eX, Xr, Xi

    # ---- etapes communes ----------------------------------------------------------------------------------
    def build_B(self, S, ur, ui, eu, rm, er, bm, be):
        """B'' : hors diagonale conj(u_i) G_ij u_j (i > j), diagonale rho_k^2 beta_k ; Q1.(b-2)."""
        fx = self.fx
        uur = ur[:, :, None] * ur[:, None, :] + ui[:, :, None] * ui[:, None, :]       # conj(u_i) u_j
        uui = ur[:, :, None] * ui[:, None, :] - ui[:, :, None] * ur[:, None, :]
        euu, uur, uui = fx.norm(eu[:, :, None] + eu[:, None, :], uur, uui)
        pr = uur * S["Gr"] - uui * S["Gi"]
        pi = uur * S["Gi"] + uui * S["Gr"]
        e = euu + S["Ge"][:, None, :]
        Bre, Bim = fx.to_fix(e, pr, fx.FB), fx.to_fix(e, pi, fx.FB)
        e2, r2, _ = fx.norm(2 * er, rm * rm)
        Bd = fx.to_fix(e2 + be, r2 * bm, fx.FB)
        fx.track("bdiag", Bd)
        return Bd, Bre, Bim

    def new_C(self, eX, Xr, Xi, ur, ui, eu, vm, ev):
        """C_ij = u_i X_ij v_j : produit par u_i (exposants melanges sur i -> alignement), puis par v_j."""
        fx = self.fx
        pr = ur[:, :, None] * Xr - ui[:, :, None] * Xi
        pi = ur[:, :, None] * Xi + ui[:, :, None] * Xr
        es, sr, si = fx.align([(eu[:, :, None] + eX[:, None, :], pr, pi)], axes=(1,))
        e1, yr, yi = fx.norm(es, sr, si, axes=(1,))
        e2, cr, ci = fx.norm(e1 + ev[:, None, :], yr * vm[:, None, :], yi * vm[:, None, :], axes=(1,))
        return e2[:, 0, :], cr, ci

    def normalize(self, S, eC, Cr, Ci):
        """GC = G' C (exact, G' aligne), puissance p = tr(C^H G' C), s = rsqrt(p) ; renvoie C s, (G' C) s, mauvais."""
        fx = self.fx
        gr = np.einsum("nil,nlj->nij", S["Gar"], Cr) - np.einsum("nil,nlj->nij", S["Gai"], Ci)
        gi = np.einsum("nil,nlj->nij", S["Gar"], Ci) + np.einsum("nil,nlj->nij", S["Gai"], Cr)
        fx.track("gc_acc", gr, gi)
        eT, Tr, Ti = fx.norm(S["gmin"][:, None, None] + eC[:, None, :], gr, gi, axes=(1,))
        eT = eT[:, 0, :]
        q = (Cr * Tr + Ci * Ti).sum(1)                                              # par colonne j
        fx.track("p_col", q)
        ep, sp, _ = fx.align([(eC + eT, q, None)], axes=(1,))
        sp = sp.sum(1)
        ep, pm, _ = fx.norm(ep[:, 0], sp)
        bad = pm <= 0
        es, sm = fx.rsqrt(ep, np.abs(pm))
        e1, cr, ci = fx.norm((eC + es[:, None])[:, None, :], Cr * sm[:, None, None], Ci * sm[:, None, None], axes=(1,))
        e2, tr, ti = fx.norm((eT + es[:, None])[:, None, :], Tr * sm[:, None, None], Ti * sm[:, None, None], axes=(1,))
        return (e1[:, 0, :], cr, ci), (e2[:, 0, :], tr, ti), bad

    def rzf_scalars(self, S):
        fx = self.fx
        es, ms, _ = fx.norm(*fx.align([(S["Ge"], S["Gd"], None), (S["nue"] + 2, S["num"], None)]))
        er, rm = fx.rsqrt(es, ms)
        z = np.zeros_like(rm)
        ev = er - (S["ex"] + 15)                                                    # rho_j / d_j
        return (rm, z, er), (rm, er), (ms, es), (rm, ev)

    def wmmse_scalars(self, S, eT, Tr, Ti):
        fx = self.fx
        eye = np.arange(K)
        P2 = Tr * Tr + Ti * Ti                                                      # [N, K, K], exposant 2 eT_j
        fx.track("p2", P2)
        e2T = 2 * eT
        tkr, tki, etk = Tr[:, eye, eye], Ti[:, eye, eye], eT
        es2, s2, _ = fx.norm(e2T, P2[:, eye, eye])
        terms = [(S["nue"], S["num"], None)]
        for d in range(1, K):                                                       # j = k + d (mod K) : j != k
            jj = (eye + d) % K
            terms.append((e2T[:, jj], P2[:, eye, jj], None))
        eipn, ipn, _ = fx.norm(*fx.align(terms))
        etot, tot, _ = fx.norm(*fx.align([(eipn, ipn, None), (es2, s2, None)]))
        ert, rt = fx.recip(etot, tot)
        eri, ri = fx.recip(eipn, ipn)
        eg, gr, gi = fx.norm(etk + ert, tkr * rt, -tki * rt)
        ewi, winv, _ = fx.norm(eipn + ert, ipn * rt)
        eom, om, _ = fx.norm(etot + eri, tot * ri)
        eg2, g2, _ = fx.norm(2 * eg, gr * gr + gi * gi)
        ea, a, _ = fx.norm(eom + eg2, om * g2)
        emu, smu, _ = fx.align([(ea + S["nue"], a * S["num"], None)], axes=(1,))
        emu, mu, _ = fx.norm(emu[:, 0], smu.sum(1))
        emw, mw, _ = fx.norm(emu[:, None] + ewi, mu[:, None] * winv)
        ebe, be, _ = fx.norm(*fx.align([(eg2 + S["Ge"], g2 * S["Gd"], None), (emw, mw, None)]))
        er, rm = fx.rsqrt(ebe, be)
        eu, ur, ui = fx.norm(eg + er, gr * rm, -gi * rm)
        return (ur, ui, eu), (rm, er), (be, ebe), (rm, er)

    def iterate(self, S, state, mode):
        """Une passe du moteur : mode 0 = RZF (initialisation), mode 1 = iteration WMMSE."""
        if mode == 0:
            (ur, ui, eu), (rm, er), (bm, be), (vm, ev) = self.rzf_scalars(S)
        else:
            (eC, Cr, Ci), (eT, Tr, Ti) = state
            (ur, ui, eu), (rm, er), (bm, be), (vm, ev) = self.wmmse_scalars(S, eT, Tr, Ti)
        Bd, Bre, Bim = self.build_B(S, ur, ui, eu, rm, er, bm, be)
        eX, Xr, Xi = self.ldl_inv(Bd, Bre, Bim)
        C = self.new_C(eX, Xr, Xi, ur, ui, eu, vm, ev)
        Cn, Tn, bad = self.normalize(S, *C)
        if mode == 0:
            return Cn, Tn
        keep = bad[:, None]
        Cn = tuple(np.where(keep[..., None] if x.ndim == 3 else keep, o, x) for x, o in zip(Cn, state[0]))
        Tn = tuple(np.where(keep[..., None] if x.ndim == 3 else keep, o, x) for x, o in zip(Tn, state[1]))
        return Cn, Tn

    def output(self, S, C):
        """W = h'^H C en virgule fixe (FO bits fractionnaires, WO bits signes)."""
        fx = self.fx
        eC, Cr, Ci = C
        hr, hi = S["hr"], S["hi"]
        wr = np.einsum("nkm,nkj->nmj", hr, Cr) + np.einsum("nkm,nkj->nmj", hi, Ci)
        wi = np.einsum("nkm,nkj->nmj", hr, Ci) - np.einsum("nkm,nkj->nmj", hi, Cr)
        fx.track("w_acc", wr, wi)
        s = np.maximum(-(eC - fx.B + fx.FO), -(fx.WO + 1))[:, None, :]
        lim = (1 << (fx.WO - 1)) - 1
        return np.clip(rnd_shift(wr, s), -lim, lim), np.clip(rnd_shift(wi, s), -lim, lim)

    def forward(self, mr, mi, ex, n0m, n0e, iters=0, checkpoints=None):
        """Renvoie W pour `iters` iterations (0 = RZF) ; avec checkpoints, un dict {it: W}."""
        S = self.prep(mr, mi, ex, n0m, n0e)
        state = self.iterate(S, None, 0)
        out = {}
        cps = set(checkpoints or [iters])
        if 0 in cps:
            out[0] = self.output(S, state[0])
        for it in range(1, max(cps) + 1):
            state = self.iterate(S, state, 1)
            if it in cps:
                out[it] = self.output(S, state[0])
        return out if checkpoints else out[iters]


# ---- entrees (memes que notre precodeur : h normalise en virgule flottante par bloc) -------------------------
def block_float(h, bits=16):
    peak = np.maximum(np.abs(h.real), np.abs(h.imag)).max(-1)
    ex = (np.ceil(np.log2(peak + 1e-300)) - (bits - 1)).astype(I64)
    sc = 2.0 ** (-ex)[..., None]
    lim = 2 ** (bits - 1) - 1
    mr = np.clip(np.floor(h.real * sc + 0.5), -lim, lim).astype(I64)
    mi = np.clip(np.floor(h.imag * sc + 0.5), -lim, lim).astype(I64)
    return mr, mi, ex


def noise_bf(n0, bits=16):
    e = (np.ceil(np.log2(n0)) - (bits - 1)).astype(I64)
    m = np.clip(np.floor(n0 * 2.0 ** (-e) + 0.5), 1, 2 ** (bits - 1) - 1).astype(I64)
    return m, e


def inputs(H):
    """H brut [n, K, M] (torch) -> (mr, mi, ex, n0m, n0e) : h = conj(H) / sqrt(E|h|^2) (entree de notre
    precodeur, hls/intref.py) et bruit relatif N0 / E|h|^2 = 10^(-snr/10)."""
    from torch_port.stecath import ours_input
    h, snr = ours_input(H)
    hn = h.numpy().astype(np.complex128)
    n0 = 10.0 ** (-snr.numpy().astype(np.float64) / 10)
    return (*block_float(hn), *noise_bf(n0))


def rate(Wr, Wi, fo, H):
    import torch
    from torch_port.stecath import lab_rate
    F = torch.tensor((Wr + 1j * Wi) / 2.0 ** fo, dtype=torch.complex128)
    return lab_rate(F, H.to(torch.complex128))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--bits", type=int, nargs="+", default=[13, 14, 15, 16])
    ap.add_argument("--iters", type=int, nargs="+", default=[0, 5, 30, 35, 40, 50, 100, 150, 200, 220, 250, 300])
    ap.add_argument("--gb", type=int, default=3)
    ap.add_argument("--fo", type=int, default=None)
    ap.add_argument("--bs", type=int, default=5000)
    ap.add_argument("--out", default="/users/sala/Documents/test_projet/Trans/freq/Sionna/freqctx/results/classical_fpga/intref_rates.json")
    a = ap.parse_args()
    import torch
    from torch_port.stecath import draw, lab_rate, pool, rzf, wmmse_gram
    torch.set_num_threads(8)
    H = draw(pool(), a.n, seed=2026)
    res = {"n": a.n, "seed": 2026, "gb": a.gb, "fo": a.fo, "float": {}, "int": {}}
    if os.path.exists(a.out):
        old = json.load(open(a.out))
        if old.get("n") == a.n:
            res["float"] = old.get("float", {})
            res["int"] = old.get("int", {})
    t0 = time.time()
    if not res["float"]:
        Hc = H.to(torch.complex128)
        res["float"]["0"] = float(lab_rate(rzf(H).to(torch.complex128), Hc).mean())
        for it in a.iters:
            if it > 0:
                res["float"][str(it)] = float(lab_rate(wmmse_gram(H, it).to(torch.complex128), Hc).mean())
        print("flottant", res["float"], f"{time.time() - t0:.0f}s", flush=True)
    X = inputs(H)
    for b in a.bits:
        ic = IntClassical(b, a.gb, a.fo)
        acc = {it: [] for it in a.iters}
        for i in range(0, a.n, a.bs):
            sl = slice(i, i + a.bs)
            out = ic.forward(*(x[sl] for x in X), checkpoints=a.iters)
            for it, (wr, wi) in out.items():
                acc[it].append(rate(wr, wi, ic.fx.FO, H[sl]))
        r = {str(it): float(torch.cat(v).mean()) for it, v in acc.items()}
        res["int"][str(b)] = {"rates": r, "peak_bits": {k: int(v).bit_length() + 1 for k, v in ic.fx.peak.items()}}
        print(b, {k: round(v, 3) for k, v in r.items()}, f"{time.time() - t0:.0f}s", flush=True)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
    print("->", a.out)


if __name__ == "__main__":
    main()
