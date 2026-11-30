"""Quantification ART de la v0 (encodeur frequentiel + precodeur v2 + 2e passe) dans la chaine OFDM Sionna
(donnees exportees par torch_port/export_v0.py : pilotes LS + vrai canal, UMi+UMa+RMa, puissances reelles,
pilote U(0,20)). A lancer dans l'environnement PyTorch (bitadapt) :

    python -u -m torch_port.art_v0 --check                       # equivalence Keras / PyTorch (v2, passe)
    python -u -m torch_port.art_v0 --stage prec --lam 3          # precodeur + passe quantifies, encodeur flottant
    python -u -m torch_port.art_v0 --stage all --lam 3           # tout quantifie (encodeur compris)

Meme recette qu'art_stecath (quantificateurs LSQ du labo, bits appris, --qprod : produits quantifies) :
  phase 2 (--steps) : perte = -moyenne(debit_q / debit_flottant, par echantillon) + lam * E / E_32 ;
           E = energie Moons v5 (torch_port.energy.layer_energy corrige = Pipeline/Energy.compute_energy v5)
           par SC, bits b + 1 (convention de l'audit), encodeur compte une fois par bande / 612 (--stage all) ;
           E_32 = meme modele a 32 bits ;
  phase 3 (--ft_steps) : bits arrondis vers le haut et figes, reglage fin sur le seul debit.
Le debit de reference par echantillon est celui de la v0 flottante (copie figee) sur le meme echantillon ;
SNR de donnees U(0,30) par echantillon ; politique v0 : passe appliquee si snr > 20 dB.
Evaluation : jeux eval_* (memes tirages / bruit de sondage que phase19_pilot_refine), pilote 0/10/20 dB,
20 et 30 dB, flottant contre quantifie ; validation (choix de lambda) : val_umi, pilote 10 dB, 20 dB.
Sortie : results/phase19/v0_quant_runs/<tag>.json, poids /export/tmp/sala/freqctx/weights/v0quant/<tag>.pt
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

from torch_port.energy import layer_energy
from torch_port.v0_model import (F_SC, K_U, M_A, bit_values, collect_stats, counts, group_energy,
                                 install_quantizers, load_v0, rate_per_sample, set_scales)

LAB = "/users/sala/Documents/test_projet/external/mMIMO-ART-FPGA"
sys.path.insert(0, LAB)
from quan.func import QuanLinear  # noqa: E402
from quan.quantizer.lsq import LsqQuan  # noqa: E402

DATA = "/export/tmp/sala/freqctx/data/v0quant"
OUT_W = "/export/tmp/sala/freqctx/weights/v0quant"
RES = "/users/sala/Documents/test_projet/Trans/freq/Sionna/freqctx/results/phase19/v0_quant_runs"
SETS, PILOTS, SNRS = ["umi", "stecath", "decarie", "ericsson"], [0, 10, 20], [20, 30]
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ceil_pass(n, gamma=0.01):                                  # Learner.ceil_pass du labo (art_stecath)
    n_ceil = n.ceil()
    n_grad = n + gamma * n
    return (n_ceil - n_grad).detach() + n_grad


def t(x):
    return torch.tensor(x).to(DEV)


def encode_all(net, ls, bs=8):
    with torch.no_grad():
        return torch.cat([net.encode(ls[i:i + bs]) for i in range(0, ls.shape[0], bs)], 0)


def flat(x):
    return x.reshape(-1, K_U, M_A)


def eval_rates(net, ls, h, bs=8):
    """{'v0': [r20, r30], 'v2': [...], 'v2+passe': [...]} (moyennes sur tirages x SC)."""
    net.eval()
    acc = {k: {s: [] for s in SNRS} for k in ("v0", "v2", "v2+passe")}
    with torch.no_grad():
        for i in range(0, ls.shape[0], bs):
            hh = flat(net.encode(ls[i:i + bs]))
            hc = flat(h[i:i + bs])
            for s in SNRS:
                snr = torch.full((hh.shape[0],), float(s), device=DEV)
                nv = 10 ** (-snr / 10)
                w0, wa, wb = net.precode(hh, snr)
                for k, w in (("v0", w0), ("v2", wa), ("v2+passe", wb)):
                    acc[k][s].append(rate_per_sample(hc, w, nv))
    net.train()
    return {k: [float(torch.cat(v[s]).mean()) for s in SNRS] for k, v in acc.items()}


def check():
    net = load_v0(os.path.join(DATA, "v0_weights.npz")).to(DEV).eval()
    ref = np.load(os.path.join(DATA, "ref.npz"))
    rel = lambda x, y: float(np.max(np.abs(x - y)) / np.max(np.abs(y)))
    with torch.no_grad():
        hh = net.encode(t(ref["ls"]))
        out = {"encodeur": rel(hh.cpu().numpy(), ref["h_hat"])}
        x = flat(t(ref["h_hat"]))
        for s in SNRS:
            snr = torch.full((x.shape[0],), float(s), device=DEV)
            _, wa, wb = net.precode(x, snr)
            out[f"W v2 {s} dB"] = rel(wa.cpu().numpy(), ref[f"w_v2_{s}"])
            out[f"W v2+passe {s} dB"] = rel(wb.cpu().numpy(), ref[f"w_v0p_{s}"])
    print("ecarts relatifs max Keras / PyTorch :", json.dumps(out), flush=True)
    assert max(out.values()) < 1e-3, out
    print("EQUIVALENCE OK", flush=True)
    return out


def energy_parts(net, cnt, bits, plus=1.0, fn=None):
    """Energie (pJ) par groupe : enc (par BANDE), base, refine (par SC)."""
    fn = fn or (lambda mac, w, a, qw, qa: layer_energy(mac, w, a, qw, qa, corrected=True))
    return {g: group_energy(cnt[g], bits, fn, plus) for g in ("enc", "base", "refine")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--stage", default="prec", choices=["prec", "all"])
    ap.add_argument("--lam", type=float, default=3.0)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--ft_steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=4096, help="SC par pas (--stage prec)")
    ap.add_argument("--drops", type=int, default=4, help="tirages par pas (--stage all)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.check:
        check()
        return
    torch.manual_seed(0)
    tag = f"v0q_{a.stage}_lam{a.lam:g}{a.tag}" + ("_quick" if a.quick else "")
    os.makedirs(RES, exist_ok=True), os.makedirs(OUT_W, exist_ok=True)
    if a.quick:
        a.steps, a.ft_steps = 300, 100

    net = load_v0(os.path.join(DATA, "v0_weights.npz")).to(DEV)
    teacher = copy.deepcopy(net).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    cnt = counts(net, fft=True)
    cnt_mat = counts(net, fft=False)

    # ---- donnees
    t0 = time.time()
    n_tr = 64 if a.quick else None
    if a.quick and not os.path.exists(os.path.join(DATA, "train_ls.npy")):   # test de la chaine seulement
        zq = np.load(os.path.join(DATA, "eval_umi_quick.npz"))
        tr_ls, tr_h = torch.from_numpy(zq["ls10"]), torch.from_numpy(zq["h"])
    else:
        tr_ls = torch.from_numpy(np.load(os.path.join(DATA, "train_ls.npy"), mmap_mode="r")[:n_tr].copy())
        tr_h = torch.from_numpy(np.load(os.path.join(DATA, "train_h.npy"), mmap_mode="r")[:n_tr].copy())
    val = np.load(os.path.join(DATA, "val_umi.npz"))
    val_ls, val_h = t(val["ls10"]), t(val["h"])
    print(f"donnees : entrainement {tuple(tr_ls.shape)} ({time.time() - t0:.0f} s)", flush=True)
    which = ("precoder", "refine") + (("estimator",) if a.stage == "all" else ())
    if a.stage == "prec":                                      # encodeur flottant fige : h^ precalcule
        hh_tr = torch.cat([encode_all(teacher, tr_ls[i:i + 64].to(DEV)) for i in range(0, tr_ls.shape[0], 64)])
        hh_tr, h_tr = flat(hh_tr), flat(tr_h.to(DEV))
        del tr_ls
    else:
        tr_ls, tr_h = tr_ls.to(DEV), tr_h.to(DEV)

    # ---- calibration (flottant) puis quantificateurs
    def run_cal():
        if a.stage == "prec":
            x = hh_tr[:16384]
            net.precode(x, torch.rand(x.shape[0], device=DEV) * 30)
        else:
            for i in range(0, 8, 2):
                hh = flat(net.encode(tr_ls[i:i + 2]))
                net.precode(hh, torch.rand(hh.shape[0], device=DEV) * 30)
    stats = collect_stats(net, run_cal)
    qs, names = install_quantizers(net, LsqQuan, QuanLinear, which=which)
    net.to(DEV)
    set_scales(net, qs, names, stats)

    e32 = energy_parts(net, cnt, {}, plus=0.0)                 # tout a 32 bits (cles absentes -> 32)
    e32_tot = float(e32["enc"] / F_SC + e32["base"] + e32["refine"]) if a.stage == "all" \
        else float(e32["base"] + e32["refine"])
    val_float = eval_rates(teacher, val_ls, val_h)
    print(f"E32 (pJ) : enc/bande {float(e32['enc']):.0f}, base {float(e32['base']):.0f}, passe "
          f"{float(e32['refine']):.0f} ; validation flottant {val_float}", flush=True)

    bit_params = [p for n, p in net.named_parameters() if n.endswith(".bit")]
    other = [p for n, p in net.named_parameters() if not n.endswith(".bit")
             and not (a.stage == "prec" and n.startswith("estimator."))]
    if a.stage == "prec":
        for p in net.estimator.parameters():
            p.requires_grad_(False)
    opt = torch.optim.Adam([{"params": other, "lr": 1e-4}, {"params": bit_params, "lr": 1e-3}])
    hist, skipped = [], 0
    t0 = time.time()
    for s in range(1, a.steps + a.ft_steps + 1):
        if s == a.steps + 1:                                   # phase 3 : bits figes
            for p in bit_params:
                p.data = p.data.ceil()
                p.requires_grad_(False)
            for q in list(net.qp.values()) + list(net.qwc.values()) + [q for v in qs.values() for q in v]:
                q.bit.data = q.bit.data.clamp(q.min_bit, q.max_bit)
            opt = torch.optim.Adam(other, lr=5e-5)
        if a.stage == "prec":
            idx = torch.randint(0, hh_tr.shape[0], (a.batch,), device=DEV)
            x, hc = hh_tr[idx], h_tr[idx]
        else:
            di = torch.randint(0, tr_ls.shape[0], (a.drops,), device=DEV)
            x = flat(net.encode(tr_ls[di]))
            hc = flat(tr_h[di])
            with torch.no_grad():
                xt = flat(teacher.encode(tr_ls[di]))
        snr = torch.rand(x.shape[0], device=DEV) * 30
        nv = 10 ** (-snr / 10)
        with torch.no_grad():
            r_ref = rate_per_sample(hc, teacher.precode(x if a.stage == "prec" else xt, snr)[0], nv)
        r = rate_per_sample(hc, net.precode(x, snr)[0], nv)
        loss = -(r / r_ref.clamp_min(1e-3)).mean()
        if s <= a.steps:
            ep = energy_parts(net, cnt, bit_values(qs, names, net, hard=False, ceil_pass=ceil_pass), plus=1.0)
            e_tot = (ep["enc"] / F_SC if a.stage == "all" else 0.0) + ep["base"] + ep["refine"]
            loss = loss + a.lam * e_tot / e32_tot
        opt.zero_grad()
        loss.backward()
        params = [q for g in opt.param_groups for q in g["params"] if q.grad is not None]
        if not torch.isfinite(loss) or not all(torch.isfinite(q.grad).all() for q in params):
            skipped += 1                                       # pas non fini : ignore (compte dans le JSON)
            continue
        opt.step()
        if s % (100 if a.quick else 2500) == 0:
            hb = bit_values(qs, names, net)
            ep = energy_parts(net, cnt, hb, plus=1.0)
            vr = eval_rates(net, val_ls, val_h)
            hist.append({"step": s, "ratio_train": float((r / r_ref).mean()), "val_v0_20dB": vr["v0"][0],
                         "val_v0_30dB": vr["v0"][1],
                         "E_pJ_b+1": {k: float(v) for k, v in ep.items()}, "pas_ignores": skipped,
                         "time_s": round(time.time() - t0)})
            print("   ", hist[-1], flush=True)

    # ---- resultats
    hb = {k: float(v) for k, v in bit_values(qs, names, net).items()}
    torch.save({"state": net.state_dict(), "bits": hb, "which": which}, os.path.join(OUT_W, f"{tag}.pt"))
    out = {"tag": tag, "stage": a.stage, "lambda": a.lam, "steps": a.steps, "ft_steps": a.ft_steps,
           "quantifie": list(which), "bits": hb, "history": hist, "pas_ignores": skipped,
           "validation_umi_p10": {"flottant": val_float, "quantifie": eval_rates(net, val_ls, val_h)},
           "E32_pJ": {k: float(v) for k, v in e32.items()}, "eval": {}}
    for conv, c in (("fft", cnt), ("matrices", cnt_mat)):
        out[f"E_pJ_{conv}"] = {"b+1": {k: float(v) for k, v in energy_parts(net, c, hb, 1.0).items()},
                               "b": {k: float(v) for k, v in energy_parts(net, c, hb, 0.0).items()},
                               "32": {k: float(v) for k, v in energy_parts(net, c, {}, 0.0).items()}}
    out["mac"] = {conv: {g: float(sum(v[0] for v in c[g].values())) for g in c} for conv, c in
                  (("fft", cnt), ("matrices", cnt_mat))}
    out["counts"] = {g: {n: [float(v[0]), float(v[1]), float(v[2]), list(v[3])] for n, v in c.items()}
                     for g, c in cnt.items()}
    for name in (["umi"] if a.quick else SETS):
        z = np.load(os.path.join(DATA, f"eval_{name}{'_quick' if a.quick else ''}.npz"))
        h = t(z["h"])
        out["eval"][name] = {}
        for p in PILOTS:
            ls = t(z[f"ls{p}"])
            out["eval"][name][f"pilote{p}"] = {"flottant": eval_rates(teacher, ls, h),
                                               "quantifie": eval_rates(net, ls, h)}
            e = out["eval"][name][f"pilote{p}"]
            print(f"{name} pilote {p} : v0 flottant {e['flottant']['v0']} | quantifie {e['quantifie']['v0']}",
                  flush=True)
        json.dump(out, open(os.path.join(RES, f"{tag}.json"), "w"), indent=1)
    json.dump(out, open(os.path.join(RES, f"{tag}.json"), "w"), indent=1)
    print("->", os.path.join(RES, f"{tag}.json"), flush=True)


if __name__ == "__main__":
    main()
