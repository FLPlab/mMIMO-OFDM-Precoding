"""Point du 1er decembre 2026 -- courbes SNR DENSES (0-30 dB, pas 2 dB) pour le script de figures
experiments/fig_point_dec1.py (en cours d'ecriture par un autre agent). EVALUATION SEULE (aucun
entrainement), memes modeles / tirages / fonctions que les scripts sources -- on ne change que la
grille de SNR (et le nombre d'iterations WMMSE pour la partie 3), en patchant les CONSTANTES de ces
modules APRES import (SNRS, PILOTS, SNRS_PARFAIT, torch_port.stecath.NOISE), jamais leur code.

Trois parties (voir prompt utilisateur du 2026-11-30) :
  1. pilotes  : experiments.phase19_pilot_refine -- St-Catherine/Decarie/Ericsson, pilote 0/10/20 dB,
               v2 / v2+passe (transfert, "toujours appliquee") / v2+passe (politique v0, >20 dB
               seulement) / LMMSE+WMMSE robuste 100 it. / Wiener+WMMSE 100 it., reference CSI parfait
               WMMSE 300 it. -> data/pilotes_sites.json
  2. zeroshot : experiments.phase18_refine_npass (reutilise experiments.phase15_refine_eval.{N_EVAL,
               load_refine} + experiments.phase15_diag, memes tirages seed=4242) -- UMi + 3 sites,
               base / 1x..4x passe2 / wmmse300, + WMMSE 30 it. et RZF ajoutes ici (precoders.classical),
               fuite d'interference mediane (leak_db_sig_intf) pour base/1x_passe2/wmmse300, tous jeux
               (dont UMi et Ericsson demandes) -> data/zeroshot.json
  3. wmmse_iters : protocole torch_port.stecath (M=64, K=4, pool+draw+lab_rate, seed=2026), wmmse_gram,
               St-Catherine et Ericsson, SNR IMPOSE 20 et 30 dB (H renormalise a energie moyenne 1 comme
               stecath.ours_input, puis torch_port.stecath.NOISE REECRIT dynamiquement = 10^-SNR/10 --
               c'est un attribut de module, pas le fichier, donc "sans le modifier") -> data/wmmse_iters.json
  4. wmmse_iters_m8k4 : meme balayage d'iterations, mais CSI parfait, M8K4 (reutilise experiments.
               phase15_refine_eval.{N_EVAL, load_refine} + experiments.phase15_diag.{get_datasets,
               subsample}, memes tirages seed=4242 que les parties 2), sur UMi ET les 3 sites, debit
               REEL (bps/Hz) de precoders.classical.wmmse(h, nv, num_iter=I) a 20 et 30 dB, plus les
               deux repere horizontaux (notre base, base + 2e passe) -> data/wmmse_iters_m8k4.json

    python -u -m experiments.dense_curves_dec1 --part pilotes|zeroshot|wmmse_iters|wmmse_iters_m8k4|all [--quick]
"""
import argparse
import json
import os
import time

import numpy as np

from utils import RESULTS, git_commit

DENSE_SNRS = list(range(0, 31, 2))                            # 0,2,...,30
ITERS_WMMSE = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300]
OUT_DIR = os.path.join(RESULTS, "presentation", "2026-12-01", "data")
SITES3 = ["stecath", "decarie", "ericsson"]


def _out(name):
    os.makedirs(OUT_DIR, exist_ok=True)
    return os.path.join(OUT_DIR, name)


# ======================================================================== 1. pilotes -> precodeur


def part_pilotes(quick=False):
    import tensorflow as tf

    import experiments.phase19_pilot_refine as p19

    p19.SNRS = DENSE_SNRS
    p19.PILOTS = [0, 10, 20]
    n_drops = 32 if quick else p19.DROPS
    path = _out("pilotes_sites.json")

    net = p19.load_v2()
    prec = net.precoder
    r15 = p19.load_refine15()
    rt = p19.refine_on(prec, r15)                                             # transfert (memes poids phase15)
    cov = p19.cov_mixture()

    out = {"sets": {}, "meta": {
        "git_commit": git_commit(), "created": time.strftime("%Y-%m-%d %H:%M"),
        "snrs_db": p19.SNRS, "pilots_db": p19.PILOTS, "drops": n_drops,
        "base_v2": "phase7/pilot_rand_ph32_norm_relpow", "refine_transfer": p19.REFINE15,
        "conv_sites": "psi2az",
        "note": ("grille SNR dense (pas 2 dB) ; reutilise experiments.phase19_pilot_refine SANS LE "
                 "MODIFIER (SNRS/PILOTS patches dynamiquement apres import) ; 'v2 + passe (transfert)' "
                 "= passe toujours appliquee (comme dans le JSON sparse) ; 'v2 + passe (transfert, "
                 "politique v0 >20dB)' = nouvelle ligne, passe appliquee seulement si snr>20 (regle v0)")}}
    for name in SITES3:
        t0 = time.time()
        h, cfg = p19.channels(name, n_drops)
        P = lambda x, nv, s, e: prec(x, p19.fill(x, s))
        so = {"csi_parfait": {
            "WMMSE 300 it.": p19.rates(lambda x, nv, s, e: p19.wmmse(x, nv, num_iter=300), h, h),
            "precodeur v2": p19.rates(P, h, h),
            "precodeur v2 + passe (transfert)": p19.rates(lambda x, nv, s, e: rt(x, p19.fill(x, s)), h, h)}}
        for p in p19.PILOTS:
            ls, lm, ev = p19.sound(name, p, h, cfg, cov)
            hh = p19.encode(net, ls)
            v2 = p19.rates(lambda x, nv, s, e: prec(x, p19.fill(x, s)), hh, h)
            r = {"v2": v2,
                 "v2 + passe (transfert)": p19.rates(lambda x, nv, s, e: rt(x, p19.fill(x, s)), hh, h),
                 "v2 + passe (transfert, politique v0 >20dB)": p19.rates(
                     lambda x, nv, s, e: (rt(x, p19.fill(x, s)) if s > 20 else prec(x, p19.fill(x, s))), hh, h),
                 "LMMSE + WMMSE robuste 100 it.": p19.rates(
                     lambda x, nv, s, e: p19.wmmse(x, nv, num_iter=100, err_var=e), lm, h, ev),
                 "Wiener formule fermee + WMMSE 100 it.": p19.rates(
                     lambda x, nv, s, e: p19.wmmse(x, nv, num_iter=100), p19.wiener(ls, p19.KAPPA), h)}
            so[f"pilote{p}"] = r
            print(f"{name} pilote {p} dB : " + " | ".join(
                f"{k} {v[5]:.2f}@10 {v[10]:.2f}@20 {v[15]:.2f}@30" for k, v in r.items()), flush=True)
        out["sets"][name] = so
        json.dump(out, open(path, "w"), indent=1)
        print(f"{name} termine ({time.time() - t0:.0f} s)", flush=True)
    print("->", path, flush=True)
    return path


def check_pilotes(path):
    """Compare aux SNR 10/20/30 dB (indices 5/10/15 de la grille dense) contre le JSON sparse
    d'origine (results/phase19/pilot_refine.json), tolerance 0.05 bps/Hz."""
    orig_path = os.path.join(RESULTS, "phase19", "pilot_refine.json")
    if not os.path.exists(orig_path):
        print("!! pas de JSON d'origine pour phase19, controle ignore", flush=True)
        return
    dense = json.load(open(path))
    orig = json.load(open(orig_path))
    idx_dense = {10: 5, 20: 10, 30: 15}
    idx_orig = {snr: orig["meta"]["snrs_db"].index(snr) for snr in (10, 20, 30)}
    worst = 0.0
    for name in SITES3:
        od, oo = dense["sets"][name], orig["sets"][name]
        for snr in (10, 20, 30):
            for key in ("WMMSE 300 it.", "precodeur v2", "precodeur v2 + passe (transfert)"):
                a = od["csi_parfait"][key][idx_dense[snr]]
                b = oo["csi_parfait"][key][idx_orig[snr]]
                worst = max(worst, abs(a - b))
                if abs(a - b) > 0.05:
                    print(f"!! ecart csi_parfait {name} {key} {snr}dB : dense={a:.3f} orig={b:.3f}", flush=True)
            for pdb in (0, 10, 20):
                if f"pilote{pdb}" not in oo:
                    continue
                for key in ("v2", "v2 + passe (transfert)", "LMMSE + WMMSE robuste 100 it.",
                            "Wiener formule fermee + WMMSE 100 it."):
                    a = od[f"pilote{pdb}"][key][idx_dense[snr]]
                    b = oo[f"pilote{pdb}"][key][idx_orig[snr]]
                    worst = max(worst, abs(a - b))
                    if abs(a - b) > 0.05:
                        print(f"!! ecart pilote{pdb} {name} {key} {snr}dB : dense={a:.3f} orig={b:.3f}", flush=True)
    print(f"controle pilotes_sites : pire ecart dense/sparse = {worst:.4f} bps/Hz (tol 0.05)", flush=True)


# ======================================================================== 2. zero-shot CSI parfait


def part_zeroshot(quick=False):
    import tensorflow as tf

    import experiments.phase18_refine_npass as p18
    from experiments.phase15_diag import get_datasets, leak_db_sig_intf, subsample
    from precoders.classical import rzf, wmmse
    from train import rate_per_sample

    p18.SNRS_PARFAIT = DENSE_SNRS
    if quick:
        p18.N_EVAL = 512
    path = _out("zeroshot.json")
    t0 = time.time()
    net_base = p18.load_base()
    net_refine = p18.load_refine()

    out = {"meta": {"git_commit": git_commit(), "created": time.strftime("%Y-%m-%d %H:%M"),
                     "snrs_db": DENSE_SNRS, "n_eval": p18.N_EVAL, "seed": 4242,
                     "note": ("grille SNR dense (pas 2 dB) ; reutilise experiments.phase18_refine_npass "
                              "SANS LE MODIFIER (SNRS_PARFAIT patche apres import, meme N_EVAL/seed que "
                              "phase15_refine_eval) ; 'wmmse30' et 'rzf' ajoutes ici (precoders.classical, "
                              "memes tirages exacts, seed=4242) -- absents du JSON sparse d'origine")}}
    out["csi_parfait"] = p18.run(net_base, net_refine)

    raw = get_datasets()
    sub = {name: subsample(h, p18.N_EVAL, seed=4242) for name, h in raw.items()}   # memes tirages que p18.run
    for name, h in sub.items():
        t1 = time.time()
        for snr in DENSE_SNRS:
            nv = 10.0 ** (-snr / 10.0)
            w30, wr = wmmse(h, nv, num_iter=30), rzf(h, nv)
            leak30, _, _ = leak_db_sig_intf(h, w30)
            leakr, _, _ = leak_db_sig_intf(h, wr)
            entry = out["csi_parfait"][name][str(snr)]
            entry["wmmse30"] = {"debit": float(np.mean(rate_per_sample(h, w30, nv).numpy())),
                                 "fuite_db_mediane": float(np.median(leak30))}
            entry["rzf"] = {"debit": float(np.mean(rate_per_sample(h, wr, nv).numpy())),
                             "fuite_db_mediane": float(np.median(leakr))}
        print(f"{name} wmmse30/rzf ajoutes ({time.time() - t1:.0f} s)", flush=True)
    json.dump(out, open(path, "w"), indent=1)
    print(f"-> {path} ({time.time() - t0:.0f} s)", flush=True)
    return path


def check_zeroshot(path):
    """Compare aux SNR 0/10/20/30 dB contre results/phase18/refine_npass.json (base/1x_passe2/wmmse300),
    tolerance 0.05 bps/Hz."""
    orig_path = os.path.join(RESULTS, "phase18", "refine_npass.json")
    if not os.path.exists(orig_path):
        print("!! pas de JSON d'origine pour phase18, controle ignore", flush=True)
        return
    dense = json.load(open(path))["csi_parfait"]
    orig = json.load(open(orig_path))["csi_parfait"]
    worst = 0.0
    for name in orig:
        for snr in (0, 10, 20, 30):
            if str(snr) not in orig[name] or str(snr) not in dense.get(name, {}):
                continue
            for key in ("base", "1x_passe2", "wmmse300"):
                a = dense[name][str(snr)][key]["debit"]
                b = orig[name][str(snr)][key]["debit"]
                worst = max(worst, abs(a - b))
                if abs(a - b) > 0.05:
                    print(f"!! ecart zeroshot {name} {key} {snr}dB : dense={a:.3f} orig={b:.3f}", flush=True)
    print(f"controle zeroshot : pire ecart dense/sparse = {worst:.4f} bps/Hz (tol 0.05)", flush=True)


# ======================================================================== 3. WMMSE vs iterations (torch_port)


def part_wmmse_iters(quick=False):
    import torch

    import torch_port.stecath as st
    from torch_port.energy_classical import counts_wmmse_gram, energy_uJ

    path = _out("wmmse_iters.json")
    t0 = time.time()
    n_samples = 1000 if quick else 20000
    sites, snrs = ["stecath", "ericsson"], [20, 30]
    noise0 = st.NOISE
    out = {"meta": {"protocol": "torch_port.stecath (M=64, K=4, pool+draw+lab_rate)", "iters": ITERS_WMMSE,
                     "snrs_db": snrs, "n_samples": n_samples, "seed": 2026,
                     "note": ("H renormalise a energie moyenne 1 par echantillon (comme stecath.ours_input) "
                              "puis torch_port.stecath.NOISE REECRIT dynamiquement (= 10^-SNR/10, attribut "
                              "de module, le fichier n'est pas modifie) pour imposer le SNR demande, au lieu "
                              "du bruit physique fixe 1e-13 (affaiblissement de parcours reel). wmmse_gram "
                              "= meme precodeur que wmmse() (ecart < 1e-7, verifie dans torch_port."
                              "energy_classical). energy_uJ_16b = modele d'energie de "
                              "torch_port.energy_classical (hypothese 16 bits, PAS une mesure materielle "
                              "auditee -- cf. results/stecath/energy_audit.json pour les valeurs auditees "
                              "sur les points sparses existants)")}}
    for site in sites:
        P = st.pool(site)
        H = st.draw(P, n_samples, seed=2026)
        e = (torch.conj(H).abs() ** 2).mean(dim=(1, 2))
        Hn = H / torch.sqrt(e)[:, None, None].to(H.dtype)
        site_out = {"iters": ITERS_WMMSE, "mac": [], "energy_uJ_16b": []}
        for it in ITERS_WMMSE:
            mac, act = counts_wmmse_gram(it)
            site_out["mac"].append(mac)
            site_out["energy_uJ_16b"].append(energy_uJ(mac, act, 16))
        for snr in snrs:
            st.NOISE = 10.0 ** (-snr / 10.0)
            rates = []
            with torch.no_grad():
                for it in ITERS_WMMSE:
                    W = st.batched(lambda h, it=it: st.wmmse_gram(h, it), Hn, bs=4096)
                    rates.append(float(st.lab_rate(W, Hn).mean()))
            site_out[f"rate_{snr}dB"] = rates
            print(f"{site} {snr}dB : " + " ".join(f"I={it}:{r:.2f}" for it, r in zip(ITERS_WMMSE, rates)),
                  flush=True)
        out[site] = site_out
    st.NOISE = noise0
    json.dump(out, open(path, "w"), indent=1)
    print(f"-> {path} ({time.time() - t0:.0f} s)", flush=True)
    return path


# ======================================================================== 4. WMMSE vs iterations, M8K4 CSI parfait


def part_wmmse_iters_m8k4(quick=False):
    import tensorflow as tf

    from experiments.phase14_finetune import load_base
    from experiments.phase15_diag import get_datasets, subsample
    from experiments.phase15_refine_eval import N_EVAL, load_refine
    from precoders.classical import wmmse
    from train import rate_per_sample

    path = _out("wmmse_iters_m8k4.json")
    t0 = time.time()
    n_eval = 512 if quick else N_EVAL
    snrs = [20, 30]
    net_base = load_base()
    net_refine = load_refine()
    raw = get_datasets()
    sub = {name: subsample(h, n_eval, seed=4242) for name, h in raw.items()}   # memes tirages que phase15_refine_eval
    out = {"meta": {"git_commit": git_commit(), "created": time.strftime("%Y-%m-%d %H:%M"),
                     "iters": ITERS_WMMSE, "snrs_db": snrs, "n_eval": n_eval, "seed": 4242,
                     "note": ("CSI parfait, M8K4 ; reutilise experiments.phase15_refine_eval.{N_EVAL, "
                              "load_refine} et experiments.phase15_diag.{get_datasets, subsample} SANS LES "
                              "MODIFIER (memes tirages seed=4242 que les parties 'zeroshot') ; debit REEL "
                              "(bps/Hz, pas en %) de precoders.classical.wmmse a chaque I ; rate_base_*/"
                              "rate_base_passe2_* = reperes horizontaux (notre precodeur de base / base + "
                              "2e passe), memes reseaux que la partie 'zeroshot'")}}
    for name, h in sub.items():
        site_out = {"iters": ITERS_WMMSE}
        for snr in snrs:
            nv = 10.0 ** (-snr / 10.0)
            snr_t = tf.fill([h.shape[0]], float(snr))
            rate_base = float(tf.reduce_mean(rate_per_sample(h, net_base(h, snr_t), nv)))
            rate_refine = float(tf.reduce_mean(rate_per_sample(h, net_refine(h, snr_t), nv)))
            rates = [float(tf.reduce_mean(rate_per_sample(h, wmmse(h, nv, num_iter=it), nv))) for it in ITERS_WMMSE]
            site_out[f"rate_wmmse_{snr}dB"] = rates
            site_out[f"rate_base_{snr}dB"] = rate_base
            site_out[f"rate_base_passe2_{snr}dB"] = rate_refine
            print(f"{name} {snr}dB : base {rate_base:.2f}  base+passe2 {rate_refine:.2f}  " +
                  " ".join(f"I={it}:{r:.2f}" for it, r in zip(ITERS_WMMSE, rates)), flush=True)
        out[name] = site_out
    json.dump(out, open(path, "w"), indent=1)
    print(f"-> {path} ({time.time() - t0:.0f} s)", flush=True)
    return path


def check_wmmse_iters_m8k4(path):
    """Repere base / base+passe2 / wmmse(I=300) compares a results/phase18/refine_npass.json
    (meme reseau, memes tirages), tolerance 0.05 bps/Hz."""
    orig_path = os.path.join(RESULTS, "phase18", "refine_npass.json")
    if not os.path.exists(orig_path):
        print("!! pas de JSON d'origine pour phase18, controle ignore", flush=True)
        return
    dense = json.load(open(path))
    orig = json.load(open(orig_path))["csi_parfait"]
    worst = 0.0
    for name in orig:
        if name not in dense:
            continue
        for snr in (20, 30):
            if str(snr) not in orig[name]:
                continue
            checks = [(f"rate_base_{snr}dB", orig[name][str(snr)]["base"]["debit"]),
                      (f"rate_base_passe2_{snr}dB", orig[name][str(snr)]["1x_passe2"]["debit"]),
                      (f"rate_wmmse_{snr}dB[-1]", orig[name][str(snr)]["wmmse300"]["debit"])]
            for tag, b in checks:
                a = dense[name][f"rate_wmmse_{snr}dB"][-1] if tag.endswith("[-1]") else dense[name][tag]
                worst = max(worst, abs(a - b))
                if abs(a - b) > 0.05:
                    print(f"!! ecart wmmse_iters_m8k4 {name} {tag} {snr}dB : dense={a:.3f} orig={b:.3f}",
                          flush=True)
    print(f"controle wmmse_iters_m8k4 : pire ecart dense/sparse = {worst:.4f} bps/Hz (tol 0.05)", flush=True)


# ======================================================================== main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all",
                     choices=["pilotes", "zeroshot", "wmmse_iters", "wmmse_iters_m8k4", "all"])
    ap.add_argument("--quick", action="store_true", help="tirages/echantillons reduits, pour verifier le script")
    a = ap.parse_args()
    if a.part in ("pilotes", "all"):
        p = part_pilotes(a.quick)
        if not a.quick:
            check_pilotes(p)
    if a.part in ("zeroshot", "all"):
        p = part_zeroshot(a.quick)
        if not a.quick:
            check_zeroshot(p)
    if a.part in ("wmmse_iters", "all"):
        part_wmmse_iters(a.quick)
    if a.part in ("wmmse_iters_m8k4", "all"):
        p = part_wmmse_iters_m8k4(a.quick)
        if not a.quick:
            check_wmmse_iters_m8k4(p)


if __name__ == "__main__":
    main()
