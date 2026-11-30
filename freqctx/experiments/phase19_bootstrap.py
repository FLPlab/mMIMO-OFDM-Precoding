"""Phase 19 -- intervalles de confiance a 95 % par bootstrap APPARIE sur les tirages (demande du
2026-11-30, rigueur sur les chiffres pour le point du 1er decembre). Les debits par tirage n'etaient
pas sauvegardes (seule la moyenne l'etait) : ce script REEVALUE, avec les MEMES modeles, poids et
tirages que les scripts d'origine, en gardant le debit par tirage (moyenne sur les SC d'un meme
canal, le "tirage" etant une realisation de canal = un drop).

  (a) Chaine depuis les pilotes (reprend experiments/phase19_pilot_refine.py, import des memes
      fonctions/constantes, SANS LES MODIFIER) : v0 (= precodeur v2 + passe 2 transferee, phase 15)
      contre la MEILLEURE chaine classique (LMMSE + WMMSE robuste 100 it. ou Wiener + WMMSE 100 it.,
      choisie par site/pilote/SNR sur la moyenne des tirages), et le gain de la 2e passe (v0 - v2).
      Sites du labo seulement (St-Catherine, Decarie, Ericsson), pilote 0/10/20 dB, SNR 20/30 dB,
      192 tirages (memes graines de bruit de sondage que l'original).
  (b) Zero-shot CSI parfait (reprend experiments/phase15_refine_eval.py, meme base, meme passe 2,
      memes cellules/graine que phase15_diag.get_datasets -- mais SANS le sous-echantillonnage a
      16384 : tous les 64 tirages par site, toutes les SC) : base + passe 2 - WMMSE 300 it., sites
      du labo, SNR 20/30 dB.

Bootstrap : 2000 reechantillonnages (avec remise) des tirages, APPARIE (meme tirage resample pour
les deux methodes comparees), graine fixe. "Significatif" = l'IC95% exclut 0.

    python -u -m experiments.phase19_bootstrap [--quick] [--n-boot 2000]
"""
import argparse
import json
import os
import time

import numpy as np
import tensorflow as tf
from sionna.phy.channel import subcarrier_frequencies

from config import SystemConfig
from experiments.phase12_robust import KAPPA
from experiments.phase12_wiener import wiener
from experiments.phase13_lab import read_cells
from experiments.phase14_finetune import TEST_DROPS, load_base, site_drops
from experiments.phase15_refine_eval import load_refine
from experiments.phase19_pilot_refine import (
    DROPS, PILOTS, SITES, channels, encode, fill, load_refine15, load_v2, refine_on, sound)
from precoders.classical import wmmse
from experiments.phase7_context import cov_mixture
from train import rate_per_sample
from utils import RESULTS, git_commit

TARGET_SNRS = [20, 30]
CHUNK = 8192
N_BOOT = 2000


def flatten(t):
    return tf.reshape(t, [-1, t.shape[-2], t.shape[-1]])


def per_draw_rate(fn, x, h, n_drops, f, snr, err=None):
    """Debit par tirage [n_drops] (moyenne sur les F SC d'un meme tirage), SNR de donnees fixe."""
    xf, hf = flatten(x), flatten(h)
    errf = None if err is None else flatten(err)
    nv = 10.0 ** (-snr / 10.0)
    chunks = []
    for i in range(0, xf.shape[0], CHUNK):
        w = fn(xf[i:i + CHUNK], nv, snr, None if errf is None else errf[i:i + CHUNK])
        chunks.append(rate_per_sample(hf[i:i + CHUNK], w, nv))
    r = tf.concat(chunks, 0).numpy()
    assert r.shape[0] == n_drops * f
    return r.reshape(n_drops, f).mean(axis=1)


def bootstrap_ci(diff, n_boot, seed=0):
    """diff [n] (deja apparie, meme tirage pour les 2 methodes). Renvoie moyenne, IC95%, significativite."""
    n = diff.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(diff.mean()), "ci95": [float(lo), float(hi)],
            "significant": bool(lo > 0 or hi < 0), "n_tirages": int(n), "n_boot": int(n_boot)}


def site_datasets():
    """{"stecath"/"decarie"/"ericsson": [64, F, 4, 8]} -- EXACTEMENT experiments.phase15_diag.get_datasets
    pour les sites (meme moitie "test", meme graine 77, meme TEST_DROPS=64), sans calculer UMi (inutile ici)."""
    cfg = SystemConfig()
    freqs = subcarrier_frequencies(cfg.num_sc, cfg.subcarrier_spacing).numpy()
    out = {}
    for site in SITES:
        cells = read_cells(site, "psi2az")
        test = cells[1::2]
        out[site] = site_drops(test, TEST_DROPS, freqs, seed=77, per_sc=False)
    return out


def part_a(out, path, sites, pilots, n_boot):
    """Chaine depuis les pilotes : v0 - meilleure classique, et v0 - v2."""
    net = load_v2()
    prec = net.precoder
    r15 = load_refine15()
    rt = refine_on(prec, r15)
    cov = cov_mixture()
    out.setdefault("chain_from_pilots", {})
    for site in sites:
        h, cfg = channels(site, DROPS)
        n_drops, f = h.shape[0], h.shape[1]
        site_out = out["chain_from_pilots"].setdefault(site, {})
        for p in pilots:
            t0 = time.time()
            ls, lm, ev = sound(site, p, h, cfg, cov)
            hh = encode(net, ls)
            wi = wiener(ls, KAPPA)
            pilot_out = {}
            for snr in TARGET_SNRS:
                v2_arr = per_draw_rate(lambda x, nv, s, e: prec(x, fill(x, s)), hh, h, n_drops, f, snr)
                rt_arr = per_draw_rate(lambda x, nv, s, e: rt(x, fill(x, s)), hh, h, n_drops, f, snr)
                lmm_arr = per_draw_rate(lambda x, nv, s, e: wmmse(x, nv, num_iter=100, err_var=e),
                                        lm, h, n_drops, f, snr, err=ev)
                wie_arr = per_draw_rate(lambda x, nv, s, e: wmmse(x, nv, num_iter=100), wi, h, n_drops, f, snr)
                if lmm_arr.mean() >= wie_arr.mean():
                    best_name, best_arr = "LMMSE + WMMSE robuste 100 it.", lmm_arr
                else:
                    best_name, best_arr = "Wiener + WMMSE 100 it.", wie_arr
                ci_best = bootstrap_ci(rt_arr - best_arr, n_boot)
                ci_v2 = bootstrap_ci(rt_arr - v2_arr, n_boot)
                pilot_out[str(snr)] = {
                    "v0_mean": float(rt_arr.mean()), "v2_mean": float(v2_arr.mean()),
                    "lmmse_wmmse100_mean": float(lmm_arr.mean()), "wiener_wmmse100_mean": float(wie_arr.mean()),
                    "meilleure_classique": best_name,
                    "v0_moins_meilleure_classique": ci_best,
                    "v0_moins_v2_gain_passe2": ci_v2}
                print(f"[a] {site} pilote{p} {snr}dB : v0 {rt_arr.mean():.3f}  v2 {v2_arr.mean():.3f}  "
                      f"{best_name} {best_arr.mean():.3f}  |  v0-classique {ci_best['mean']:+.3f} "
                      f"IC[{ci_best['ci95'][0]:+.3f},{ci_best['ci95'][1]:+.3f}] sig={ci_best['significant']}  |  "
                      f"gain passe2 {ci_v2['mean']:+.3f} IC[{ci_v2['ci95'][0]:+.3f},{ci_v2['ci95'][1]:+.3f}] "
                      f"sig={ci_v2['significant']}", flush=True)
            site_out[f"pilote{p}"] = pilot_out
            json.dump(out, open(path, "w"), indent=1)
            print(f"[a] {site} pilote{p} termine ({time.time() - t0:.0f} s)", flush=True)
    return out


def part_b(out, path, sites, n_boot):
    """Zero-shot CSI parfait : base + passe2 - WMMSE 300 it."""
    net_base = load_base()
    net_refine = load_refine()
    data = site_datasets()
    out.setdefault("zero_shot_perfect_csi", {})
    for site in sites:
        t0 = time.time()
        h = data[site]
        n_drops, f = h.shape[0], h.shape[1]
        site_out = {}
        for snr in TARGET_SNRS:
            base_arr = per_draw_rate(lambda x, nv, s, e: net_base(x, fill(x, s)), h, h, n_drops, f, snr)
            refine_arr = per_draw_rate(lambda x, nv, s, e: net_refine(x, fill(x, s)), h, h, n_drops, f, snr)
            wmmse_arr = per_draw_rate(lambda x, nv, s, e: wmmse(x, nv, num_iter=300), h, h, n_drops, f, snr)
            ci = bootstrap_ci(refine_arr - wmmse_arr, n_boot)
            site_out[str(snr)] = {"base_mean": float(base_arr.mean()), "base_passe2_mean": float(refine_arr.mean()),
                                   "wmmse300_mean": float(wmmse_arr.mean()),
                                   "base_passe2_moins_wmmse300": ci}
            print(f"[b] {site} {snr}dB : base {base_arr.mean():.3f}  base+passe2 {refine_arr.mean():.3f}  "
                  f"WMMSE300 {wmmse_arr.mean():.3f}  |  diff {ci['mean']:+.3f} "
                  f"IC[{ci['ci95'][0]:+.3f},{ci['ci95'][1]:+.3f}] sig={ci['significant']}", flush=True)
        out["zero_shot_perfect_csi"][site] = site_out
        json.dump(out, open(path, "w"), indent=1)
        print(f"[b] {site} termine ({time.time() - t0:.0f} s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1 site, pilote 20 seulement, 32 tirages, 200 boot")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    n_boot = 200 if a.quick else a.n_boot
    sites = SITES[:1] if a.quick else SITES
    pilots = [20] if a.quick else PILOTS
    out_dir = os.path.join(RESULTS, "phase19")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "bootstrap_quick.json" if a.quick else "bootstrap.json")

    out = json.load(open(path)) if os.path.exists(path) else {}
    out["meta"] = {"git_commit": git_commit(), "created": time.strftime("%Y-%m-%d %H:%M"),
                   "n_boot": n_boot, "target_snrs_db": TARGET_SNRS, "pilots_db": pilots, "sites": sites,
                   "unite_bootstrap": "tirage (drop) = moyenne sur les SC, meme tirage pour les 2 methodes",
                   "sources": "experiments.phase19_pilot_refine (a), experiments.phase15_refine_eval + "
                               "experiments.phase15_diag.get_datasets sans sous-echantillonnage (b)"}
    t0 = time.time()
    out = part_a(out, path, sites, pilots, n_boot)
    out = part_b(out, path, sites, n_boot)
    json.dump(out, open(path, "w"), indent=1)
    print(f"-> {path} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
