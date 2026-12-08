"""Phase 20, tache P1 -- complements au banc de la phase 19 (memes canaux, memes sondages, M8K4) demandes par la relecture :
  1. reference RZF + allocation de puissance par water-filling (precoders.classical.rzf_wf), sur LMMSE et sur Wiener ;
  2. borne WMMSE a DEPARTS MULTIPLES en CSI parfait (depart RZF, depart reseau v2, 2 departs aleatoires ; 200 it.,
     on garde le meilleur par echantillon) -- WMMSE 300 depuis RZF n'est qu'un optimum local ;
  3. equite : debit par utilisateur (moyenne sur les SC d'un tirage) : part des utilisateurs servis (> 0,1 bps/Hz),
     10e, 25e et 50e percentiles (le 5e vaut 0 pour toutes les methodes : le debit somme eteint les plus faibles).
Les lignes v0 / Wiener + WMMSE / LMMSE + WMMSE robuste sont recalculees sur les memes estimations (controle).

    python -u -m experiments.phase20_bench [--quick] [--sets umi,ericsson]
"""
import argparse
import json
import os
import time

import numpy as np
import tensorflow as tf

from experiments.phase12_robust import KAPPA
from experiments.phase12_wiener import wiener
from experiments.phase19_pilot_refine import (SETS, PILOTS, SNRS, channels, encode, fill, load_refine15, load_v2,
                                              refine_on, sound)
from experiments.phase7_context import cov_mixture
from metrics import sinr
from precoders.classical import normalize_power, rzf, rzf_wf, wmmse
from utils import RESULTS, git_commit

OUT = os.path.join(RESULTS, "phase20_bench")
CHUNK = 8192


def per_user(fn, x, h, err=None):
    """{snr: (debit somme moyen, debits par utilisateur [D*K] moyennes sur les SC)}."""
    D, F, K, M = h.shape
    xf, hf = tf.reshape(x, [-1, K, M]), tf.reshape(h, [-1, K, M])
    ef = None if err is None else tf.reshape(err, [-1, K, M])
    out = {}
    for snr in SNRS:
        nv = 10.0 ** (-snr / 10.0)
        r = []
        for i in range(0, xf.shape[0], CHUNK):
            w = fn(xf[i:i + CHUNK], nv, snr, None if ef is None else ef[i:i + CHUNK])
            r.append(tf.math.log(1.0 + sinr(hf[i:i + CHUNK], w, nv)) / np.log(2.0))
        ru = tf.reduce_mean(tf.reshape(tf.concat(r, 0), [D, F, K]), axis=1)     # [D, K]
        out[snr] = (float(tf.reduce_mean(tf.reduce_sum(ru, -1))), ru.numpy().ravel())
    return out


def summarize(pu):
    return {"somme": [pu[s][0] for s in SNRS],
            "servis_frac": [float(np.mean(pu[s][1] > 0.1)) for s in SNRS],        # part des utilisateurs a > 0,1 bps/Hz
            "p10_utilisateur": [float(np.percentile(pu[s][1], 10)) for s in SNRS],
            "p25_utilisateur": [float(np.percentile(pu[s][1], 25)) for s in SNRS],
            "p50_utilisateur": [float(np.percentile(pu[s][1], 50)) for s in SNRS]}


def multistart(h, nv, prec, snr, iters=200, n_rand=2, seed=0):
    """Meilleur debit par echantillon parmi WMMSE depuis RZF, depuis le reseau, et depuis n_rand departs aleatoires."""
    starts = [None, prec(h, fill(h, snr))]
    g = tf.random.Generator.from_seed(seed)
    K, M = h.shape[-2], h.shape[-1]
    for _ in range(n_rand):
        starts.append(normalize_power(tf.complex(g.normal([h.shape[0], M, K]), g.normal([h.shape[0], M, K]))))
    best, best_r = None, None
    for s0 in starts:
        w = tf.cast(wmmse(h, nv, num_iter=iters, init=s0), tf.complex64)
        r = tf.reduce_sum(tf.math.log(1.0 + sinr(h, w, nv)), -1)
        if best is None:
            best, best_r = w, r
        else:
            m = tf.cast(r > best_r, w.dtype)[:, None, None]
            best, best_r = m * w + (1 - m) * best, tf.maximum(r, best_r)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sets", default=None)
    a = ap.parse_args()
    n_drops = 16 if a.quick else 192
    sets = a.sets.split(",") if a.sets else (["umi", "ericsson"] if a.quick else SETS)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "bench_quick.json" if a.quick else "bench.json")
    out = json.load(open(path)) if os.path.exists(path) else {"sets": {}}
    out["meta"] = {"git_commit": git_commit(), "created": time.strftime("%Y-%m-%d %H:%M"), "snrs_db": SNRS,
                   "pilots_db": PILOTS, "drops": n_drops, "multistart": "WMMSE 200 it. depuis RZF, reseau v2, 2 aleatoires"}
    net = load_v2()
    prec = net.precoder
    rt = refine_on(prec, load_refine15())
    v0 = lambda x, nv, s, e: (rt if s > 20 else prec)(x, fill(x, s))
    cov = cov_mixture()
    for name in sets:
        t0 = time.time()
        h, cfg = channels(name, n_drops)
        so = out["sets"].setdefault(name, {})
        so["csi_parfait"] = {
            "WMMSE departs multiples (200 it.)": summarize(per_user(lambda x, nv, s, e: multistart(x, nv, prec, s), h, h)),
            "WMMSE 300 it. (depart RZF)": summarize(per_user(lambda x, nv, s, e: wmmse(x, nv, num_iter=300), h, h)),
            "RZF + water-filling": summarize(per_user(lambda x, nv, s, e: rzf_wf(x, nv), h, h)),
            "v0 (precodeur)": summarize(per_user(v0, h, h))}
        print(f"{name} CSI parfait : " + " | ".join(f"{k} {v['somme'][1]:.2f}@20 {v['somme'][3]:.2f}@30"
                                                   for k, v in so["csi_parfait"].items()), flush=True)
        for p in PILOTS:
            ls, lm, ev = sound(name, p, h, cfg, cov)
            hh, wn = encode(net, ls), wiener(ls, KAPPA)
            r = {"v0": summarize(per_user(v0, hh, h)),
                 "Wiener + WMMSE 100 it.": summarize(per_user(lambda x, nv, s, e: wmmse(x, nv, num_iter=100), wn, h)),
                 "LMMSE + WMMSE robuste 100 it.": summarize(per_user(
                     lambda x, nv, s, e: wmmse(x, nv, num_iter=100, err_var=e), lm, h, ev)),
                 "LMMSE + RZF + water-filling": summarize(per_user(lambda x, nv, s, e: rzf_wf(x, nv), lm, h)),
                 "Wiener + RZF + water-filling": summarize(per_user(lambda x, nv, s, e: rzf_wf(x, nv), wn, h)),
                 "LMMSE + RZF": summarize(per_user(lambda x, nv, s, e: rzf(x, nv), lm, h))}
            so[f"pilote{p}"] = r
            print(f"{name} pilote {p} : " + " | ".join(f"{k} {v['somme'][1]:.2f}/{v['servis_frac'][1]:.2f}@20"
                                                       for k, v in r.items()), flush=True)
        json.dump(out, open(path, "w"), indent=1)
        print(f"{name} termine ({time.time() - t0:.0f} s)", flush=True)
    print("->", path, flush=True)


if __name__ == "__main__":
    main()
