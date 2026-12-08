"""Phase 19 -- ecart entre graines de la 2e passe (RefineNet, demande du 2026-11-30). Compare la
passe entrainee avec la graine 0 (weights/phase15/refine_L4.weights.h5, utilisee partout jusqu'ici)
a celle entrainee avec la graine 1 (weights/phase19/refine_L4_s1.weights.h5, experiments/phase19_
refine_seed1.py), EVALUATION SEULE, dans les deux cadres deja utilises :

  1. CSI parfait, EXACTEMENT comme experiments/phase15_refine_eval.py (meme get_datasets/subsample,
     phase15_diag, N_EVAL=16384, graine 4242), UMi + 3 sites, SNR 10/20/30 dB.
  2. Chaine depuis les pilotes, EXACTEMENT comme experiments/phase19_pilot_refine.py (import des
     memes fonctions, SANS LES MODIFIER), 3 sites, pilote 20 dB, SNR 20/30 dB : la passe (graine 0
     ou 1) transferee sur la base v2 (refine_on), comme "v2 + passe (transfert)" dans ce script.

    python -u -m experiments.phase19_refine_seed1_eval
"""
import json
import os
import time

import numpy as np
import tensorflow as tf

from experiments.phase14_finetune import load_base
from experiments.phase15_diag import get_datasets, subsample
from models.refine import RefineNet
from experiments.phase19_pilot_refine import (
    DROPS, SITES, channels, encode, fill, flat, load_v2, refine_on, sound)
from precoders.classical import wmmse
from experiments.phase7_context import cov_mixture
from train import rate_per_sample
from utils import RESULTS, git_commit

REFINE_S0 = "/export/tmp/sala/freqctx/weights/phase15/refine_L4.weights.h5"
REFINE_S1 = "/export/tmp/sala/freqctx/weights/phase19/refine_L4_s1.weights.h5"
OUT_PATH = os.path.join(RESULTS, "phase19", "refine_seed1.json")
N_EVAL, SEED_SUBSAMPLE = 16384, 4242                 # memes que phase15_refine_eval
SNRS_PARFAIT = [10, 20, 30]
PILOTE, SNRS_CHAINE = 20, [20, 30]
CHUNK = 8192


def load_refine_seed(weights_path):
    """RefineNet sur la base phase13 (phase14_finetune.load_base), poids propres de `weights_path`
    (le fichier contient aussi la base, identique dans les deux graines -- cf. phase15_refine.py)."""
    base = load_base()
    base.trainable = False
    net = RefineNet(base, d=16, hidden=32, layers=4)
    net(tf.zeros([1, 4, 8], tf.complex64), tf.zeros([1]))
    net.load_weights(weights_path)
    return net


def rates_at(fn, x, h, snrs, err=None):
    x, h = flat(x), flat(h)
    err = None if err is None else flat(err)
    out = []
    for snr in snrs:
        nv = 10.0 ** (-snr / 10.0)
        r = [rate_per_sample(h[i:i + CHUNK], fn(x[i:i + CHUNK], nv, snr,
                                                 None if err is None else err[i:i + CHUNK]), nv)
             for i in range(0, x.shape[0], CHUNK)]
        out.append(float(tf.reduce_mean(tf.concat(r, 0))))
    return out


def part_parfait(net0, net1):
    raw = get_datasets()                                            # umi + 3 sites
    sub = {name: subsample(h, N_EVAL, seed=SEED_SUBSAMPLE) for name, h in raw.items()}
    out = {}
    for name, h in sub.items():
        entry = {}
        r0 = rates_at(lambda x, nv, s, e: net0(x, fill(x, s)), h, h, SNRS_PARFAIT)
        r1 = rates_at(lambda x, nv, s, e: net1(x, fill(x, s)), h, h, SNRS_PARFAIT)
        for i, snr in enumerate(SNRS_PARFAIT):
            entry[str(snr)] = {"graine0": r0[i], "graine1": r1[i], "diff_1_moins_0": r1[i] - r0[i]}
        out[name] = entry
        print(f"[parfait] {name:10s} : " + " | ".join(
            f"{snr}dB g0={entry[str(snr)]['graine0']:.3f} g1={entry[str(snr)]['graine1']:.3f} "
            f"diff={entry[str(snr)]['diff_1_moins_0']:+.3f}" for snr in SNRS_PARFAIT), flush=True)
    return out


def part_chaine(prec, rt0, rt1, net_v2):
    cov = cov_mixture()
    out = {}
    for site in SITES:
        h, cfg = channels(site, DROPS)
        ls, lm, ev = sound(site, PILOTE, h, cfg, cov)
        hh = encode(net_v2, ls)
        v2 = rates_at(lambda x, nv, s, e: prec(x, fill(x, s)), hh, h, SNRS_CHAINE)
        r0 = rates_at(lambda x, nv, s, e: rt0(x, fill(x, s)), hh, h, SNRS_CHAINE)
        r1 = rates_at(lambda x, nv, s, e: rt1(x, fill(x, s)), hh, h, SNRS_CHAINE)
        entry = {}
        for i, snr in enumerate(SNRS_CHAINE):
            entry[str(snr)] = {"v2": v2[i], "graine0": r0[i], "graine1": r1[i],
                                "diff_1_moins_0": r1[i] - r0[i]}
        out[site] = entry
        print(f"[chaine pilote{PILOTE}] {site:10s} : " + " | ".join(
            f"{snr}dB v2={entry[str(snr)]['v2']:.3f} g0={entry[str(snr)]['graine0']:.3f} "
            f"g1={entry[str(snr)]['graine1']:.3f} diff={entry[str(snr)]['diff_1_moins_0']:+.3f}"
            for snr in SNRS_CHAINE), flush=True)
    return out


def summarize(parfait, chaine):
    diffs = [e["diff_1_moins_0"] for by_snr in parfait.values() for e in by_snr.values()]
    diffs += [e["diff_1_moins_0"] for by_snr in chaine.values() for e in by_snr.values()]
    diffs = np.array(diffs)
    return {"n_comparaisons": int(diffs.shape[0]), "ecart_moyen_abs": float(np.mean(np.abs(diffs))),
            "ecart_max_abs": float(np.max(np.abs(diffs))), "ecart_min": float(np.min(diffs)),
            "ecart_max": float(np.max(diffs))}


def main():
    os.makedirs(os.path.join(RESULTS, "phase19"), exist_ok=True)
    t0 = time.time()
    net0 = load_refine_seed(REFINE_S0)
    net1 = load_refine_seed(REFINE_S1)

    out = {"meta": {"git_commit": git_commit(), "created": time.strftime("%Y-%m-%d %H:%M"),
                    "refine_seed0": REFINE_S0, "refine_seed1": REFINE_S1,
                    "snrs_parfait_db": SNRS_PARFAIT, "pilote_db": PILOTE, "snrs_chaine_db": SNRS_CHAINE}}
    out["csi_parfait"] = part_parfait(net0, net1)
    json.dump(out, open(OUT_PATH, "w"), indent=1)

    net_v2 = load_v2()
    prec = net_v2.precoder
    rt0 = refine_on(prec, net0)
    rt1 = refine_on(prec, net1)
    out["chaine_pilote20"] = part_chaine(prec, rt0, rt1, net_v2)
    out["ecart_entre_graines"] = summarize(out["csi_parfait"], out["chaine_pilote20"])
    json.dump(out, open(OUT_PATH, "w"), indent=1)
    print("ecart entre graines :", out["ecart_entre_graines"], flush=True)
    print(f"-> {OUT_PATH} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
