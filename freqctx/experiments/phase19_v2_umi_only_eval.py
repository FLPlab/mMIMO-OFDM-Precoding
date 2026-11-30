"""Phase 19 -- evaluation du modele reentraine sur UMi SEUL (experiments.phase19_v2_umi_only_train,
poids weights/phase19/v2_umi_only.weights.h5), face a la base v2 (melange UMi+UMa+RMa). Reutilise
TEL QUEL le pipeline d'evaluation de experiments.phase19_pilot_refine (channels/sound/encode/rates,
memes tirages/graines, memes jeux, meme sondage avec controle de puissance montant) ; fichier non
modifie. SANS 2e passe (RefineNet) pour isoler l'effet du scenario d'entrainement sur l'encodeur +
precodeur seuls.

Jeux : UMi / UMa / RMa (phase11_power, puissances reelles) et les 3 sites du labo (phase13_lab,
psi2az, lancer de rayons, jamais vus a l'entrainement). Pilote 0 / 10 / 20 dB, SNR 10 / 20 / 30 dB.
La reference "v2 (melange)" est reprise de results/phase19/pilot_refine.json (meme pipeline, deja
calculee, SNRS_FULL = [10, 20, 25, 30]).

    python -u -m experiments.phase19_v2_umi_only_eval [--quick] [--sets umi,ericsson]
"""
import argparse
import json
import os
import time

import tensorflow as tf

from config import SystemConfig
from experiments.phase7_context import PRECODER, cov_mixture
from experiments.phase19_pilot_refine import OUT as V2_MIXTURE_OUT
from experiments.phase19_pilot_refine import PILOTS, SETS, SNRS, channels, encode, fill, rates, sound
from models.delay_domain import DelayDomainPrecoder
from utils import RESULTS, git_commit

# `rates` (importee de phase19_pilot_refine) boucle sur le SNRS global DE CE MODULE-LA (fermeture sur
# son propre espace de noms) : on reutilise sa valeur [10, 20, 25, 30] telle quelle (memes tirages,
# aucune re-estimation requise) plutot que de la restreindre -- le rapport final ne garde que 10/20/30.
REPORT_SNRS = [10, 20, 30]
W19 = "/export/tmp/sala/freqctx/weights/phase19"
WEIGHTS = os.path.join(W19, "v2_umi_only.weights.h5")
OUT = os.path.join(RESULTS, "phase19", "v2_umi_only.json")


def load_umi_only():
    cfg = SystemConfig()
    net = DelayDomainPrecoder(cfg.num_sc, cfg.num_users, cfg.num_bs_ant, banded=True, oversample=2,
                              precoder_arch="pair", **dict(PRECODER, hidden=32, inp="norm"))
    net(tf.zeros([1, cfg.num_sc, cfg.num_users, cfg.num_bs_ant], tf.complex64), tf.zeros([1]))
    net.load_weights(WEIGHTS)
    return net


def mixture_ref():
    """v2 (melange) deja calcule par phase19_pilot_refine : on relit son JSON (meme pipeline, memes
    tirages, memes SNRS_db [10,20,25,30]), on ne recalcule rien."""
    d = json.load(open(V2_MIXTURE_OUT))
    assert d["meta"]["snrs_db"] == SNRS, (d["meta"]["snrs_db"], SNRS)
    out = {}
    for name, so in d["sets"].items():
        out[name] = {f"pilote{p}": so[f"pilote{p}"]["v2"] for p in PILOTS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="32 tirages, UMi et Ericsson, fichier _quick")
    ap.add_argument("--sets", default=None)
    a = ap.parse_args()
    n_drops = 32 if a.quick else 192
    sets = a.sets.split(",") if a.sets else (["umi", "ericsson"] if a.quick else SETS)
    path = OUT.replace(".json", "_quick.json") if a.quick else OUT

    net = load_umi_only()
    prec = net.precoder
    cov = cov_mixture()
    ref = mixture_ref()

    out = {"meta": {"git_commit": git_commit(), "created": time.strftime("%Y-%m-%d %H:%M"),
                    "snrs_db": SNRS, "pilots_db": PILOTS, "drops": n_drops,
                    "model": "phase19/v2_umi_only (entraine UMi seul, meme nb total de tirages)",
                    "reference_v2_melange": V2_MIXTURE_OUT},
           "sets": {}}
    for name in sets:
        t0 = time.time()
        h, cfg = channels(name, n_drops)
        so = {}
        for p in PILOTS:
            ls, lm, ev = sound(name, p, h, cfg, cov)
            hh = encode(net, ls)
            v2u = rates(lambda x, nv, s, e: prec(x, fill(x, s)), hh, h)
            so[f"pilote{p}"] = {"v2_umi_only": v2u, "v2_melange": ref.get(name, {}).get(f"pilote{p}")}
            print(f"{name} pilote {p} dB : umi_only {['%.2f' % x for x in v2u]} "
                  f"vs melange {so[f'pilote{p}']['v2_melange']}", flush=True)
        out["sets"][name] = so
        json.dump(out, open(path, "w"), indent=1)
        print(f"{name} termine ({time.time() - t0:.0f} s)", flush=True)
    print("->", path, flush=True)


if __name__ == "__main__":
    main()
