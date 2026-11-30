"""Phase 19 -- re-entrainement de la base v2 (phase7/pilot_rand_ph32_norm_relpow) a l'IDENTIQUE
(meme precodeur, memes hyperparametres, meme budget, pilote aleatoire U(0,20), puissances reelles)
mais sur UMi SEUL, avec le MEME nombre total de tirages d'entrainement (1056*3 = 3168, tous UMi au
lieu de 1056 par scenario x 3 scenarios). Objectif : voir si l'entrainement sur le melange UMi+UMa+RMa
compte pour le zero-shot depuis les pilotes sur les sites du labo (jamais vus), question ouverte pour
l'encodeur frequentiel (le precodeur seul en CSI parfait, on sait deja que UMa seul ~= melange, +-0,1).

Copie minimale de experiments/phase7_context.py --variant pilot_rand --p_hidden 32 --inp norm --relpow
(fichier non modifie) : seule la fonction de donnees change (un seul scenario, meme total de tirages).
Poids : /export/tmp/sala/freqctx/weights/phase19/v2_umi_only.weights.h5

    python -u -m experiments.phase19_v2_umi_only_train [--quick]
"""
import argparse
import json
import os
import time

import keras
import numpy as np
import tensorflow as tf
from sionna.phy.config import config as sionna_config

from channel import ChannelGenerator
from config import SystemConfig
from csi import UplinkSounder
from experiments.phase7_context import PRECODER, SCENARIOS, TRAIN_DROPS as TRAIN_DROPS_MIX, data, \
    sound_power_controlled
from models.delay_domain import DelayDomainPrecoder
from train import DropPool, evaluate, run_variant
from utils import RESULTS, git_commit

STEPS = 80000
TRAIN_DROPS_UMI = TRAIN_DROPS_MIX * len(SCENARIOS)          # 3168 : meme total que le melange
W19 = "/export/tmp/sala/freqctx/weights/phase19"
NAME = "v2_umi_only"


def data_random_pilot_umi(total_drops, lo=0.0, hi=20.0, batch=8, seed=11):
    """Comme experiments.phase7_context.data_random_pilot, mais UMi seul (SNR pilote aleatoire par
    lot de `batch`, puissances reelles, sondage avec controle de puissance montant)."""
    rng = np.random.default_rng(seed)
    cfg = SystemConfig(scenario="umi", num_slots=1, relative_power=True)
    sionna_config.seed = 1
    gen, lin = ChannelGenerator(cfg), UplinkSounder(cfg, "lin")
    tr_in, tr_true = [], []
    for _ in range(total_drops // batch):
        h = gen(batch)[:, 0]
        tr_in.append(sound_power_controlled(lin, h, float(rng.uniform(lo, hi))))
        tr_true.append(h)
    return tf.concat(tr_in, 0), tf.concat(tr_true, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="test de la chaine (96 tirages, 200 pas)")
    a = ap.parse_args()
    steps = 200 if a.quick else STEPS
    total_drops = 96 if a.quick else TRAIN_DROPS_UMI
    name = NAME + ("_quick" if a.quick else "")

    print("==", name, "total tirages UMi =", total_drops, flush=True)
    t0 = time.time()
    os.makedirs(W19, exist_ok=True)

    ti, tt = data_random_pilot_umi(total_drops)
    pool = DropPool(ti, tt)

    # Eval (memes tirages/graines que phase7_context.data, sur les 3 scenarios, pour verification
    # directe en continuite avec la base v2 ; l'evaluation officielle se fait avec phase19_pilot_refine).
    _, ev = data("ls_lin")

    cfg = SystemConfig()
    precoder_kw = dict(PRECODER, hidden=32, inp="norm")       # PRECODER importe a hidden=64 (defaut
                                                                # du module) ; v2 utilise --p_hidden 32
    net = DelayDomainPrecoder(cfg.num_sc, cfg.num_users, cfg.num_bs_ant, banded=True, oversample=2,
                              est_layers=2, est_d=32, est_mix="softmax",
                              precoder_arch="pair", **precoder_kw)

    out = {"meta": {"git_commit": git_commit(), "created": time.strftime("%Y-%m-%d %H:%M")},
           "variant": name, "scenario": "umi_only", "pilot_snr_db": "U(0,20)",
           "relative_power": True, "train_drops_total": total_drops, "steps": steps,
           "precoder": precoder_kw}

    run = run_variant(name, net, pool, DropPool(ev["umi"][0][:16], ev["umi"][1][:16]),
                      [0, 5, 10, 15, 20, 25], {"RZF": [1.0] * 6}, steps, seed=0, loss="rel_rzf",
                      weights_dir=W19)
    rates = {s: evaluate(net, DropPool(*ev[s]), [0, 5, 10, 15, 20, 25]) for s in SCENARIOS}
    for s in SCENARIOS:
        print(f"{s} : " + " ".join(f"{x:.2f}" for x in rates[s]), flush=True)

    out.update({"params": run["params"], "macs_per_sc": run["macs_per_sc"], "rates_diag": rates,
               "training_history": run["history"], "time_s": round(time.time() - t0)})
    os.makedirs(os.path.join(RESULTS, "phase19"), exist_ok=True)
    path = os.path.join(RESULTS, "phase19", f"{name}_train.json")
    json.dump(out, open(path, "w"), indent=1)
    print("->", path, flush=True)
    print("-> weights", os.path.join(W19, f"{name}.weights.h5"), flush=True)


if __name__ == "__main__":
    main()
