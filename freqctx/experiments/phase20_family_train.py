"""Phase 20 (plan du 7 dec., taches P2, P3, P5) -- familles de precodeur DANS LA CHAINE depuis les pilotes.

Meme recette que la base v2 (experiments/phase7_context.py --variant pilot_rand --p_hidden 32 --inp norm
--relpow) : encodeur frequentiel (domaine des retards, grille 2x, filtre a bande, 2 couches d'attention
softmax, largeur 32) + precodeur, appris de bout en bout sur le debit (perte relative a RZF), SNR pilote
U(0, 20) dB, puissances reelles, controle de puissance montant, melange UMi + UMa + RMa. Seul le precodeur
change (une modification a la fois) :

  --arch pair --layers L          forme libre (transformer par paires, d 16, FFN 32) a L couches (P3)
  --arch structured --inv ns -T   RZF deplie : petit transformer (2 couches) -> (lambda, p), Newton-Schulz a T pas (P2)
  --arch structured --inv tpe -D  RZF deplie, inversion par expansion polynomiale tronquee apprise de degre D (P2)

--cfg m64k8 (P5) : massif 64T64R, panneau 4 x 8 x 2 (SystemConfig.bs_rows = 4), K = 8, 600 SC ; la forme libre part du precodeur CSI parfait a puissances reelles (phase 13, independant du
panneau : il ne voit que G), la forme structuree part de zero ; 256 tirages par scenario, 30 000 pas (comme phase13).

Poids : freqctx_weights_backup/phase20/<nom>.weights.h5 (disque partage) ; resume : results/phase20_family/<nom>_train.json.
L'evaluation officielle (puissances reelles, 3GPP + sites, pilotes 0 / 10 / 20) : experiments.phase20_family_eval.

    python -u -m experiments.phase20_family_train --arch pair --layers 4 [--cfg m64k8] [--quick]
"""
import argparse
import json
import os
import time

import numpy as np
import tensorflow as tf
from sionna.phy.config import config as sionna_config

from channel import ChannelGenerator
from config import SystemConfig
from csi import UplinkSounder
from experiments.phase7_context import data, data_random_pilot, sound_power_controlled
from models.delay_domain import DelayDomainPrecoder
from train import DropPool, evaluate, run_variant
from utils import RESULTS, git_commit

# poids sur le disque PARTAGE (/users) : entrainement sur srvgrm08 ou srvgrm12, evaluation sur l'un ou l'autre
W20 = os.environ.get("FREQCTX_W20", "/users/sala/Documents/test_projet/freqctx_weights_backup/phase20")
W13 = "/export/tmp/sala/freqctx/weights/phase13"
OUT = os.path.join(RESULTS, "phase20_family")
SNRS_DB = [0, 5, 10, 15, 20, 25]
MASSIVE = dict(num_bs_ant=64, num_users=8, num_rb=50, bs_rows=4)


def name_of(a):
    n = f"{a.cfg}_{a.arch}"
    n += f"_L{a.layers}" if a.arch == "pair" else (f"_ns{a.ns}" if a.inv == "ns" else f"_tpe{a.deg}")
    return n + (f"_s{a.seed}" if a.seed else "") + ("_quick" if a.quick else "")


def precoder_kw(a):
    if a.arch == "pair":
        return dict(d=16, hidden=32, layers=a.layers, mix="triangular_g", tied=False, inp="norm")
    return dict(d=16, hidden=32, layers=2, inv=a.inv, ns_steps=a.ns, tpe_deg=a.deg)


def massive_data(drops_per_scen, batch=8, seed=11):
    """Comme phase13_massive_pilots, panneau 4 x 8 x 2 : (train_in, train_true) [D, 600, 8, 64]."""
    rng = np.random.default_rng(seed)
    tr_in, tr_true = [], []
    for i, scen in enumerate(["umi", "uma", "rma"]):
        cfg = SystemConfig(scenario=scen, num_slots=1, relative_power=True, **MASSIVE)
        sionna_config.seed = 1 + i
        gen, lin = ChannelGenerator(cfg), UplinkSounder(cfg, "lin")
        for _ in range(drops_per_scen // batch):
            h = gen(batch)[:, 0]
            tr_in.append(sound_power_controlled(lin, h, float(rng.uniform(0, 20))))
            tr_true.append(h)
    return tf.concat(tr_in, 0), tf.concat(tr_true, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["pair", "structured"])
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--inv", default="ns", choices=["ns", "tpe"])
    ap.add_argument("--ns", type=int, default=20, help="pas de Newton-Schulz")
    ap.add_argument("--deg", type=int, default=4, help="degre du polynome (tpe)")
    ap.add_argument("--cfg", default="m8k4", choices=["m8k4", "m64k8"])
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="test de la chaine (petites donnees, 200 pas)")
    a = ap.parse_args()
    name = name_of(a)
    steps = 200 if a.quick else (a.steps or (80000 if a.cfg == "m8k4" else 30000))
    print("==", name, flush=True)
    t0 = time.time()
    os.makedirs(W20, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    pkw = precoder_kw(a)

    if a.cfg == "m8k4":
        import experiments.phase7_context as p7
        if a.quick:
            p7.TRAIN_DROPS, p7.EVAL_DROPS = 32, 32
        ti, tt = data_random_pilot(relative_power=True)
        cfg = SystemConfig()
        _, ev = data("ls_lin")                                   # diagnostic (puissances egales, pilote 10 dB)
        ev_pool = DropPool(ev["umi"][0][:16], ev["umi"][1][:16])
    else:
        ti, tt = massive_data(16 if a.quick else 256)
        cfg = SystemConfig(**MASSIVE)
        ev_pool = DropPool(ti[:4], tt[:4])
    print(f"donnees : {ti.shape[0]} tirages ({time.time() - t0:.0f} s)", flush=True)
    pool = DropPool(ti, tt)
    net = DelayDomainPrecoder(cfg.num_sc, cfg.num_users, cfg.num_bs_ant, banded=True, oversample=2,
                              est_layers=2, est_d=32, est_mix="softmax", precoder_arch=a.arch, **pkw)
    init = None
    if a.cfg == "m64k8" and a.arch == "pair" and a.layers == 8:
        net(ti[:1], tf.zeros([1]))
        init = os.path.join(W13, "precoder_relpow_mix.weights.h5")
        net.precoder.load_weights(init)
    run = run_variant(name, net, pool, ev_pool, SNRS_DB, {"RZF": [1.0] * len(SNRS_DB)}, steps, seed=a.seed,
                      loss="rel_rzf", weights_dir=W20)
    out = {"meta": {"git_commit": git_commit(), "created": time.strftime("%Y-%m-%d %H:%M")},
           "name": name, "cfg": a.cfg, "arch": a.arch, "precoder": pkw, "precoder_init": init,
           "pilot_snr_db": "U(0,20)", "relative_power": True, "train_drops": int(ti.shape[0]), "steps": steps,
           "seed": a.seed, "params": run["params"], "macs_per_sc": run["macs_per_sc"],
           "precoder_macs_per_sc": int(net.precoder.macs_per_sc(cfg.num_users)),
           "rate_diag": run["rate_bps_hz"], "history": run["history"], "time_s": round(time.time() - t0)}
    if a.cfg == "m8k4":
        out["rates_diag_equal_power_p10"] = {s: evaluate(net, DropPool(*ev[s]), SNRS_DB) for s in ev}
    path = os.path.join(OUT, f"{name}_train.json")
    json.dump(out, open(path, "w"), indent=1)
    print("->", path, flush=True)


if __name__ == "__main__":
    main()
