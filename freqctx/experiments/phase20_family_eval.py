"""Phase 20 -- evaluation des familles de precodeur (phase20_family_train, M8K4) sur le protocole de la phase 19 :
memes canaux (UMi / UMa / RMa a puissances reelles, graines de phase11_power ; 3 sites du labo, chaine phase13_lab,
psi2az, graine 13), meme bruit de sondage (graine 7000 + 100 * jeu + pilote), pilotes 0 / 10 / 20 dB, SNR de
donnees 10 / 20 / 25 / 30 dB, debit sur le VRAI canal. Les lignes de reference (v2, v2 + passe, LMMSE + WMMSE
robuste, Wiener + WMMSE, WMMSE 300 en CSI parfait) sont reprises de results/phase19/pilot_refine.json (memes
tirages) ; la ligne v2 est recalculee ici comme controle.

    python -u -m experiments.phase20_family_eval m8k4_pair_L2 m8k4_structured_ns20 ... [--quick]
"""
import argparse
import json
import os
import time

import tensorflow as tf
from sionna.phy.config import config as sionna_config

from csi import UplinkSounder
from experiments.phase7_context import sound_power_controlled
from experiments.phase19_pilot_refine import B, SETS, PILOTS, SNRS, channels, encode, fill, load_v2, rates
from experiments.phase20_family_train import OUT, W20
from config import SystemConfig
from models.delay_domain import DelayDomainPrecoder
from utils import RESULTS, git_commit

REF = os.path.join(RESULTS, "phase19", "pilot_refine.json")


def load_model(name):
    meta = json.load(open(os.path.join(OUT, f"{name}_train.json")))
    cfg = SystemConfig()
    net = DelayDomainPrecoder(cfg.num_sc, cfg.num_users, cfg.num_bs_ant, banded=True, oversample=2, est_layers=2,
                              est_d=32, est_mix="softmax", precoder_arch=meta["arch"], **meta["precoder"])
    net(tf.zeros([1, cfg.num_sc, cfg.num_users, cfg.num_bs_ant], tf.complex64), tf.zeros([1]))
    net.load_weights(os.path.join(W20, f"{name}.weights.h5"))
    return net, meta


def sound_ls(name, p, h, cfg):
    """LS du sondage avec la graine de bruit de phase19_pilot_refine.sound (memes estimations)."""
    lin = UplinkSounder(cfg, "lin")
    sionna_config.seed = 7000 + 100 * SETS.index(name) + p
    return tf.concat([sound_power_controlled(lin, h[j:j + B], float(p)) for j in range(0, h.shape[0], B)], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--quick", action="store_true", help="32 tirages, UMi et Ericsson")
    ap.add_argument("--sets", default=None)
    a = ap.parse_args()
    n_drops = 32 if a.quick else 192
    sets = a.sets.split(",") if a.sets else (["umi", "ericsson"] if a.quick else SETS)
    path = os.path.join(OUT, "eval_quick.json" if a.quick else "eval.json")
    out = json.load(open(path)) if os.path.exists(path) else {"sets": {}, "models": {}}
    ref = json.load(open(REF))["sets"]
    nets = {"v2 (controle)": load_v2()}
    for m in a.models:
        nets[m], meta = load_model(m)
        out["models"][m] = {k: meta[k] for k in ("arch", "precoder", "params", "macs_per_sc", "precoder_macs_per_sc")}
    out["meta"] = {"git_commit": git_commit(), "created": time.strftime("%Y-%m-%d %H:%M"), "snrs_db": SNRS,
                   "pilots_db": PILOTS, "drops": n_drops, "reference": REF}
    for name in sets:
        t0 = time.time()
        h, cfg = channels(name, n_drops)
        so = out["sets"].setdefault(name, {})
        cp = so.setdefault("csi_parfait", {})
        if not a.quick:
            cp["WMMSE 300 it. (phase 19)"] = ref[name]["csi_parfait"]["WMMSE 300 it."]
            cp["precodeur v2 + passe (phase 19)"] = ref[name]["csi_parfait"]["precodeur v2 + passe (transfert)"]
        for m, net in nets.items():
            cp[m] = rates(lambda x, nv, s, e: net.precoder(x, fill(x, s)), h, h)
        for p in PILOTS:
            ls = sound_ls(name, p, h, cfg)
            r = so.setdefault(f"pilote{p}", {})
            if not a.quick:
                for k in ("v2", "v2 + passe (transfert)", "LMMSE + WMMSE robuste 100 it.",
                          "Wiener formule fermee + WMMSE 100 it."):
                    r[k + " (phase 19)"] = ref[name][f"pilote{p}"][k]
            for m, net in nets.items():
                hh = encode(net, ls)
                r[m] = rates(lambda x, nv, s, e: net.precoder(x, fill(x, s)), hh, h)
            print(f"{name} pilote {p} dB : " + " | ".join(f"{k} {v[1]:.2f}@20 {v[3]:.2f}@30" for k, v in r.items()),
                  flush=True)
        json.dump(out, open(path, "w"), indent=1)
        print(f"{name} termine ({time.time() - t0:.0f} s)", flush=True)
    print("->", path, flush=True)


if __name__ == "__main__":
    main()
