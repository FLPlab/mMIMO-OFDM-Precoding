"""Phase 20, tache P5 -- evaluation du massif 64T64R (panneau 4 x 8 x 2), K = 8, 600 SC, depuis les pilotes.

Modeles : sorties de phase20_family_train --cfg m64k8 (forme libre 8 couches, RZF deplie NS 20).
Canaux : UMi / UMa / RMa a puissances reelles (SystemConfig(bs_rows=4)), 64 tirages par scenario (graine
4026 + 10 i), sondage avec controle de puissance montant, pilotes 0 / 10 / 20 dB (graine de bruit fixe par jeu et
pilote), SNR de donnees 10 / 20 / 25 / 30 dB, debit sur le VRAI canal.
References : Wiener formule fermee (domaine des retards) + WMMSE 100 it. ; LMMSE (covariance moyenne des 3 scenarios,
massif) + WMMSE robuste 100 it. ; LMMSE + RZF ; LMMSE + RZF + water-filling ; CSI parfait : WMMSE 100 it.,
RZF + water-filling, nos precodeurs seuls.

    python -u -m experiments.phase20_massive_eval m64k8_pair_L8 m64k8_structured_ns20 [--quick]
"""
import argparse
import json
import os
import time

import tensorflow as tf
from sionna.phy.config import config as sionna_config

from channel import ChannelGenerator
from config import SystemConfig
from csi import UplinkSounder, estimate_freq_cov
from experiments.phase7_context import sound_power_controlled
from experiments.phase20_family_train import MASSIVE, OUT, W20
from models.delay_domain import DelayDomainPrecoder, WienerDelayEstimator
from precoders.classical import rzf, rzf_wf, wmmse
from train import rate_per_sample
from utils import git_commit

SCEN, PILOTS, SNRS = ["umi", "uma", "rma"], [0, 10, 20], [10, 20, 25, 30]
B, CHUNK, K, M = 8, 2048, 8, 64


def load_model(name):
    meta = json.load(open(os.path.join(OUT, f"{name}_train.json")))
    cfg = SystemConfig(**MASSIVE)
    net = DelayDomainPrecoder(cfg.num_sc, K, M, banded=True, oversample=2, est_layers=2, est_d=32,
                              est_mix="softmax", precoder_arch=meta["arch"], **meta["precoder"])
    net(tf.zeros([1, cfg.num_sc, K, M], tf.complex64), tf.zeros([1]))
    net.load_weights(os.path.join(W20, f"{name}.weights.h5"))
    return net, meta


def rates(fn, x, h, err=None):
    """fn(x [n,K,M], nv, snr, err) -> W ; x, h [D,F,K,M] ; debit moyen par SNR."""
    xf, hf = tf.reshape(x, [-1, K, M]), tf.reshape(h, [-1, K, M])
    ef = None if err is None else tf.reshape(err, [-1, K, M])
    out = []
    for snr in SNRS:
        nv = 10.0 ** (-snr / 10.0)
        r = [rate_per_sample(hf[i:i + CHUNK], fn(xf[i:i + CHUNK], nv, snr, None if ef is None else ef[i:i + CHUNK]), nv)
             for i in range(0, xf.shape[0], CHUNK)]
        out.append(float(tf.reduce_mean(tf.concat(r, 0))))
    return out


def net_rates(net, ls, h, encoded=True):
    out = []
    for snr in SNRS:
        nv = 10.0 ** (-snr / 10.0)
        r = []
        for j in range(0, ls.shape[0], B):
            x = ls[j:j + B]
            s = tf.fill([x.shape[0]], float(snr))
            w = net(x, s) if encoded else tf.reshape(
                net.precoder(tf.reshape(x, [-1, K, M]), tf.fill([x.shape[0] * x.shape[1]], float(snr))),
                [x.shape[0], x.shape[1], M, K])
            r.append(rate_per_sample(tf.reshape(h[j:j + B], [-1, K, M]), tf.reshape(w, [-1, M, K]), nv))
        out.append(float(tf.reduce_mean(tf.concat(r, 0))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--quick", action="store_true", help="8 tirages, UMi seul")
    a = ap.parse_args()
    n_drops = 8 if a.quick else 64
    scen = ["umi"] if a.quick else SCEN
    nets = {m: load_model(m)[0] for m in a.models}
    covs = []
    for i, s in enumerate(SCEN):
        sionna_config.seed = 2027 + 10 * i
        covs.append(estimate_freq_cov(ChannelGenerator(SystemConfig(scenario=s, **MASSIVE)), num_batches=8, batch_size=8))
    cov = tf.add_n(covs) / len(covs)
    path = os.path.join(OUT, "massive_eval_quick.json" if a.quick else "massive_eval.json")
    out = {"meta": {"git_commit": git_commit(), "created": time.strftime("%Y-%m-%d %H:%M"), "snrs_db": SNRS,
                    "pilots_db": PILOTS, "drops": n_drops, "panel": "4 x 8 x 2", "models": a.models}, "sets": {}}
    for i, s in enumerate(scen):
        t0 = time.time()
        cfg = SystemConfig(scenario=s, num_slots=1, relative_power=True, **MASSIVE)
        sionna_config.seed = 4026 + 10 * i
        gen = ChannelGenerator(cfg)
        h = tf.concat([gen(B)[:, 0] for _ in range(n_drops // B)], 0)
        so = {"csi_parfait": {
            "WMMSE 100 it.": rates(lambda x, nv, sn, e: wmmse(x, nv, num_iter=100), h, h),
            "RZF + water-filling": rates(lambda x, nv, sn, e: rzf_wf(x, nv), h, h),
            "RZF": rates(lambda x, nv, sn, e: rzf(x, nv), h, h)}}
        for m, net in nets.items():
            so["csi_parfait"][m] = net_rates(net, h, h, encoded=False)
        lin, lmm = UplinkSounder(cfg, "lin"), UplinkSounder(cfg, "lmmse", cov)
        west = WienerDelayEstimator(cfg.num_sc, K, M, kappa=4.0)
        for p in PILOTS:
            sionna_config.seed = 9000 + 100 * i + p
            ls = tf.concat([sound_power_controlled(lin, h[j:j + B], float(p)) for j in range(0, n_drops, B)], 0)
            sionna_config.seed = 9500 + 100 * i + p
            pr = [sound_power_controlled(lmm, h[j:j + B], float(p), return_err_var=True) for j in range(0, n_drops, B)]
            lm, ev = tf.concat([x for x, _ in pr], 0), tf.concat([y for _, y in pr], 0)
            wn = tf.concat([west(ls[j:j + B]) for j in range(0, n_drops, B)], 0)
            r = {"Wiener + WMMSE 100 it.": rates(lambda x, nv, sn, e: wmmse(x, nv, num_iter=100), wn, h),
                 "LMMSE + WMMSE robuste 100 it.": rates(lambda x, nv, sn, e: wmmse(x, nv, num_iter=100, err_var=e), lm, h, ev),
                 "LMMSE + RZF": rates(lambda x, nv, sn, e: rzf(x, nv), lm, h),
                 "LMMSE + RZF + water-filling": rates(lambda x, nv, sn, e: rzf_wf(x, nv), lm, h)}
            for m, net in nets.items():
                r[m] = net_rates(net, ls, h)
            so[f"pilote{p}"] = r
            print(f"{s} pilote {p} dB : " + " | ".join(f"{k} {v[1]:.2f}@20 {v[3]:.2f}@30" for k, v in r.items()),
                  flush=True)
        out["sets"][s] = so
        json.dump(out, open(path, "w"), indent=1)
        print(f"{s} termine ({time.time() - t0:.0f} s)", flush=True)
    print("->", path, flush=True)


if __name__ == "__main__":
    main()
