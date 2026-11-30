"""Export Sionna -> PyTorch pour la quantification de la v0 (encodeur frequentiel + precodeur v2 + 2e passe
phase 15 transferee). A lancer dans l'environnement TensorFlow (tf-gpu) :

    python -u -m torch_port.export_v0 [--quick]

Ecrit dans /export/tmp/sala/freqctx/data/v0quant/ :
  v0_weights.npz      poids v2 (encodeur + precodeur inp="norm", noms de torch_port/models.py) et de la passe
                      (prefixe "refine.", couches propres seulement : init, blocks, read)
  ref.npz             controle d'equivalence : LS (UMi pilote 10 dB, 2 tirages), h^ Keras, W v2 et W v0 a 20/30 dB
  eval_<jeu>.npz      MEMES tirages et MEME bruit de sondage que experiments/phase19_pilot_refine.py
                      (channels(), sound()) : h vrai, LS pilote 0/10/20 dB ; jeux umi + 3 sites
  train_ls.npy, train_h.npy  donnees d'entrainement de v2 (phase7_context.data_random_pilot(relative_power=True) :
                      UMi+UMa+RMa, 1 056 tirages chacun, pilote U(0,20) par lot de 8, puissances reelles)
  val_umi.npz         validation pour le choix de lambda : UMi, 64 tirages NEUFS (graine 555), pilote 10 dB
Ecrit dans results/phase19/v0_quant_tf_ref.json : debits Keras (v2, v0) et references classiques
LMMSE + WMMSE robuste a I = 0 (RZF), 1, 2, 3, 5, 10, 20, 30, 50, 100 iterations, a 20 et 30 dB.
"""
import argparse
import json
import os
import time

import numpy as np
import tensorflow as tf
from sionna.phy.config import config as sionna_config

import experiments.phase19_pilot_refine as p19
from channel import ChannelGenerator
from config import SystemConfig
from csi import UplinkSounder
from experiments.phase7_context import data_random_pilot, sound_power_controlled
from precoders.classical import wmmse
from torch_port.export_keras import dense, ln
from train import rate_per_sample
from utils import RESULTS, git_commit

OUT = "/export/tmp/sala/freqctx/data/v0quant"
SETS = ["umi", "stecath", "decarie", "ericsson"]
SNRS = [20, 30]
ITERS = [0, 1, 2, 3, 5, 10, 20, 30, 50, 100]
CHUNK = 8192


def export_weights(net, rt):
    sd, est, pre = {}, net.estimator, net.precoder
    dense(sd, "estimator.embed", est.embed)
    sd["estimator.pos.weight"] = est.pos.embeddings.numpy()
    for i, b in enumerate(est.blocks):
        p = f"estimator.blocks.{i}"
        ln(sd, f"{p}.ln1", b.ln1), ln(sd, f"{p}.ln2", b.ln2)
        dense(sd, f"{p}.qkv", b.qkv), dense(sd, f"{p}.out", b.out)
        dense(sd, f"{p}.ffn1", b.ffn1), dense(sd, f"{p}.ffn2", b.ffn2)
    dense(sd, "estimator.gain", est.gain)
    for tag, m in (("precoder", pre), ("refine", rt)):
        dense(sd, f"{tag}.init", m.init)
        for i, b in enumerate(m.blocks):
            p = f"{tag}.blocks.{i}"
            ln(sd, f"{p}.norm", b.norm)
            dense(sd, f"{p}.a", b.a, bias=False), dense(sd, f"{p}.b", b.b, bias=False)
            dense(sd, f"{p}.f1", b.f1), dense(sd, f"{p}.f2", b.f2)
        dense(sd, f"{tag}.read", m.read)
    n_keras = sum(int(np.prod(v.shape)) for v in net.trainable_weights)
    n_ref = sum(int(np.prod(v.shape)) for layer in p19.own_layers(rt) for v in layer.trainable_weights)
    n_export = sum(int(np.prod(v.shape)) for v in sd.values())
    assert n_keras + n_ref == n_export, (n_keras, n_ref, n_export)
    np.savez(os.path.join(OUT, "v0_weights.npz"), **sd)
    print(f"poids : {n_keras} (v2) + {n_ref} (passe) = {n_export}", flush=True)
    return n_keras, n_ref


def rate_list(fn, x, h, err=None):
    """Debit moyen par SNR (SNRS) ; fn(x, nv, snr, e) -> W."""
    x, h = p19.flat(x), p19.flat(h)
    err = None if err is None else p19.flat(err)
    out = []
    for snr in SNRS:
        nv = 10.0 ** (-snr / 10.0)
        r = [rate_per_sample(h[i:i + CHUNK], fn(x[i:i + CHUNK], nv, snr, None if err is None else err[i:i + CHUNK]),
                             nv) for i in range(0, x.shape[0], CHUNK)]
        out.append(float(tf.reduce_mean(tf.concat(r, 0))))
    return out


def wmmse_sweep(lm, h, ev):
    """LMMSE + WMMSE robuste : debit apres I iterations (I in ITERS, 0 = RZF sur LMMSE), par SNR.
    Iterations enchainees (init = W precedent : wmmse renormalise, identique a continuer la boucle)."""
    lm, h, ev = p19.flat(lm), p19.flat(h), p19.flat(ev)
    res = {}
    for snr in SNRS:
        nv = 10.0 ** (-snr / 10.0)
        acc = {I: [] for I in ITERS}
        for i in range(0, lm.shape[0], CHUNK):
            x, hc, e = lm[i:i + CHUNK], h[i:i + CHUNK], ev[i:i + CHUNK]
            w, done = wmmse(x, nv, num_iter=0, err_var=e), 0
            for I in ITERS:
                if I > done:
                    w, done = wmmse(x, nv, num_iter=I - done, err_var=e, init=w), I
                acc[I].append(rate_per_sample(hc, w, nv))
        res[snr] = {I: float(tf.reduce_mean(tf.concat(v, 0))) for I, v in acc.items()}
    return {f"I={I}": [res[s][I] for s in SNRS] for I in ITERS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip_train", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    n_drops = 32 if a.quick else p19.DROPS
    net = p19.load_v2()
    prec = net.precoder
    rt = p19.refine_on(prec, p19.load_refine15())
    n_v2, n_ref = export_weights(net, rt)
    cov = p19.cov_mixture()
    fill = p19.fill
    tfref = {"meta": {"git_commit": git_commit(), "created": time.strftime("%Y-%m-%d %H:%M"), "snrs_db": SNRS,
                      "drops": n_drops, "params_v2": n_v2, "params_passe": n_ref,
                      "note": "debits Keras sur les donnees exportees (controle du portage) ; v0 = passe si snr>20"},
             "sets": {}}
    for name in SETS:
        t0 = time.time()
        h, cfg = p19.channels(name, n_drops)
        arrs, so = {"h": h.numpy()}, {}
        for p in p19.PILOTS:
            ls, lm, ev = p19.sound(name, p, h, cfg, cov)
            arrs[f"ls{p}"] = ls.numpy()
            hh = p19.encode(net, ls)
            if name == "umi" and p == 10:
                ref = {"ls": ls[:2].numpy(), "h_hat": hh[:2].numpy()}
                x = tf.reshape(hh[:2], [-1, 4, 8])
                for s in SNRS:
                    ref[f"w_v2_{s}"] = prec(x, fill(x, s)).numpy()
                    ref[f"w_v0p_{s}"] = rt(x, fill(x, s)).numpy()
                np.savez(os.path.join(OUT, "ref.npz"), **ref)
            so[f"pilote{p}"] = {
                "v2": rate_list(lambda x, nv, s, e: prec(x, fill(x, s)), hh, h),
                "v2 + passe": rate_list(lambda x, nv, s, e: rt(x, fill(x, s)), hh, h),
                "LMMSE + WMMSE robuste": wmmse_sweep(lm, h, ev)}
            r = so[f"pilote{p}"]
            print(f"{name} pilote {p} : v2 {r['v2']} | +passe {r['v2 + passe']} | LMMSE+RWMMSE 100 "
                  f"{r['LMMSE + WMMSE robuste']['I=100']} ({time.time() - t0:.0f} s)", flush=True)
        np.savez(os.path.join(OUT, f"eval_{name}{'_quick' if a.quick else ''}.npz"), **arrs)
        tfref["sets"][name] = so
        path = os.path.join(RESULTS, "phase19", f"v0_quant_tf_ref{'_quick' if a.quick else ''}.json")
        json.dump(tfref, open(path, "w"), indent=1)
    # validation (choix de lambda) : UMi, tirages neufs, pilote 10 dB
    cfg = SystemConfig(scenario="umi", num_slots=1, relative_power=True)
    sionna_config.seed = 555
    gen = ChannelGenerator(cfg)
    hv = tf.concat([gen(16)[:, 0] for _ in range(4)], 0)
    sionna_config.seed = 556
    lin = UplinkSounder(cfg, "lin")
    lsv = tf.concat([sound_power_controlled(lin, hv[j:j + 16], 10.0) for j in range(0, 64, 16)], 0)
    np.savez(os.path.join(OUT, "val_umi.npz"), h=hv.numpy(), ls10=lsv.numpy())
    print("validation exportee", flush=True)
    if not a.skip_train and not a.quick:
        t0 = time.time()
        ti, tt = data_random_pilot(relative_power=True)
        np.save(os.path.join(OUT, "train_ls.npy"), ti.numpy())
        np.save(os.path.join(OUT, "train_h.npy"), tt.numpy())
        print(f"entrainement exporte {ti.shape} ({time.time() - t0:.0f} s)", flush=True)
    print("->", OUT, flush=True)


if __name__ == "__main__":
    main()
