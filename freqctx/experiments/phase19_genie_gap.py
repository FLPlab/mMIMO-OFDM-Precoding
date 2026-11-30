"""Phase 19 -- reste-t-il de la marge dans l'estimation (l'encodeur frequentiel) a pilote faible
et fort SNR de donnees ? EVALUATION SEULE, aucun entrainement.

Reprend la question de la phase 4 ("Borne genie" / "Attribution", FINDINGS.md) avec la v0 actuelle
(encodeur phase7 pilot_rand_ph32_norm_relpow + precodeur v2 + 2e passe phase15 transferee AU-DELA
DE 20 dB -- decision de phase 19, cf. FINDINGS.md section Phase 19), aux regimes extremes :
pilote 0/10/20 dB, SNR de donnees 0 a 30 dB par pas de 5.

Genie : LMMSE par lien avec la covariance frequentielle EXACTE du lien (meme fonction que
csi.genie_lmmse, dupliquee ici pour calculer AUSSI la variance d'erreur residuelle -- utile a la
reference "WMMSE robuste" -- et pour corriger le niveau de bruit au controle de puissance montant,
absent de csi.genie_lmmse). Pour UMi/UMa/RMa, les trajets viennent du CIR Sionna
(ChannelGenerator.last_cir) ; pour les 3 sites du labo, des trajets lus par phase13_lab.read_cells
(retards + puissances mesures), convertis au meme format (a, tau) que Sionna.

Reutilise experiments.phase19_pilot_refine : chargement de la base v2 et de la passe (memes
poids), sondage (sound, meme bruit pilote), encodage, et experiments.phase7_context /
phase12_wiener / phase12_robust / phase13_lab / phase13_deepmimo pour les references classiques
et les trajets des sites.

    python -u -m experiments.phase19_genie_gap [--quick] [--sets umi,ericsson]
"""
import argparse
import json
import os
import time

import numpy as np
import tensorflow as tf
from sionna.phy.channel import subcarrier_frequencies
from sionna.phy.config import config as sionna_config

from channel import ChannelGenerator
from config import SystemConfig
from experiments.phase7_context import SCENARIOS, cov_mixture
from experiments.phase12_robust import KAPPA
from experiments.phase12_wiener import wiener
from experiments.phase13_deepmimo import channel as lab_channel
from experiments.phase13_lab import read_cells
from experiments.phase19_pilot_refine import (B, CHUNK, DROPS, PILOTS, SETS, SITES, encode, fill,
                                              flat, load_refine15, load_v2, refine_on, sound)
from precoders.classical import wmmse
from train import rate_per_sample
from utils import RESULTS, git_commit

SNRS_DATA = list(range(0, 31, 5))                                  # 0, 5, ..., 30 dB (donnees)
OUT = os.path.join(RESULTS, "phase19", "genie_gap.json")


def rates(fn, x, h, err=None):
    """fn(x_chunk [n,K,M], nv, snr, err_chunk) -> W [n,M,K] ; debit moyen sur le vrai h, par SNR."""
    x, h = flat(x), flat(h)
    err = None if err is None else flat(err)
    out = []
    for snr in SNRS_DATA:
        nv = 10.0 ** (-snr / 10.0)
        r = [rate_per_sample(h[i:i + CHUNK], fn(x[i:i + CHUNK], nv, snr,
                                                None if err is None else err[i:i + CHUNK]), nv)
             for i in range(0, x.shape[0], CHUNK)]
        out.append(float(tf.reduce_mean(tf.concat(r, 0))))
    return out


def v0_fn(prec, rt):
    """v0 (decision de phase 19) : precodeur v2 seul jusqu'a 20 dB, passe transferee AU-DELA."""
    return lambda x, nv, snr, e: (rt if snr > 20 else prec)(x, fill(x, snr))


# --------------------------------------------------------------------- trajets (borne genie)

def lab_cir(users, freqs, seed, n_drops):
    """Reproduit exactement le tirage de experiments.phase13_deepmimo.drops(equal=False, seed=13)
    (meme rng, meme ordre d'appels -> meme h), en recuperant AUSSI les (retard, puissance) des
    trajets du lien tire a chaque (tirage, utilisateur)."""
    K, M = 4, 8
    Lmax = max(len(u[3]) for u in users)
    rng = np.random.default_rng(seed)
    h = np.zeros((n_drops, len(freqs), K, M), np.complex64)
    tau = np.zeros((n_drops, K, Lmax), np.float32)
    pw = np.zeros((n_drops, K, Lmax), np.float32)
    for b in range(n_drops):
        sel = rng.choice(len(users), K, replace=False)
        for k, i in enumerate(sel):
            u = users[i]
            h[b, :, k] = lab_channel(u, freqs, rng)
            L = len(u[3])
            tau[b, k, :L] = u[3] - u[3].min()
            pw[b, k, :L] = u[4]
        h[b] /= np.sqrt(np.mean(np.abs(h[b]) ** 2))
    return tf.constant(h), tf.constant(tau), tf.constant(pw)


def to_cir_format(tau, pw, M):
    """(tau, pw) [B, K, L] (grille site) -> (a, tau) au format Sionna CIR attendu par
    genie_estimate_and_err : a [B, 1, M, K, 1, L, 1], tau [B, 1, K, L]."""
    a = tf.cast(tf.sqrt(tf.maximum(pw, 0.0)), tf.complex64)
    a = tf.tile(a[:, None, None, :, None, :, None], [1, 1, M, 1, 1, 1, 1])
    return a, tau[:, None, :, :]


def channels_cir(name, n_drops):
    """(h [n,F,K,M], cfg, (a,tau) format Sionna, frequencies)."""
    if name in SCENARIOS:
        i = SCENARIOS.index(name)
        cfg = SystemConfig(scenario=name, num_slots=1, relative_power=True)
        sionna_config.seed = 4026 + 10 * i                                  # memes tirages que phase19_pilot_refine
        gen = ChannelGenerator(cfg)
        hs, As, Ts = [], [], []
        for _ in range(n_drops // B):
            hs.append(gen(B)[:, 0])
            a, tau = gen.last_cir
            As.append(a)
            Ts.append(tau)
        return tf.concat(hs, 0), cfg, (tf.concat(As, 0), tf.concat(Ts, 0)), gen.frequencies
    cfg = SystemConfig()
    freqs = subcarrier_frequencies(cfg.num_sc, cfg.subcarrier_spacing).numpy()
    users = read_cells(name, "psi2az")
    h, tau, pw = lab_cir(users, freqs, seed=13, n_drops=n_drops)
    return h, cfg, to_cir_format(tau, pw, cfg.num_bs_ant), freqs


def genie_estimate_and_err(h_ls, h_true, cir, frequencies, pilot_snr_db, chunk=32):
    """Borne genie (meme calcul que csi.genie_lmmse), dupliquee ici pour :
      (1) renvoyer aussi la variance d'erreur residuelle par lien (diag(R - R_hy R_yy^-1 R_yh)),
          pour nourrir le WMMSE ROBUSTE sur l'estimation genie ;
      (2) corriger le niveau de bruit au controle de puissance montant (sound_power_controlled,
          experiments.phase7_context) : le bruit reel sur `h_ls` vaut sigma2_fixe * p_k (p_k =
          puissance reelle moyenne du lien k dans ce tirage), pas sigma2_fixe seul comme le
          suppose csi.genie_lmmse (ecrit pour un sondage NON controle en puissance, phase 4).
    h_ls, h_true : [B, F, K, M] ; cir = (a, tau) format Sionna (t_idx=0 : slot de sondage)."""
    a, tau = cir
    a = a[..., 0:1]
    F, K = h_ls.shape[1], h_ls.shape[2]
    N = F // K
    sigma2_fixed = 10.0 ** (-pilot_snr_db / 10.0) / K
    pw_all = tf.reduce_mean(tf.abs(a[:, 0, :, :, 0, :, 0]) ** 2, axis=1)   # [B, K, L]
    tk_all = tau[:, 0, :, :]                                               # [B, K, L]
    fr = tf.cast(frequencies, tf.float32)
    Bn = h_ls.shape[0]
    ests, errs = [], []
    for s in range(0, Bn, chunk):
        e_ls, e_true = h_ls[s:s + chunk], h_true[s:s + chunk]
        pw, tk = pw_all[s:s + chunk], tk_all[s:s + chunk]
        out_e, out_v = [], []
        for k in range(K):
            e = tf.exp(tf.complex(0.0, -2.0 * np.pi * fr[None, :, None] * tk[:, k, None, :]))
            p_k_true = tf.reduce_mean(tf.abs(e_true[:, :, k, :]) ** 2, axis=[1, 2])        # [b]
            scale = p_k_true / tf.maximum(tf.reduce_sum(pw[:, k], -1), 1e-12)
            p = tf.cast(pw[:, k] * scale[:, None], tf.complex64)
            R = tf.matmul(e * p[:, None, :], e, adjoint_b=True)                             # [b,F,F]
            idx = k + K * np.arange(N)
            R_hy = tf.gather(R, idx, axis=2)                                                # [b,F,N]
            sigma2_eff = tf.cast(sigma2_fixed, tf.float32) * p_k_true                       # [b]
            R_yy = tf.gather(R_hy, idx, axis=1) + \
                tf.cast(sigma2_eff, tf.complex64)[:, None, None] * tf.eye(N, dtype=tf.complex64)
            y = tf.gather(e_ls[:, :, k, :], idx, axis=1)                                    # [b,N,M]
            out_e.append(tf.matmul(R_hy, tf.linalg.solve(R_yy, y)))                         # [b,F,M]
            R_diag = tf.math.real(tf.linalg.diag_part(R))                                   # [b,F]
            U = tf.linalg.solve(R_yy, tf.linalg.adjoint(R_hy))                               # [b,N,F]
            term = tf.math.real(tf.einsum("bfn,bnf->bf", R_hy, U))
            out_v.append(tf.nn.relu(R_diag - term))                                         # [b,F]
        ests.append(tf.stack(out_e, axis=2))
        errs.append(tf.stack(out_v, axis=2))
    est = tf.concat(ests, 0)                                                                # [B,F,K,M]
    err = tf.tile(tf.concat(errs, 0)[..., None], [1, 1, 1, h_ls.shape[-1]])                  # [B,F,K,M]
    return est, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="32 tirages, UMi seul, fichier _quick")
    ap.add_argument("--sets", default=None)
    a = ap.parse_args()
    n_drops = 32 if a.quick else DROPS
    sets = a.sets.split(",") if a.sets else (["umi"] if a.quick else SETS)
    path = OUT.replace(".json", "_quick.json") if a.quick else OUT
    os.makedirs(os.path.dirname(path), exist_ok=True)

    net = load_v2()
    prec = net.precoder
    rt = refine_on(prec, load_refine15())
    v0 = v0_fn(prec, rt)
    cov = cov_mixture()

    out = {"sets": {}}
    out["meta"] = {"git_commit": git_commit(), "created": time.strftime("%Y-%m-%d %H:%M"),
                   "snrs_data_db": SNRS_DATA, "pilots_db": PILOTS, "drops": n_drops,
                   "base_v2": "phase7/pilot_rand_ph32_norm_relpow",
                   "refine_transfer": "phase15/refine_L4", "v0": "precodeur v2 <=20dB, passe >20dB",
                   "genie": "LMMSE par lien, covariance exacte des trajets, WMMSE robuste 300 it.",
                   "conv_sites": "psi2az"}
    for name in sets:
        t0 = time.time()
        h, cfg, cir, freqs = channels_cir(name, n_drops)
        so = {"csi_parfait": {
            "WMMSE 300 it.": rates(lambda x, nv, s, e: wmmse(x, nv, num_iter=300), h, h),
            "precodeur v2": rates(lambda x, nv, s, e: prec(x, fill(x, s)), h, h)}}
        print(f"{name} CSI parfait : " + " | ".join(f"{k} {v[4]:.2f}@20 {v[6]:.2f}@30"
                                                   for k, v in so["csi_parfait"].items()), flush=True)
        for p in PILOTS:
            ls, lm, ev = sound(name, p, h, cfg, cov)
            hh = encode(net, ls)
            gen_est, gen_err = genie_estimate_and_err(ls, h, cir, freqs, float(p))
            r = {
                "v0": rates(v0, hh, h),
                "genie LMMSE + WMMSE robuste 300 it.": rates(
                    lambda x, nv, s, e: wmmse(x, nv, num_iter=300, err_var=e), gen_est, h, gen_err),
                "genie LMMSE + notre precodeur": rates(
                    lambda x, nv, s, e: prec(x, fill(x, s)), gen_est, h),
                "LMMSE + WMMSE robuste 100 it.": rates(
                    lambda x, nv, s, e: wmmse(x, nv, num_iter=100, err_var=e), lm, h, ev),
                "Wiener formule fermee + WMMSE 100 it.": rates(
                    lambda x, nv, s, e: wmmse(x, nv, num_iter=100), wiener(ls, KAPPA), h)}
            so[f"pilote{p}"] = r
            print(f"{name} pilote {p} dB : " + " | ".join(f"{k} {v[4]:.2f}@20 {v[6]:.2f}@30"
                                                         for k, v in r.items()), flush=True)
        out["sets"][name] = so
        json.dump(out, open(path, "w"), indent=1)
        print(f"{name} termine ({time.time() - t0:.0f} s)", flush=True)
    print("->", path, flush=True)


if __name__ == "__main__":
    main()
