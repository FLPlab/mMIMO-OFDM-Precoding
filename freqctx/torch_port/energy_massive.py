"""Complement massif (M=64, K=8) a l'audit d'energie St-Catherine/Ericsson (torch_port/energy_audit.py,
M=64, K=4). Memes tirages que experiments/phase13_massive.py (Sionna UMi, CSI parfait, puissances
reelles, seed 4026, 64 tirages x 600 SC) : debits manquants (R-WMMSE forme Gram a I=5,10,30,100,300,
RZF), MAC (meme convention qu'energy_audit.py : produit complexe = 4 MAC, division/racine = 10 MAC),
energie (Moons v5, meme code que energy_audit.py), et une lecture a debit egal contre notre precodeur
(GramPrecoder d=16, hidden=32, layers=8, mix="triangular_g", tied=False, inp="norm", le precodeur
retenu de experiments/phase13_train_massive.py, FINDINGS "Massif a puissances reelles : precodeur
entraine sur M64K8 + M8K4").

Convention RZF/WMMSE : h [N,K,M] (pas de conjugaison, metrics.sinr(h,w,...) = |h w|^2), comme
precoders/classical.py ; WMMSE Gram derive par push-through de precoders.classical.wmmse (meme
precodeur, verifie numeriquement ci-dessous contre les debits deja valides de train_massive.json).

    bash -c 'source /export/tmp/sala/miniconda/bin/activate tf-gpu; \
             export LD_LIBRARY_PATH=/export/tmp/sala/miniconda/envs/tf-gpu/lib:$LD_LIBRARY_PATH \
             TF_FORCE_GPU_ALLOW_GROWTH=true CUDA_VISIBLE_DEVICES=1; \
             python -u -m torch_port.energy_massive'
"""
import json
import os
import sys
import time

import numpy as np
import tensorflow as tf
import torch

V5 = "/export/tmp/sala/home_archive/ELE6310/ELE6310E"
sys.path.insert(0, V5)
from Pipeline.Energy import compute_energy  # noqa: E402

from channel import ChannelGenerator  # noqa: E402
from config import SystemConfig  # noqa: E402
from sionna.phy.config import config as sionna_config  # noqa: E402
from precoders.classical import rzf as rzf_tf, wmmse as wmmse_std_tf  # noqa: E402
from train import rate_per_sample  # noqa: E402
from models.gram_precoder import GramPrecoder  # noqa: E402

from torch_port.fixedpoint_classical import FX, ldl_inv, normalize_C, wmmse_iter, output, diag  # noqa: E402

RES = "/users/sala/Documents/test_projet/Trans/freq/Sionna/freqctx/results/stecath"
OUT_PATH = os.path.join(RES, "energy_massive.json")
M, K, DIV = 64, 8, 10
SNRS_DB = (10, 20, 30)
ITERS = (5, 10, 30, 100, 300)
ITERS_LONG = (5, 10, 30, 100, 300, 500, 1000, 2000)
uJ = lambda pj: float(pj) / 1e6


def E(mac, act, q):
    return uJ(compute_energy(mac, 0, act, float(q), float(q)))


# ------------------------------------------------------------------ 0. donnees (memes tirages que phase13_massive)
def massive_channels():
    sionna_config.seed = 4026
    gen = ChannelGenerator(SystemConfig(num_bs_ant=64, num_users=8, num_rb=50, scenario="umi", num_slots=1,
                                        relative_power=True))
    DROPS, BATCH = 64, 8
    h = tf.concat([gen(BATCH)[:, 0] for _ in range(DROPS // BATCH)], 0)        # [64, 600, 8, 64]
    return tf.reshape(h, [-1, 8, 64])                                         # [38400, 8, 64]


# ------------------------------------------------------------------ 1. R-WMMSE forme Gram (TF, complex128)
def wmmse_gram_tf(h, noise_var, iters_checkpoints):
    """W = H^H C (push-through de precoders.classical.wmmse) ; noise_var scalaire (float python).
    Retourne {it: W_it} pour chaque it dans iters_checkpoints (une seule passe, la plus longue)."""
    h64 = tf.cast(h, tf.complex128)
    nv = tf.cast(noise_var, tf.float64)
    Kd = h.shape[-2]
    G = tf.matmul(h64, h64, adjoint_b=True)                                   # [N, K, K]
    eye = tf.eye(Kd, dtype=tf.complex128)
    C = tf.linalg.inv(G + tf.cast(Kd, tf.complex128) * tf.cast(nv, tf.complex128) * eye)   # init RZF, en C
    p = tf.reduce_sum(tf.math.real(tf.math.conj(C) * tf.matmul(G, C)), axis=[-2, -1])
    C = C / tf.cast(tf.sqrt(p), C.dtype)[:, None, None]
    out = {}
    nmax = max(iters_checkpoints)
    for it in range(1, nmax + 1):
        T = tf.matmul(G, C)                                                   # = H W
        sig = tf.linalg.diag_part(T)
        tot = tf.cast(tf.reduce_sum(tf.abs(T) ** 2, axis=-1), tf.float64) + nv
        g = tf.math.conj(sig) / tf.cast(tot, tf.complex128)
        omega = tot / (tot - tf.cast(tf.abs(sig) ** 2, tf.float64))
        a = omega * tf.cast(tf.abs(g) ** 2, tf.float64)
        mu = nv * tf.reduce_sum(a, axis=-1)
        A = tf.cast(a[:, :, None], tf.complex128) * G + tf.cast(mu[:, None, None], tf.complex128) * eye
        Bm = tf.linalg.diag(tf.cast(omega, tf.complex128) * tf.math.conj(g))
        C = tf.linalg.solve(A, Bm)
        p = tf.reduce_sum(tf.math.real(tf.math.conj(C) * tf.matmul(G, C)), axis=[-2, -1])
        C = C / tf.cast(tf.sqrt(p), C.dtype)[:, None, None]
        if it in iters_checkpoints:
            out[it] = tf.cast(tf.matmul(h64, C, adjoint_a=True), h.dtype)
    return out


def rates_for(h, snr_db, fn_list):
    """fn_list : liste de (nom, callable(h, nv) -> W). Debit moyen (bps/Hz) par nom."""
    nv = 10.0 ** (-snr_db / 10.0)
    out = {}
    for name, fn in fn_list:
        W = fn(h, nv)
        out[name] = float(tf.reduce_mean(rate_per_sample(h, W, nv)))
    return out


# ------------------------------------------------------------------ 2. MAC (recompte, convention energy_audit.py)
def rzf_counts():
    mac = 4 * K * K * M + 4 * K ** 3 + K * DIV + 4 * M * K * K + 2 * M * K + DIV
    act = 2 * K * M + 2 * 2 * K * K + 2 * M * K
    return mac, act


def gram_counts(n):
    it = 12 * K ** 3 + 10 * K * K + 4 * DIV * K
    mac = 4 * K * K * M + 4 * K ** 3 + n * it + 4 * M * K * K + 2 * M * K + DIV
    act = 2 * K * M + 2 * K * K + 2 * K * K + n * (10 * K * K + 6 * K) + 2 * M * K
    return mac, act


def standard_counts(n):
    """WMMSE classique (une inversion M x M par iteration), pour contexte seulement."""
    r_mac, r_act = rzf_counts()
    it = 4 * K * K * M + (2 * K * K + 6 * K + 3 * K * DIV) + (2 * K * M + 4 * K * M * M + M) + 4 * M * K
    it += 4 * M ** 3 + M * DIV + 4 * M * M * K + 2 * M * K + DIV
    act = 2 * K * K + 6 * K + 2 * M * M + 2 * M * K + 2 * M * M + 2 * M * K
    return r_mac + n * it, r_act + n * act


# ------------------------------------------------------------------ 3. notre precodeur (massif, FFN32, L8, d16)
HID, LAY, D = 32, 8, 16


def pair_layers(hidden=HID, L=LAY, d=D, inp=7):
    """Meme decomposition par couche qu'energy_audit.py:pair_layers (mix "triangular_g", K couches
    distinctes), ici avec K=8 (module-level) : init (inp=7 -> inp="norm", puissance relative incluse),
    L x (a, b, f1, f2), lecture, G, W, L x tri (produit triangulaire)."""
    T = K * K
    lay = {"init": (T * inp * 2 * d, inp * 2 * d + 2 * d, T * 2 * d)}
    for i in range(L):
        x = 2 * d + 3
        lay[f"blocks.{i}.a"] = (T * x * 2 * d, x * 2 * d, T * 2 * d)
        lay[f"blocks.{i}.b"] = (T * x * 2 * d, x * 2 * d, T * 2 * d)
        lay[f"blocks.{i}.f1"] = (T * (x + 2 * d) * hidden, (x + 2 * d) * hidden + hidden, T * hidden)
        lay[f"blocks.{i}.f2"] = (T * hidden * 2 * d, hidden * 2 * d + 2 * d, T * 2 * d)
    lay["read"] = (T * 2 * d * 2, 2 * d * 2 + 2, T * 2)
    lay["G"] = (4 * K * K * M, 0, 2 * K * K)
    lay["W"] = (4 * M * K * K, 0, 2 * M * K)
    for i in range(L):
        lay[f"tri{i}"] = (4 * K ** 3 * d, 0, 2 * K * K * d)
    return lay


def ours_energy_uniform(bits, plus=1, hidden=HID, L=LAY, d=D):
    """Notre precodeur massif N'EST PAS quantifie : energie a bits UNIFORMES (b+1 signes, convention
    LSQ comme energy_audit.py, plus=1), pas une mesure du modele reel."""
    lay = pair_layers(hidden, L, d)
    e = 0.0
    for n, (mac, w, a) in lay.items():
        e += E(mac, w, bits + plus)  # qw=qa=bits+plus (pas de poids/activations distincts ici)
    return e, sum(v[0] for v in lay.values())


# ------------------------------------------------------------------ 4. virgule fixe K=8 (bits mesures), adapte de
# torch_port/fixedpoint_classical.py (prep()/rzf_C() dupliques avec K,bruit generiques ; reste reutilise tel quel)
C128 = torch.complex128


def prep_m(H, nv, fx):
    """Pas de conjugaison (convention metrics.sinr/precoders.classical : h directement, a la difference
    de torch_port.stecath.prep qui conjugue H pour la convention du labo)."""
    h = H.to(C128)
    a = torch.maximum(h.real.abs(), h.imag.abs()).amax(dim=2 if fx.peruser else (1, 2), keepdim=True)
    d = torch.exp2(torch.ceil(torch.log2(a.clamp_min(1e-300))))
    hp = fx.q(h / d, "in", (2,) if fx.peruser else (1, 2))
    nu = fx.q((float(nv) / d[..., 0] ** 2).expand(-1, h.shape[1]).contiguous(), "scal")
    G = fx.q(hp @ hp.conj().transpose(-1, -2), "gram", fx.md)
    return hp, d[..., 0], nu, G


def rzf_C_m(hp, d, nu, G, fx, Kd):
    r = fx.q(Kd * nu, "scal")
    rho = fx.q(fx.rsqrt(fx.q(diag(G).real + r, "scal"), "scal"), "scal")
    B = G + torch.diag_embed(r).to(C128)
    Bpp = fx.q(rho[:, :, None] * B * rho[:, None, :], "inv", fx.md)
    X = ldl_inv(Bpp, fx)
    return fx.q(rho[:, :, None] * X * (rho / d)[:, None, :], "out", fx.md)


def rate_nv(F, H, nv):
    """Meme formule que metrics.sinr/train.rate_per_sample, en torch (H,F [n,K,M]/[n,M,K], pas de conj)."""
    W = torch.matmul(H, F)
    d = torch.diagonal(W.abs() ** 2, dim1=1, dim2=2)
    return torch.log2(1 + d / ((W.abs() ** 2).sum(2) - d + nv)).sum(1)


def run_fx(H, nv, fx, iters_list):
    hp, d, nu, G = prep_m(H, nv, fx)
    C = rzf_C_m(hp, d, nu, G, fx, H.shape[1])
    out = {"RZF": rate_nv(output(hp, C, fx), H.to(C128), nv)}
    C = normalize_C(C, G, fx)
    for it in range(1, max(iters_list) + 1):
        C = wmmse_iter(C, G, nu, fx)
        if it in iters_list:
            out[f"WMMSE {it} it."] = rate_nv(output(hp, C, fx), H.to(C128), nv)
    return out


def measure_bits(H_np, nv, bits_list, iters_list):
    """Debit moyen (float torch) a chaque b de bits_list, sur un sous-echantillon H_np [n,K,M] complex64 numpy."""
    H = torch.from_numpy(H_np).to(torch.complex64)
    with torch.no_grad():
        ref = run_fx(H, nv, FX(None), iters_list)
        ref = {k: float(v.mean()) for k, v in ref.items()}
        res = {}
        for b in bits_list:
            r = run_fx(H, nv, FX(b), iters_list)
            res[b] = {k: float(torch.where(torch.isfinite(v), v, torch.zeros_like(v)).mean()) for k, v in r.items()}
        return ref, res


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    out = {"meta": {"note": __doc__.split("\n")[0], "M": M, "K": K, "div_mac": DIV, "snrs_db": SNRS_DB,
                    "seed": 4026, "tirages": 64, "sc": 600, "scenario": "umi"}}

    h = massive_channels()
    print("donnees", h.shape, f"{time.time() - t0:.0f}s", flush=True)

    # --- debits : RZF, WMMSE standard (controle, 30/300 it, doit retomber sur FINDINGS), WMMSE Gram
    rates = {}
    for snr in SNRS_DB:
        row = rates_for(h, snr, [("RZF", lambda h, nv: rzf_tf(h, nv))])
        row.update(rates_for(h, snr, [(f"WMMSE_std_{n}", (lambda n: lambda h, nv: wmmse_std_tf(h, nv, num_iter=n))(n))
                                      for n in (30, 300)]))
        Ws = wmmse_gram_tf(h, 10.0 ** (-snr / 10.0), ITERS)
        for n, W in Ws.items():
            row[f"WMMSE_gram_{n}"] = float(tf.reduce_mean(rate_per_sample(h, W, 10.0 ** (-snr / 10.0))))
        rates[snr] = row
        print(snr, "dB", {k: round(v, 3) for k, v in row.items()}, f"{time.time() - t0:.0f}s", flush=True)
    out["rates"] = rates

    # --- notre precodeur massif (phase13_train_massive) : debit deja valide (FINDINGS), repris ici
    out["notre_precodeur"] = {"sr": {10: 24.67, 20: 40.62, 30: 60.67},
                               "note": "FINDINGS 'Massif a puissances reelles : precodeur entraine sur "
                                       "M64K8 + M8K4', meme 64 tirages (seed 4026)"}

    # --- lecture a debit egal : WMMSE Gram jusqu'a saturation (optimum local / convergence lente)
    long_rates = {}
    for snr in (20, 30):
        Ws = wmmse_gram_tf(h, 10.0 ** (-snr / 10.0), ITERS_LONG)
        long_rates[snr] = {n: float(tf.reduce_mean(rate_per_sample(h, W, 10.0 ** (-snr / 10.0))))
                           for n, W in Ws.items()}
        print(snr, "dB (longue)", {k: round(v, 3) for k, v in long_rates[snr].items()},
              f"{time.time() - t0:.0f}s", flush=True)
    out["wmmse_gram_long"] = long_rates

    # --- MAC
    mac = {"RZF": rzf_counts()[0]}
    for n in ITERS:
        mac[f"Gram_{n}"] = gram_counts(n)[0]
        mac[f"standard_{n}"] = standard_counts(n)[0]
    net = GramPrecoder(64, d=16, hidden=32, layers=8, mix="triangular_g", tied=False, inp="norm")
    mac["notre_precodeur_macs_per_sc"] = int(net.macs_per_sc(8, 64))
    mac["notre_precodeur_pair_layers_total"] = sum(v[0] for v in pair_layers().values())
    out["mac"] = mac

    # --- energie 16 bits (classiques) + notre precodeur a 8 et 16 bits uniformes (b+1 signes)
    energie16 = {"RZF": E(*rzf_counts(), 16)}
    for n in ITERS:
        energie16[f"Gram_{n}"] = E(*gram_counts(n), 16)
        energie16[f"standard_{n}"] = E(*standard_counts(n), 16)
    e8, mac8 = ours_energy_uniform(8, plus=1)
    e16, mac16 = ours_energy_uniform(16, plus=1)
    energie16["notre_precodeur_8b+1"] = e8
    energie16["notre_precodeur_16b+1"] = e16
    out["energie_uJ"] = energie16

    # --- bits mesures (K=8), sweep reduit sur un sous-echantillon a 20 dB, RZF + Gram (5,10,30,100,300)
    rng = np.random.default_rng(0)
    idx = rng.choice(h.shape[0], size=2000, replace=False)
    H_np = h.numpy()[idx] if hasattr(h, "numpy") else np.asarray(h)[idx]
    nv20 = 10.0 ** (-20.0 / 10.0)
    BITS = (8, 10, 12, 14, 16, 20)
    ref, meas = measure_bits(H_np, nv20, BITS, ITERS)
    out["bits_mesures_20dB"] = {"float": ref, "par_bit": meas, "n_echantillons": 2000}
    # bits minimaux : >= 99% du debit flottant pour tout b' >= b retenu
    min_bits = {}
    for name in ref:
        good = [b for b in BITS if all(meas[bb][name] >= 0.99 * ref[name] for bb in BITS if bb >= b)]
        min_bits[name] = min(good) if good else None
    out["bits_mesures_20dB"]["min_bits_99pct"] = min_bits
    print("bits mesures 20dB", min_bits, f"{time.time() - t0:.0f}s", flush=True)

    json.dump(out, open(OUT_PATH, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("bits_mesures_20dB",)}, indent=1, default=str))
    print("->", OUT_PATH, f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
