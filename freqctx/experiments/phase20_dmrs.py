"""Phase 20, tache P6 -- granularite en frequence du precodeur et estimation DMRS COTE TELEPHONE.

Jusqu'ici le debit supposait que le telephone connait parfaitement son canal effectif e_kk(f) = h_k(f) w_k(f). En
5G, il l'estime sur les DMRS precodes et peut supposer W constant dans un PRG (TS 38.214 5.1.2.3). Question : que
devient le debit, pour chaque methode, selon la granularite de W et l'estimateur du telephone ?

Granularite de W (calcule par chaque methode sur SA propre estimation du canal) :
  SC          : W par SC, tel quel
  SC aligne   : W par SC, chaque colonne tournee pour que h^_k(f) w_k(f) soit reel positif (la station le peut :
                elle connait h^ ; le debit en CSI parfait cote telephone ne change pas)
  PRG P RB    : W de la SC centrale du PRG, constant sur le PRG (P = 2, 4) -- conforme 5G
  ancres s    : W aligne calcule 1 SC sur s, interpole lineairement, renormalise par SC (s = 3, 6, 12)
Estimateur du telephone (une DMRS sur deux SC, bruit au SNR de donnees, couche par couche) :
  parfait     : e_kk connu (convention des phases 0-19)
  DMRS 2 RB   : interpolation lineaire des DMRS a l'interieur de chaque bloc de 24 SC (jamais a travers un PRG)
  DMRS bande  : interpolation lineaire sur toute la bande
  DMRS 2 RB lisse : moyenne glissante de 3 DMRS voisines du bloc, puis interpolation (debruitage simple)
Debit : sum_k log2(1 + |e_kk|^2 / (sum_{j!=k} |e_kj|^2 + sigma^2 + |e_kk - e^_kk|^2)) (erreur d'estimation traitee
comme du bruit, convention prudente).

Methodes (memes canaux et sondages que phase19_pilot_refine) : v0 (encodeur + precodeur v2 + passe au-dela de 20 dB),
Wiener formule fermee + WMMSE 100 it., LMMSE + WMMSE robuste 100 it., LMMSE + RZF.
Controle : (SC, parfait) doit redonner les chiffres de phase19_pilot_refine.

    python -u -m experiments.phase20_dmrs [--quick] [--sets umi,ericsson] [--pilots 10] [--drops 96]
"""
import argparse
import json
import os
import time

import numpy as np
import tensorflow as tf
from sionna.phy.config import config as sionna_config

from experiments.phase12_robust import KAPPA
from experiments.phase12_wiener import wiener
from experiments.phase19_pilot_refine import (B, SETS, channels, encode, fill, load_refine15, load_v2, refine_on,
                                              sound)
from experiments.phase7_context import cov_mixture
from precoders.classical import rzf, wmmse
from utils import RESULTS, git_commit

OUT = os.path.join(RESULTS, "phase20_dmrs")
SNRS = [10, 20, 30]
CHUNK = 8192


def per_sc(fn, x, snr, err=None):
    """fn(x [n,K,M], nv, snr, err) -> W [n,M,K], applique par morceaux ; x [D,F,K,M] -> W [D,F,M,K]."""
    D, F, K, M = x.shape
    xf = tf.reshape(x, [-1, K, M])
    ef = None if err is None else tf.reshape(err, [-1, K, M])
    nv = 10.0 ** (-snr / 10.0)
    w = [fn(xf[i:i + CHUNK], nv, snr, None if ef is None else ef[i:i + CHUNK]) for i in range(0, xf.shape[0], CHUNK)]
    return tf.reshape(tf.concat(w, 0), [D, F, M, K])


def normalize_sc(w):
    p = tf.reduce_sum(tf.abs(w) ** 2, axis=[-2, -1], keepdims=True)
    return w / tf.cast(tf.sqrt(p), w.dtype)


def align(w, hh):
    """Tourne chaque colonne k pour que h^_k w_k soit reel positif. w [D,F,M,K], hh [D,F,K,M]."""
    e = tf.linalg.diag_part(tf.matmul(hh, w))                                   # [D,F,K]
    ph = tf.math.conj(e) / tf.cast(tf.maximum(tf.abs(e), 1e-12), e.dtype)
    return w * ph[:, :, None, :]


def interp_matrix(F, positions, block=None):
    """Matrice [F, len(positions)] d'interpolation lineaire (valeur tenue aux bords), par blocs de `block` SC
    (None = toute la bande) : aucune SC n'utilise une position d'un autre bloc."""
    P = np.zeros((F, len(positions)), np.float32)
    pos = np.asarray(positions)
    blocks = [(0, F)] if block is None else [(b, min(b + block, F)) for b in range(0, F, block)]
    for b0, b1 in blocks:
        idx = np.where((pos >= b0) & (pos < b1))[0]
        p = pos[idx]
        for f in range(b0, b1):
            if f <= p[0]:
                P[f, idx[0]] = 1
            elif f >= p[-1]:
                P[f, idx[-1]] = 1
            else:
                j = np.searchsorted(p, f, side="right") - 1
                t = (f - p[j]) / (p[j + 1] - p[j])
                P[f, idx[j]], P[f, idx[j + 1]] = 1 - t, t
    return tf.constant(P, tf.complex64)


def smoothed(F, positions, block, width=3):
    """Interpolation lineaire precedee d'une moyenne glissante de `width` DMRS voisines du meme bloc (debruitage
    simple, comme un filtre de Wiener court cote telephone)."""
    pos = np.asarray(positions)
    n = len(pos)
    S = np.zeros((n, n), np.float32)
    blk = pos // block
    for i in range(n):
        nb = [j for j in range(i - width // 2, i + width // 2 + 1) if 0 <= j < n and blk[j] == blk[i]]
        S[i, nb] = 1.0 / len(nb)
    return interp_matrix(F, positions, block) @ tf.constant(S, tf.complex64)


def regimes(w_sc, hh, F):
    """{nom: W [D,F,M,K]} a partir du W par SC et de l'estimation de la station."""
    wa = align(w_sc, hh)
    out = {"SC": w_sc, "SC aligne": wa}
    for prb in (2, 4):
        n = 12 * prb
        centers = np.minimum(np.arange(F) // n * n + n // 2, F - 1)
        out[f"PRG {prb} RB"] = tf.gather(wa, centers, axis=1)
    for s in (3, 6, 12):
        anchors = np.unique(np.append(np.arange(0, F, s), F - 1))
        A = interp_matrix(F, anchors)
        out[f"ancres s={s}"] = normalize_sc(tf.einsum("fa,damk->dfmk", A, tf.gather(wa, anchors, axis=1)))
    return out


def rate(h, w, nv, est=None, seed=0):
    """Debit somme moyen ; est = None (parfait) ou matrice d'interpolation DMRS [F, F/2] (DMRS sur les SC paires)."""
    e = tf.matmul(h, w)                                                         # [D,F,K,K] e[k,j] = h_k w_j
    p = tf.abs(e) ** 2
    sig = tf.linalg.diag_part(p)
    interf = tf.reduce_sum(p, axis=-1) - sig
    mse = 0.0
    if est is not None:
        ekk = tf.linalg.diag_part(e)                                            # [D,F,K]
        g = tf.random.Generator.from_seed(seed)
        dm = ekk[:, ::2]
        n = tf.complex(g.normal(tf.shape(dm)), g.normal(tf.shape(dm))) * tf.cast(np.sqrt(nv / 2), tf.complex64)
        e_hat = tf.einsum("fp,dpk->dfk", est, dm + n)
        mse = tf.abs(ekk - e_hat) ** 2
    r = tf.reduce_sum(tf.math.log(1.0 + sig / (interf + nv + mse)), axis=-1) / np.log(2.0)
    return float(tf.reduce_mean(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sets", default=None)
    ap.add_argument("--pilots", default="10")
    ap.add_argument("--drops", type=int, default=96)
    a = ap.parse_args()
    n_drops = 16 if a.quick else a.drops
    sets = a.sets.split(",") if a.sets else (["umi", "ericsson"] if a.quick else SETS)
    pilots = [int(p) for p in a.pilots.split(",")]
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "dmrs_quick.json" if a.quick else "dmrs.json")
    out = json.load(open(path)) if os.path.exists(path) else {"sets": {}}
    out["meta"] = {"git_commit": git_commit(), "created": time.strftime("%Y-%m-%d %H:%M"), "snrs_db": SNRS,
                   "drops": n_drops, "dmrs": "1 SC sur 2, bruit au SNR de donnees, interpolation lineaire",
                   "rate": "erreur d'estimation du telephone traitee comme du bruit"}
    net = load_v2()
    prec = net.precoder
    rt = refine_on(prec, load_refine15())
    cov = cov_mixture()
    for name in sets:
        t0 = time.time()
        h, cfg = channels(name, n_drops)
        F = h.shape[1]
        ests = {"parfait": None, "DMRS 2 RB": interp_matrix(F, np.arange(0, F, 2), 24),
                "DMRS bande": interp_matrix(F, np.arange(0, F, 2)),
                "DMRS 2 RB lisse": smoothed(F, np.arange(0, F, 2), 24)}
        so = out["sets"].setdefault(name, {})
        for p in pilots:
            ls, lm, ev = sound(name, p, h, cfg, cov)
            hh = encode(net, ls)
            wn = wiener(ls, KAPPA)
            methods = {
                "v0": (hh, lambda x, nv, s, e: (rt if s > 20 else prec)(x, fill(x, s)), None),
                "Wiener + WMMSE 100 it.": (wn, lambda x, nv, s, e: wmmse(x, nv, num_iter=100), None),
                "LMMSE + WMMSE robuste 100 it.": (lm, lambda x, nv, s, e: wmmse(x, nv, num_iter=100, err_var=e), ev),
                "LMMSE + RZF": (lm, lambda x, nv, s, e: rzf(x, nv), None)}
            res = so.setdefault(f"pilote{p}", {})
            for mname, (est_bs, fn, err) in methods.items():
                rm = {}
                for snr in SNRS:
                    nv = 10.0 ** (-snr / 10.0)
                    w_sc = per_sc(fn, est_bs, snr, err)
                    for reg, w in regimes(w_sc, est_bs, F).items():
                        for ue, est in ests.items():
                            rm.setdefault(reg, {}).setdefault(ue, []).append(
                                rate(h, w, nv, est, seed=1000 * p + snr))
                res[mname] = rm
                print(f"{name} p{p} {mname} : " + " | ".join(
                    f"{reg} {rm[reg]['parfait'][1]:.2f}/{rm[reg]['DMRS 2 RB'][1]:.2f}@20" for reg in rm), flush=True)
            json.dump(out, open(path, "w"), indent=1)
        print(f"{name} termine ({time.time() - t0:.0f} s)", flush=True)
    print("->", path, flush=True)


if __name__ == "__main__":
    main()
