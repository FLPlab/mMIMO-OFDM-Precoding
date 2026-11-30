"""Phase 19 -- la regle de pas frequentiel adaptatif (phase 18, experiments/phase18_step_rule.py,
experiments/phase18_step_rule_t025.py, results/phase18/step_rule_t025.json : s*delta_f <=
1/(alpha0*tau_rms*10**(gamma*SNR/10)), (alpha0, gamma) = (6.465, 0.50) regles sur Sionna UMi EN CSI
PARFAIT) n'a jamais ete testee dans la chaine reelle depuis les pilotes. Hypothese : en CSI estime,
l'erreur d'estimation domine, donc la regle (qui ne connait que l'etalement des retards du vrai
canal) est trop prudente -- on peut calculer le precodeur sur moins de SC sans perte de debit.

EVALUATION SEULE, aucun entrainement. Chaine v0 (decision de phase 19, cf. FINDINGS.md "Phase 19") :
encodeur frequentiel (DelayDomainPrecoder.encode, phase7 pilot_rand_ph32_norm_relpow, chargee comme
experiments.phase19_pilot_refine.load_v2) + precodeur v2 (GramPrecoder M8K4) jusqu'a 20 dB, + 2e
passe (RefineNet, poids TRANSFERES phase15/refine_L4) AU-DELA de 20 dB -- meme fonction que
experiments.phase19_genie_gap.v0_fn, reimplementee ici pour choisir la branche par SC-ancre. Le
precodeur (et la passe) sont calcules sur 1 SC sur s (ancres) et W est interpole lineairement sur
toute la bande, EXACTEMENT comme experiments.phase15_adaptive_step.rates_per_drop, mais appliques a
la sortie de l'encodeur (CSI ESTIMEE) au lieu du vrai canal (CSI parfaite dans phase 15/18).
L'encodeur, lui, voit TOUJOURS toute la bande une seule fois (son cout ne depend pas de s -- compte
separement dans les MAC).

tau_rms estime depuis les pilotes : experiments.phase18_step_rule.tau_from_pilots (LS + LMMSE,
covariance du melange comme l'encodeur), au pilote EVALUE (pas fixe a 20 dB comme dans phase 18).

Jeux : UMi/UMa/RMa + St-Catherine/Decarie/Ericsson -- memes tirages que experiments.phase19_pilot_refine
(seed 4026+10i pour les 3GPP, seed=13 pour les sites, 192 tirages). Pilote 0/10/20 dB, SNR de
donnees 10/20/30 dB. Pas candidats s = 1, 3, 6, 12, 24 (sous-ensemble de phase15/18/18t025, pour
limiter le cout -- le point de l'etude est la comparaison des regles, pas une grille fine de s).

(1) pas fixe (1, 3, 6, 12, 24).
(2) regle ACTUELLE (alpha0=6.465, gamma=0.50, cf. ci-dessus) : meme formule, tau_rms ESTIME depuis
    les pilotes de cette chaine (au lieu du vrai canal).
(3) oracle par tirage : plus grand pas (parmi les candidats) dont la perte relative de debit (vs
    s=1, VRAIE, dans cette chaine) est <= 0.5%.
(4) recalage de (alpha0, gamma) sur UMi DANS CETTE CHAINE (meme procedure de grille que
    experiments.phase18_step_rule.calibrate, cible perte MOYENNE sur les 3 SNR <= 0.25%), calibre
    SEPAREMENT par pilote (le tau_rms estime ET le debit de la chaine dependent du pilote), puis
    applique zero-shot (memes alpha0/gamma) aux 5 autres jeux au meme pilote.

MAC moyens par SC : encodeur (constant, une fois par bande, COMPTE SEPAREMENT des 3 regles de pas)
+ precodeur (base 717 k MAC/SC du GramPrecoder M8K4, + passe au-dela de 20 dB) proportionnel a
1/s_moyen_harmonique.

    python -u -m experiments.phase19_step_pilots [--quick] [--sets umi,ericsson]
"""
import argparse
import json
import os
import time

import numpy as np
import tensorflow as tf

from config import SystemConfig
from csi import UplinkSounder
from experiments.phase15_adaptive_step import gather_by_step, oracle_step, s_stats, tau_rms_idft
from experiments.phase18_step_rule import alpha_of_snr, calibrate, rule_step_2p, tau_from_pilots
from experiments.phase19_pilot_refine import (B, DROPS, PILOTS, SETS, channels, encode, load_refine15,
                                              load_v2, refine_on, sound)
from precoders.classical import normalize_power
from train import rate_per_sample
from utils import RESULTS, git_commit

STEPS_V0 = [1, 3, 6, 12, 24]
SNRS = [10.0, 20.0, 30.0]
CALIB_SET = "umi"
CALIB_TARGET = 0.0025                         # perte moyenne <= 0.25% (meme cible que step_rule_t025)
ORACLE_THRESH = 0.005                         # oracle <= 0.5% de perte, par tirage
ALPHA0_CUR, GAMMA_CUR = 6.464996918602302, 0.5   # results/phase18/step_rule_t025.json (CSI parfait)
OUT = os.path.join(RESULTS, "phase19", "step_pilots.json")


def make_v0_fn(prec, rt):
    """v0 (decision de phase 19) : precodeur v2 seul jusqu'a 20 dB, passe transferee AU-DELA --
    renvoie une fonction (x[n,K,M], snr_db[n]) -> W[n,M,K] pour un SNR DONNE (meme branche pour
    toute l'entree, comme experiments.phase19_genie_gap.v0_fn)."""
    def pick(snr):
        return rt if snr > 20 else prec
    return pick


def rates_per_drop_v0(hh, h, fn, s, snr, batch=B):
    """hh [B,F,K,M] : sortie de l'encodeur (CSI estimee). h [B,F,K,M] : vrai canal (debit). fn :
    precodeur (+ passe) choisi pour ce SNR (deja selectionne par make_v0_fn). Precodeur calcule sur
    les ancres (1 SC sur s), W interpole lineairement sur toute la bande (comme
    experiments.phase15_adaptive_step.rates_per_drop), renormalise, debit sur le VRAI canal."""
    Bn, F, K, M = hh.shape
    anchors = np.unique(np.append(np.arange(0, F, s), F - 1))
    A = len(anchors)
    nv = 10.0 ** (-snr / 10.0)
    j = np.clip(np.searchsorted(anchors, np.arange(F), side="right") - 1, 0, A - 2)
    t_np = ((np.arange(F) - anchors[j]) / (anchors[j + 1] - anchors[j])).astype(np.float32)[None, :, None, None]
    out = []
    for b in range(0, Bn, batch):
        hb, hhb = h[b:b + batch], hh[b:b + batch]
        nb = hhb.shape[0]
        ha = tf.gather(hhb, anchors, axis=1)
        wa = fn(tf.reshape(ha, [-1, K, M]), tf.fill([nb * A], float(snr)))
        wa = tf.reshape(wa, [nb, A, M, K])
        t = tf.cast(t_np, wa.dtype)
        w = (1 - t) * tf.gather(wa, j, axis=1) + t * tf.gather(wa, j + 1, axis=1)
        w = normalize_power(tf.reshape(w, [-1, M, K]))
        r = rate_per_sample(tf.reshape(hb, [-1, K, M]), w, nv)
        out.append(tf.reduce_mean(tf.reshape(r, [nb, F]), axis=1))
    return tf.concat(out, 0).numpy()


def rates_all_steps(hh, h, pick, snrs, steps):
    return {snr: {s: rates_per_drop_v0(hh, h, pick(snr), s, snr) for s in steps} for snr in snrs}


def add_rule_entry(entry, key, tau, rates, alpha0, gamma, delta_f, mac_enc, mac_prec, mac_refine):
    entry[key] = {}
    for snr in SNRS:
        s_r = rule_step_2p(tau, snr, alpha0, gamma, delta_f, STEPS_V0)
        stats = s_stats(s_r)
        r = float(np.mean(gather_by_step(rates[snr], s_r)))
        rate1_mean = float(np.mean(rates[snr][1]))
        mac_var = mac_prec + (mac_refine if snr > 20 else 0.0)
        entry[key][str(snr)] = {**stats, "rate": r,
                                 "mac_per_sc": mac_enc + mac_var / stats["s_mean_harmonic"],
                                 "pct_loss": 100 * (rate1_mean - r) / rate1_mean}


def add_fixed_entries(entry, rates, mac_enc, mac_prec, mac_refine):
    entry["fixed"] = {}
    for s in STEPS_V0:
        entry["fixed"][str(s)] = {}
        for snr in SNRS:
            rate1_mean = float(np.mean(rates[snr][1]))
            r = float(np.mean(rates[snr][s]))
            mac_var = mac_prec + (mac_refine if snr > 20 else 0.0)
            entry["fixed"][str(s)][str(snr)] = {"rate": r, "mac_per_sc": mac_enc + mac_var / s,
                                                 "pct_loss": 100 * (rate1_mean - r) / rate1_mean}


def add_oracle_entry(entry, rates, mac_enc, mac_prec, mac_refine):
    entry["oracle"] = {}
    for snr in SNRS:
        rate1_mean = float(np.mean(rates[snr][1]))
        s_o = oracle_step(rates[snr], STEPS_V0, ORACLE_THRESH)
        stats = s_stats(s_o)
        r_o = float(np.mean(gather_by_step(rates[snr], s_o)))
        mac_var = mac_prec + (mac_refine if snr > 20 else 0.0)
        entry["oracle"][str(snr)] = {**stats, "rate": r_o,
                                      "mac_per_sc": mac_enc + mac_var / stats["s_mean_harmonic"],
                                      "pct_loss": 100 * (rate1_mean - r_o) / rate1_mean}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="32 tirages, UMi et Ericsson, fichier _quick")
    ap.add_argument("--sets", default=None)
    a = ap.parse_args()
    n_drops = 32 if a.quick else DROPS
    sets = a.sets.split(",") if a.sets else (["umi", "ericsson"] if a.quick else SETS)
    path = OUT.replace(".json", "_quick.json") if a.quick else OUT
    os.makedirs(os.path.dirname(path), exist_ok=True)

    cfg = SystemConfig()
    delta_f = cfg.subcarrier_spacing
    K, M = cfg.num_users, cfg.num_bs_ant

    net = load_v2()
    prec = net.precoder
    rt = refine_on(prec, load_refine15())
    pick = make_v0_fn(prec, rt)
    from experiments.phase7_context import cov_mixture
    cov = cov_mixture()
    lmm_snd = UplinkSounder(cfg, "lmmse", cov)

    mac_prec = float(prec.macs_per_sc(K))
    mac_refine = float(rt.macs_per_sc(K))
    mac_enc = float(net.macs_per_sc(K) - mac_prec)
    print(f"MAC/SC : encodeur {mac_enc:.0f} (constant) | precodeur v2 {mac_prec:.0f} (s=1) "
          f"| passe (>20dB) +{mac_refine:.0f} (s=1)", flush=True)

    out = json.load(open(path)) if os.path.exists(path) else {"sets": {}}
    out["meta"] = {"git_commit": git_commit(), "created": time.strftime("%Y-%m-%d %H:%M"),
                   "delta_f_hz": delta_f, "steps": STEPS_V0, "snrs_db": SNRS, "pilots_db": PILOTS,
                   "drops": n_drops, "oracle_thresh_pct": 100 * ORACLE_THRESH,
                   "calib_set": CALIB_SET, "calib_target_pct": 100 * CALIB_TARGET,
                   "alpha0_cur": ALPHA0_CUR, "gamma_cur": GAMMA_CUR,
                   "mac_per_sc_encoder": mac_enc, "mac_per_sc_precoder_v2": mac_prec,
                   "mac_per_sc_refine_extra": mac_refine,
                   "base_v2": "phase7/pilot_rand_ph32_norm_relpow", "refine_transfer": "phase15/refine_L4"}

    calib_recal = {}        # (alpha0, gamma) recalibres, par pilote -- sur CALIB_SET seulement
    cache = {}               # (name, p) -> (tau_p, rates) pour ne pas recalculer CALIB_SET

    def process(name, p, h, cfgx):
        if (name, p) in cache:
            return cache[(name, p)]
        ls, lm, ev = sound(name, p, h, cfgx, cov)
        hh = encode(net, ls)
        tau_p = tau_from_pilots(h, lmm_snd, delta_f, pilot_snr_db=float(p))
        rates = rates_all_steps(hh, h, pick, SNRS, STEPS_V0)
        cache[(name, p)] = (tau_p, rates)
        return tau_p, rates

    # ---- calibration (4) sur CALIB_SET, separement par pilote ----
    if CALIB_SET in sets:
        t1 = time.time()
        h0, cfg0 = channels(CALIB_SET, n_drops)
        for p in PILOTS:
            tau_p, rates = process(CALIB_SET, p, h0, cfg0)
            alpha0, gamma, s_cal, worst, mean = calibrate(tau_p, rates, delta_f, STEPS_V0, SNRS, CALIB_TARGET)
            calib_recal[p] = (alpha0, gamma)
            print(f"recalage {CALIB_SET} pilote {p} dB : alpha0={alpha0:.4f} gamma={gamma:.3f} "
                  f"(s_moy={s_cal:.2f}, perte moy={100*mean:.3f}%, pire SNR={100*worst:.3f}%) "
                  f"({time.time()-t1:.0f} s)", flush=True)
        out["meta"]["calib_recal"] = {str(p): {"alpha0": calib_recal[p][0], "gamma": calib_recal[p][1]}
                                       for p in PILOTS}

    for name in sets:
        t0 = time.time()
        h, cfgx = channels(name, n_drops)
        entry = out["sets"].get(name, {})
        for p in PILOTS:
            t1 = time.time()
            tau_p, rates = process(name, p, h, cfgx)
            key = f"pilote{p}"
            e = {"tau_rms_pilot_ns": {"median": float(np.median(tau_p) * 1e9),
                                       "p10": float(np.percentile(tau_p, 10) * 1e9),
                                       "p90": float(np.percentile(tau_p, 90) * 1e9)}}
            add_fixed_entries(e, rates, mac_enc, mac_prec, mac_refine)
            add_rule_entry(e, "rule_cur", tau_p, rates, ALPHA0_CUR, GAMMA_CUR, delta_f,
                           mac_enc, mac_prec, mac_refine)
            if p in calib_recal:
                a0r, gr = calib_recal[p]
                add_rule_entry(e, "rule_recal", tau_p, rates, a0r, gr, delta_f,
                               mac_enc, mac_prec, mac_refine)
            add_oracle_entry(e, rates, mac_enc, mac_prec, mac_refine)
            entry[key] = e
            print(f"{name} pilote {p} dB : tau_est {e['tau_rms_pilot_ns']['median']:.1f} ns | "
                  f"regle_cur s_moy@20 {e['rule_cur']['20.0']['s_mean_harmonic']:.2f} "
                  f"perte {e['rule_cur']['20.0']['pct_loss']:.2f}% mac {e['rule_cur']['20.0']['mac_per_sc']:.0f} | "
                  + (f"recal s_moy@20 {e['rule_recal']['20.0']['s_mean_harmonic']:.2f} "
                     f"perte {e['rule_recal']['20.0']['pct_loss']:.2f}% | " if "rule_recal" in e else "")
                  + f"oracle s_moy@20 {e['oracle']['20.0']['s_mean_harmonic']:.2f} "
                  f"perte {e['oracle']['20.0']['pct_loss']:.2f}% ({time.time()-t1:.0f} s)", flush=True)
        out["sets"][name] = entry
        json.dump(out, open(path, "w"), indent=1)
        print(f"{name} termine ({time.time() - t0:.0f} s)", flush=True)
    print("->", path, flush=True)


if __name__ == "__main__":
    main()
