"""Phase 19 -- BER sous CSI imparfait, CHAINE COMPLETE depuis les pilotes (demande F. Leduc-Primeau :
"BER avec une modulation sous CSI imparfait"). EVALUATION SEULE. Reutilise deux scripts existants tels
quels, sans aucune modification :
  - phase14_ber : BER REEL par simulation de symboles QAM Gray (QPSK a 256-QAM, demodulation dure,
    egalisation par le gain effectif CONNU du recepteur), modulation adaptative par flux (table MCS,
    cible BER 1e-3 non code -> debit transmis) et BER 16-QAM fixe sur les flux actifs (evaluate_ber).
  - phase19_pilot_refine : le modele v0 (encodeur frequentiel + precodeur v2, poids
    weights/phase7/pilot_rand_ph32_norm_relpow) et le sondage pilote (controle de puissance montant) sur
    UMi (phase11_power) et les 3 sites du labo (chaine phase13_lab, convention psi2az).

v0 = la decision prise au point du 1er decembre (POINT.md section 1) : v2 seul jusqu'a 20 dB inclus,
v2 + 2e passe (transfert, poids weights/phase15/refine_L4) AU-DELA de 20 dB (25 et 30 dB).

Precodeurs compares (meme sondage LS/LMMSE pour tous, pilote 0/10/20 dB, graine fixe par (jeu, pilote)) :
  v0                              : v2 (<=20 dB) / v2 + passe transfert (>20 dB), sur l'encodeur neuronal
  v2 seul                         : encodeur + precodeur v2, sans la 2e passe (montre l'apport de v0)
  LMMSE + WMMSE robuste 100 it.   : estimation LMMSE (covariance du melange 3GPP) + WMMSE robuste a
                                    l'erreur moyenne (phase12_robust)
  Wiener + WMMSE 100 it.          : estimation Wiener formule fermee (kappa=4, phase12_wiener) + WMMSE
                                    (non robuste, l'erreur n'est pas caracterisee analytiquement ici)
  LMMSE + RZF                    : estimation LMMSE + RZF (alpha = K sigma^2)
  MRT                             : sur l'estimation LMMSE (gain seul, le moins sensible a la CSI)

Jeux : UMi (3GPP, graine 4026, phase11_power) et St-Catherine / Decarie / Ericsson (labo, graine 13,
192 tirages). Pilote 0 / 10 / 20 dB. SNR de donnees 0 a 30 dB par pas de 5 (grille de phase14_csi).

Sortie : results/phase19/ber_v0.json (ecrit au fur et a mesure, un jeu a la fois).
Figure (separee) : experiments/fig8_ber_v0.py -> results/presentation/2026-12-01/fig8_ber.{pdf,png}

    python -u -m experiments.phase19_ber_v0 [--quick] [--sets umi,ericsson]
"""
import argparse
import json
import os
import time

from experiments.phase12_robust import KAPPA
from experiments.phase12_wiener import wiener
from experiments.phase14_ber import _selftest, evaluate_ber
from experiments.phase14_csi import PILOTS, SNRS
from experiments.phase19_pilot_refine import (REFINE15, SITES, channels, cov_mixture, encode, fill,
                                              load_refine15, load_v2, refine_on, sound)
from precoders.classical import mrt, rzf, wmmse
from utils import RESULTS, git_commit

MY_SETS = ["umi"] + SITES
DROPS = 192
SEUIL_V0_DB = 20.0
OUT = os.path.join(RESULTS, "phase19", "ber_v0.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="32 tirages, UMi et Ericsson, fichier _quick")
    ap.add_argument("--sets", default=None)
    a = ap.parse_args()
    n_drops = 32 if a.quick else DROPS
    sets = a.sets.split(",") if a.sets else (["umi", "ericsson"] if a.quick else MY_SETS)
    path = OUT.replace(".json", "_quick.json") if a.quick else OUT
    os.makedirs(os.path.dirname(path), exist_ok=True)

    _selftest()
    net = load_v2()
    prec = net.precoder
    r15 = load_refine15()
    rt = refine_on(prec, r15)                                              # transfert, memes poids que phase19
    cov = cov_mixture()

    def v0_fn(x, nv, s, e):
        return prec(x, fill(x, s)) if s <= SEUIL_V0_DB else rt(x, fill(x, s))

    fns_hh = {"v0 (v2 + passe au-dela de 20 dB)": v0_fn,
              "v2 seul": lambda x, nv, s, e: prec(x, fill(x, s))}
    fns_lmmse = {"LMMSE + WMMSE robuste 100 it.": lambda x, nv, s, e: wmmse(x, nv, num_iter=100, err_var=e),
                 "LMMSE + RZF": lambda x, nv, s, e: rzf(x, nv),
                 "MRT": lambda x, nv, s, e: mrt(x, nv)}
    fns_wiener = {"Wiener formule fermee + WMMSE 100 it.": lambda x, nv, s, e: wmmse(x, nv, num_iter=100)}

    out = json.load(open(path)) if os.path.exists(path) else {"sets": {}}
    out["meta"] = {"git_commit": git_commit(), "created": time.strftime("%Y-%m-%d %H:%M"), "snrs_db": SNRS,
                   "pilots_db": PILOTS, "drops": n_drops, "base_v2": "phase7/pilot_rand_ph32_norm_relpow",
                   "refine_transfer": REFINE15, "seuil_v0_db": SEUIL_V0_DB, "conv_sites": "psi2az",
                   "note": "debit_adapt en bits/symbole (bps/Hz) ; BER reel par simulation de symboles "
                           "(pas l'approximation gaussienne, cf. phase14_ber) ; flux actifs sur K=4 ; "
                           "ber_16qam/actifs_16qam = modulation fixe 16-QAM sur les flux actifs"}

    for name in sets:
        t0 = time.time()
        h, cfg = channels(name, n_drops)
        so = {}
        for p in PILOTS:
            tp = time.time()
            ls, lm, ev = sound(name, p, h, cfg, cov)                       # graine pilote fixee dans sound()
            hh = encode(net, ls)
            we = wiener(ls, KAPPA)
            r = {}
            r.update(evaluate_ber(fns_hh, hh, h))
            r.update(evaluate_ber(fns_lmmse, lm, h, ev))
            r.update(evaluate_ber(fns_wiener, we, h))
            so[f"pilote{p}"] = r
            i20 = SNRS.index(20)
            print(f"{name} pilote {p} dB ({time.time() - tp:.0f} s) : " + " | ".join(
                f"{k} debit@20={v['debit_adapt'][i20]:.2f} BER16@20={v['ber_16qam'][i20]:.1e}"
                for k, v in r.items()), flush=True)
        out["sets"][name] = so
        json.dump(out, open(path, "w"), indent=1)
        print(f"{name} termine ({time.time() - t0:.0f} s)", flush=True)
    print("->", path, flush=True)


if __name__ == "__main__":
    main()
