"""Phase 20, taches F5 + F6 -- modele de charge FPGA parametrable (premiere version analytique, sans synthese).

Charge par slot = groupes d'utilisateurs x unites de frequence (PRG, ancres ou SC) ; latence par slot <= T.
Cout par unite (un precodeur K x M) en cycles, cale sur les implantations ROUTEES de la phase 19 (U280, M = 64,
K = 4, FINDINGS « FPGA : RZF et R-WMMSE implantes avec le meme outil » et « quantification par le producteur ») :
  notre replie S = 8 (2 couches) : 8 441 cycles / 64 SC = 132 cycles par SC a 292 MHz, 64,4 k LUT, 422 DSP ;
    en replie, le debit vaut ~S cycles par token de paire (les couches sont pipelinees : le 8 couches replie fait
    8 991 cycles / 64 SC en synthese) -> cycles/SC ~ S K^2 (+ produit triangulaire : K termes par token) ;
  notre stream (2 couches) : 1 116 cycles / 64 SC (cosimulation) ; route le 1er dec. (hls_work/l2_stream_l03_d_ck3) :
    125 k LUT, 2 325 DSP, horloge 4 ns manquee (WNS -4,7 ns) -> ~115 MHz ;
  RZF : 27,8 us / 64 SC a 295 MHz (128 cycles par SC) ; R-WMMSE : 31,2 / 70,4 us par lot de 64 SC a 5 / 30 it.
  (263 MHz) -> 128 / 289 cycles par SC, soit ~97 + 6,4 I cycles par SC (512 cycles par iteration PAR LOT de 64 SC).
Mise a l'echelle en K (ESTIMATION, a remplacer par des syntheses) : notre precodeur en K^2 tokens ; RZF et R-WMMSE
en K^3 (inversion / iteration K x K a parallelisme fixe) pour la partie K x K, en K^2 M pour G et W.

Sortie : results/phase20_load/load_model.json + tableau imprime : pour chaque (regime, bande, K, methode),
latence d'une instance, instances pour tenir T, LUT totales en % de l'U280.

    python -u -m experiments.phase20_load_model [--T 0.5] [--groups 1]
"""
import argparse
import json
import math
import os
import time

from utils import RESULTS, git_commit

U280_LUT, U280_DSP = 1_304_000, 9_024
BANDS = {"20 MHz": 51, "40 MHz": 106, "100 MHz": 273}          # RB a 30 kHz (TS 38.101-1)


def units(regime, n_rb):
    n_sc = 12 * n_rb
    return {"PRG 4 RB": math.ceil(n_rb / 4), "PRG 2 RB": math.ceil(n_rb / 2), "ancres s=3": math.ceil(n_sc / 3) + 1,
            "SC": n_sc}[regime]


def methods(K, M=64):
    """{nom: (cycles par unite, horloge MHz, LUT par instance, DSP par instance, statut)}."""
    k4 = (K / 4) ** 2
    k3 = (K / 4) ** 3
    gm = (K / 4) ** 2                                           # G et W en K^2 M (M fixe a 64 ici)
    tri = max(1.0, K / 8)                                       # produit triangulaire : K termes, S = 8 cycles par token
    ours_fold = 132 * k4 * tri
    rzf_cyc = 27.8e-6 * 295e6 / 64                              # ~128 cycles par SC a K = 4
    return {
        "nous replie S=8, 2 couches": (ours_fold, 292, 64_400, 422, "route a K=4" if K == 4 else "estime"),
        "nous replie S=8, 8 couches": (ours_fold * 8991 / 8441, 280, 703_000 / 2.3, 962,
                                       "synthese a K=4 (LUT / 2,3 comme au routage du 2 couches)" if K == 4 else "estime"),
        "nous stream, 2 couches": (1116 / 64 * k4 * tri, 115, 125_470, 2325,
                                   "route a K=4, 250 MHz manque (WNS -4,7 ns) -> ~115 MHz" if K == 4 else "estime"),
        "RZF": (rzf_cyc * (0.5 * gm + 0.5 * k3), 295, 66_000, 290, "route a K=4" if K == 4 else "estime"),
        "R-WMMSE 30 it.": (97 * (0.5 * gm + 0.5 * k3) + 6.4 * 30 * k3, 263, 96_000, 410,
                           "route a K=4" if K == 4 else "estime"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=float, default=0.5, help="delai de calcul par slot, ms")
    ap.add_argument("--groups", type=int, default=1, help="groupes d'utilisateurs co-ordonnances par slot")
    a = ap.parse_args()
    rows = []
    for K in (4, 8, 16):
        for band, n_rb in BANDS.items():
            for regime in ("PRG 2 RB", "ancres s=3", "SC"):
                n = units(regime, n_rb) * a.groups
                for m, (cyc, mhz, lut, dsp, status) in methods(K).items():
                    lat1 = n * cyc / (mhz * 1e6) * 1e3                          # ms, une instance
                    inst = max(1, math.ceil(lat1 / a.T))
                    rows.append({"K": K, "bande": band, "regime": regime, "unites_par_slot": n, "methode": m,
                                 "cycles_par_unite": round(cyc), "latence_1_instance_ms": round(lat1, 4),
                                 "instances": inst, "LUT_pct": round(100 * inst * lut / U280_LUT, 1),
                                 "DSP_pct": round(100 * inst * dsp / U280_DSP, 1), "statut": status})
    out = {"meta": {"git_commit": git_commit(), "created": time.strftime("%Y-%m-%d %H:%M"), "T_ms": a.T,
                    "groups": a.groups, "U280": {"LUT": U280_LUT, "DSP": U280_DSP},
                    "note": "estimation analytique ; seuls les points K=4 'route' sont mesures"}, "rows": rows}
    os.makedirs(os.path.join(RESULTS, "phase20_load"), exist_ok=True)
    path = os.path.join(RESULTS, "phase20_load", f"load_model_T{a.T:g}_g{a.groups}.json")
    json.dump(out, open(path, "w"), indent=1)
    for K in (4, 8, 16):
        print(f"\n== K = {K}, T = {a.T} ms, {a.groups} groupe(s) par slot : instances (LUT % U280)")
        for band in BANDS:
            for regime in ("PRG 2 RB", "ancres s=3", "SC"):
                rr = [r for r in rows if r["K"] == K and r["bande"] == band and r["regime"] == regime]
                print(f"  {band:7s} {regime:10s} " + " | ".join(f"{r['methode'].split(',')[0][:22]}"
                      f"{' 8c' if '8 couches' in r['methode'] else ''}: {r['instances']} ({r['LUT_pct']}%)" for r in rr))
    print("->", path)


if __name__ == "__main__":
    main()
