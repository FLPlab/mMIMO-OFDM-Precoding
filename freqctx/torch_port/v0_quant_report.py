"""Synthese : debit et energie de la v0 quantifiee (torch_port/art_v0.py) contre LMMSE + WMMSE robuste
(references Keras de torch_port/export_v0.py), -> results/phase19/v0_quant.json.

Energie : Pipeline/Energy.compute_energy (Moons v5, convention de torch_port/energy_audit.py), par SC,
bits appris b + 1 (LSQ borne a +-(2^b - 1) : b + 1 bits signes) ; parties flottantes a 32 bits.
  v0 a snr <= 20 dB : encodeur / 612 + precodeur v2 ; a snr > 20 dB : + 2e passe (politique v0).
  Encodeur : IDFT / DFT en FFT radix 2 (convention macs_per_sc(fft=True)) ; variante en matrices donnee.
Classiques (virgule fixe, b bits signe compris, convention de l'audit). Largeur b_mes MESUREE en M8K4 par
torch_port/fixedpoint_m8k4.py (results/phase19/fixedpoint_m8k4.json : WMMSE forme Gram 100 it., CSI parfait,
critere 0,1 bps/Hz, par jeu et SNR : 11-12 bits a 20 dB, 13-14 a 30 dB) ; l'estimation LMMSE est supposee
tenir dans la meme largeur (non mesure) ; on donne aussi 16 bits :
  * estimation LMMSE (Sionna LMMSEInterpolator en frequence) : filtre F x N complexe par (utilisateur,
    antenne) -> 4 N K M MAC reelles par SC ; borne basse : estimation dans le domaine des retards
    (IDFT + gain par retard + DFT en FFT, comme le chemin lineaire de notre encodeur, sans le reseau) ;
  * WMMSE a I iterations (I = 0 : RZF) : forme Gram K x K (comptage de energy_audit.gram_counts, M = 8 ;
    borne basse, la version robuste a covariance d'erreur n'a pas exactement cette forme) et forme
    standard M x M (energy_audit.standard_counts, M = 8 ; borne haute).
"Au meme debit" : plus petit I (interpole lineairement entre les I calcules) tel que LMMSE + WMMSE robuste
atteigne le debit de la v0 quantifiee ; "non atteint" si meme 100 iterations n'y arrivent pas.

    python -u -m torch_port.v0_quant_report --prec v0q_prec_lam1 --all v0q_all_lam1
"""
import argparse
import json
import math
import os
import sys

import numpy as np

V5 = "/export/tmp/sala/home_archive/ELE6310/ELE6310E"
sys.path.insert(0, V5)
from Pipeline.Energy import compute_energy  # noqa: E402

ROOT = "/users/sala/Documents/test_projet/Trans/freq/Sionna/freqctx/results/phase19"
F, K, M, N, DIV = 612, 4, 8, 153, 10
SETS, PILOTS, SNRS = ["umi", "stecath", "decarie", "ericsson"], [0, 10, 20], [20, 30]
uJ = lambda pj: float(pj) / 1e6


def E(mac, act, q, w=0):
    return uJ(compute_energy(mac, w, act, float(q), float(q)))


# ------------------------------------------------------------------ classiques (M = 8)
def rzf_counts():
    mac = 4 * K * K * M + 4 * K ** 3 + K * DIV + 4 * M * K * K + 2 * M * K + DIV
    return mac, 2 * K * M + 2 * 2 * K * K + 2 * M * K


def gram_counts(n):
    it = 4 * K ** 3 + 2 * K * K + 6 * K + 3 * K * DIV + 2 * K * K + 4 * K ** 3 + K * DIV + 4 * K * K \
        + 4 * K ** 3 + 2 * K * K
    mac = 4 * K * K * M + 4 * K ** 3 + n * it + 4 * M * K * K + 2 * M * K + DIV
    act = 2 * K * M + 4 * K * K + n * (10 * K * K + 6 * K) + 2 * M * K
    return mac, act


def standard_counts(n):
    r_mac, r_act = rzf_counts()
    it = 4 * K * K * M + (2 * K * K + 6 * K + 3 * K * DIV) + (2 * K * M + 4 * K * M * M + M) + 4 * M * K
    it += 4 * M ** 3 + M * DIV + 4 * M * M * K + 2 * M * K + DIV
    act = 2 * K * K + 6 * K + 2 * M * M + 2 * M * K + 2 * M * M + 2 * M * K
    return r_mac + n * it, r_act + n * act


def lmmse_counts():
    """Par SC : filtre F x N complexe par (k, m) ; poids = filtre (une table par SNR pilote) ramene par SC."""
    return 4 * N * K * M, 2 * K * M, 2 * F * N / F


def lmmse_delay_counts():
    """Borne basse : IDFT (2N points) + gain par retard + DFT (2F points), FFT radix 2, par SC."""
    fl = lambda n: 2 * n * math.log2(n)
    mac = K * M * (fl(2 * N) + fl(2 * F) + 2 * 2 * N) / F
    return mac, 2 * K * M


def classical_energy(I, b):
    lm_mac, lm_act, lm_w = lmmse_counts()
    ld_mac, ld_act = lmmse_delay_counts()
    gm, ga = gram_counts(I) if I > 0 else rzf_counts()
    sm, sa = standard_counts(I) if I > 0 else rzf_counts()
    est = E(lm_mac, lm_act, b, lm_w)
    est_lo = E(ld_mac, ld_act, b)
    return {"LMMSE": est, "LMMSE_retards_borne_basse": est_lo, "WMMSE_gram": E(gm, ga, b),
            "WMMSE_standard": E(sm, sa, b), "MAC_LMMSE": lm_mac, "MAC_WMMSE_gram": gm, "MAC_WMMSE_standard": sm}


# ------------------------------------------------------------------ nos energies
def group_e(counts_g, bits, plus):
    e = 0.0
    for n, (mac, w, a, (kw, ka)) in counts_g.items():
        qw = bits[kw] + plus if kw in bits else 32.0
        qa = bits[ka] + plus if ka in bits else 32.0
        e += uJ(compute_energy(mac, w, a, qw, qa))
    return e


def ours(run, plus=1.0):
    c, b = run["counts"], run["bits"]
    g = {k: group_e(c[k], b, plus) for k in ("enc", "base", "refine")}
    return {"encodeur_par_bande_uJ": g["enc"], "encodeur_par_SC_uJ": g["enc"] / F, "precodeur_v2_par_SC_uJ": g["base"],
            "passe_par_SC_uJ": g["refine"],
            "v0_par_SC_uJ_snr<=20": g["enc"] / F + g["base"], "v0_par_SC_uJ_snr>20": g["enc"] / F + g["base"] + g["refine"]}


def mean_bits(run, plus=1.0):
    b = run["bits"]
    out = {}
    for blk, pre in (("encodeur", ("estimator.",)), ("precodeur_v2", ("precoder.",)), ("passe", ("refine.",))):
        w = [v for k, v in b.items() if k.startswith(pre) and k.endswith(".w")]
        a = [v for k, v in b.items() if k.startswith(pre) and k.endswith(".a")]
        out[blk] = {"poids": float(np.mean(w)) + plus if w else None, "activations": float(np.mean(a)) + plus if a else None}
    prods = {"encodeur": ["y", "g", "coef", "ghat", "enc0_q", "enc0_k", "enc0_att", "enc0_v", "enc1_q", "enc1_k",
                          "enc1_att", "enc1_v"],
             "precodeur_v2": ["h", "c1"] + [f"p{i}_{s}" for i in range(8) for s in "ab"],
             "passe": ["w1n", "c2"] + [f"r{i}_{s}" for i in range(4) for s in "ab"]}
    for blk, names in prods.items():
        v = [b[n] for n in names if n in b]
        out[blk]["operandes_produits"] = float(np.mean(v)) + plus if v else None
    if "idft" in b:
        out["encodeur"]["IDFT_DFT_constantes"] = [b["idft"] + plus, b["dft"] + plus]
    return out


def iters_for(sweep, target):
    """Plus petit I (interpole) tel que debit(I) >= target ; None si non atteint."""
    Is = sorted(int(k.split("=")[1]) for k in sweep)
    r = [sweep[f"I={i}"] for i in Is]
    for j, (i, x) in enumerate(zip(Is, r)):
        if x >= target:
            if j == 0:
                return float(i)
            i0, x0 = Is[j - 1], r[j - 1]
            return i0 + (i - i0) * (target - x0) / (x - x0)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prec", required=True)
    ap.add_argument("--all", required=True)
    ap.add_argument("--extra", default="", help="autres runs (virgules) pour le balayage de lambda")
    a = ap.parse_args()
    runs = {"precodeur+passe quantifies (encodeur flottant)": json.load(open(f"{ROOT}/v0_quant_runs/{a.prec}.json")),
            "tout quantifie": json.load(open(f"{ROOT}/v0_quant_runs/{a.all}.json"))}
    tf = json.load(open(f"{ROOT}/v0_quant_tf_ref.json"))
    out = {"meta": {"note": __doc__.split("\n")[0], "runs": {k: v["tag"] for k, v in runs.items()},
                    "convention_bits": "b+1 bits signes pour nos quantificateurs LSQ ; b bits signe compris (classiques)",
                    "snrs_db": SNRS, "pilots_db": PILOTS, "drops": tf["meta"]["drops"]}}
    # controle du portage (flottant PyTorch contre Keras, memes donnees)
    r0 = runs["tout quantifie"]["eval"]
    out["controle_portage_flottant_moins_keras"] = {
        s: {f"pilote{p}": [r0[s][f"pilote{p}"]["flottant"]["v2"][0] - tf["sets"][s][f"pilote{p}"]["v2"][0],
                           r0[s][f"pilote{p}"]["flottant"]["v2+passe"][1] - tf["sets"][s][f"pilote{p}"]["v2 + passe"][1]]
            for p in PILOTS} for s in SETS}
    # debits
    deb = {}
    for s in SETS:
        deb[s] = {}
        for p in PILOTS:
            row = {"v0 flottant": runs["tout quantifie"]["eval"][s][f"pilote{p}"]["flottant"]["v0"]}
            for k, rn in runs.items():
                row[f"v0 {k}"] = rn["eval"][s][f"pilote{p}"]["quantifie"]["v0"]
            sw = tf["sets"][s][f"pilote{p}"]["LMMSE + WMMSE robuste"]
            row["LMMSE + RZF"] = sw["I=0"]
            row["LMMSE + WMMSE robuste 10 it."] = sw["I=10"]
            row["LMMSE + WMMSE robuste 100 it."] = sw["I=100"]
            deb[s][f"pilote{p}"] = row
    out["debit_bps_Hz_[20dB,30dB]"] = deb
    # energies
    en = {}
    for k, rn in runs.items():
        en[k] = {"b+1": ours(rn, 1.0), "b (convention du labo)": ours(rn, 0.0), "32 bits": ours({**rn, "bits": {}}, 0.0),
                 "bits_moyens_b+1": mean_bits(rn), "MAC_par_SC": {"encodeur_fft": rn["mac"]["fft"]["enc"] / F,
                                                                  "encodeur_matrices": rn["mac"]["matrices"]["enc"] / F,
                                                                  "precodeur_v2": rn["mac"]["fft"]["base"],
                                                                  "passe": rn["mac"]["fft"]["refine"]},
                 "encodeur_matrices_par_SC_uJ_b+1": rn["E_pJ_matrices"]["b+1"]["enc"] / F / 1e6}
    out["energie_v0"] = en
    cl = {}
    for b in (11, 12, 13, 14, 16):
        cl[f"{b} bits"] = {f"I={I}": classical_energy(I, b) for I in (0, 1, 2, 3, 5, 10, 20, 30, 50, 100)}
    out["energie_classiques_par_SC_uJ"] = cl
    fxp = json.load(open(f"{ROOT}/fixedpoint_m8k4.json"))["sets"]
    bmes = {st: {snr: fxp[st][f"{snr}dB"]["bits_min_0.1bps"]["WMMSE 100 it."] for snr in SNRS} for st in SETS}
    out["bits_classiques_mesures_M8K4"] = bmes
    # comparaison au meme debit
    cmp_ = {}
    eq = en["tout quantifie"]["b+1"]
    for s in SETS:
        cmp_[s] = {}
        for p in PILOTS:
            sw = tf["sets"][s][f"pilote{p}"]["LMMSE + WMMSE robuste"]
            for j, snr in enumerate(SNRS):
                target = deb[s][f"pilote{p}"]["v0 tout quantifie"][j]
                I = iters_for({k: v[j] for k, v in sw.items()}, target)
                e_ours = eq["v0_par_SC_uJ_snr<=20"] if snr <= 20 else eq["v0_par_SC_uJ_snr>20"]
                row = {"debit_v0_quantifie": target, "E_v0_quantifie_uJ": e_ours,
                       "debit_LMMSE_WMMSE_100": sw["I=100"][j], "iterations_au_meme_debit": I}
                Ic = 100 if I is None else max(I, 0)
                row["bits_classiques_mesures"] = bmes[s][snr]
                for lab_b, b in (("bmes", bmes[s][snr]), ("16", 16)):
                    c0 = classical_energy(math.floor(Ic), b)
                    c1 = classical_energy(math.ceil(Ic), b)
                    fr = Ic - math.floor(Ic)
                    lin = lambda key: (1 - fr) * c0[key] + fr * c1[key]
                    row[f"E_LMMSE+WMMSE_{lab_b}_uJ_[gram,standard]"] = [lin("LMMSE") + lin("WMMSE_gram"),
                                                                        lin("LMMSE") + lin("WMMSE_standard")]
                    row[f"E_WMMSE_seul_{lab_b}_uJ_[gram,standard]"] = [lin("WMMSE_gram"), lin("WMMSE_standard")]
                    row[f"E_estimation_retards_borne_basse_{lab_b}_uJ"] = lin("LMMSE_retards_borne_basse")
                if I is None:
                    row["note"] = "debit non atteint par LMMSE + WMMSE robuste 100 it. (energie donnee a 100 it.)"
                cmp_[s][f"pilote{p}_{snr}dB"] = row
    out["comparaison_meme_debit"] = cmp_
    if a.extra:
        out["balayage_lambda"] = {}
        for tag in [a.prec, a.all] + a.extra.split(","):
            rn = json.load(open(f"{ROOT}/v0_quant_runs/{tag}.json"))
            e = ours(rn, 1.0)
            u = rn["eval"]["umi"]["pilote10"]
            out["balayage_lambda"][tag] = {"lambda": rn["lambda"], "stage": rn["stage"],
                                           "val_umi_p10_[flottant,quantifie]_20dB": [
                                               rn["validation_umi_p10"]["flottant"]["v0"][0],
                                               rn["validation_umi_p10"]["quantifie"]["v0"][0]],
                                           "umi_p10_perte_20dB": u["flottant"]["v0"][0] - u["quantifie"]["v0"][0],
                                           "umi_p10_perte_30dB": u["flottant"]["v0"][1] - u["quantifie"]["v0"][1],
                                           "E_v0_par_SC_uJ_[<=20,>20]": [e["v0_par_SC_uJ_snr<=20"], e["v0_par_SC_uJ_snr>20"]]}
    path = f"{ROOT}/v0_quant.json"
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("debit_bps_Hz_[20dB,30dB]",)}, indent=1))
    print(json.dumps(out["energie_v0"], indent=1))
    print("->", path)


if __name__ == "__main__":
    main()
