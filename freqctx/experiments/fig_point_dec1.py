"""Figures du point d'avancement du 1er decembre 2026 (texte : docs/point_francois_2026-12-01.md).

Aucun calcul : tout est relu depuis results/. Sortie : results/presentation/2026-12-01/
(fig1_pilotes_sites, fig2_zeroshot_fortSNR, fig3_plancher, fig4_energie, fig5_pas_adaptatif ; PDF + PNG).
Les anciennes figures (25 nov.) sont dans results/presentation/2026-11-25/, non touchees.

Sources (JSON epars, toujours presents) :
  fig1 : results/phase19/pilot_refine.json          (chaine pilotes -> precodeur, St-Cath/Decarie/Ericsson)
  fig2 : results/phase18/refine_npass.json          (zero-shot CSI parfait, base/+passe2/+passe x4/WMMSE300)
         (coherent avec results/phase15/refine.json dont il reprend et etend le run "base")
  fig3 : results/phase18/refine_npass.json, champs fuite_db_mediane (meme source que fig2)
  fig4 : results/stecath/energy_audit.json (audit corrige, bits b+1), classical_energy[_ericsson].json,
         energy_v5_h32_L8_ericsson.json ; reference T20 : FINDINGS.md lignes ~1805-1809 (non verifiee).
  fig5 : results/phase18/step_rule_t025.json        (pas fixe 3 vs regle adaptative)

Donnees DENSES (optionnelles, pas encore produites au moment ou ce script a ete ecrit) : si un autre
agent depose results/presentation/2026-12-01/data/{pilotes_sites,zeroshot,wmmse_iters}.json avec le
MEME schema que les sources ci-dessus (juste une grille de SNR/iterations plus fine), ce script les
utilise automatiquement (cf. _try_dense). Sinon il retombe sur les JSON epars -- c'est le cas a la
premiere execution, les figures sont alors produites avec les points sparses existants (SNR 10/20/25/30
pour fig1, 0/10/20/25/30 pour fig2/3). A relancer quand les fichiers denses existeront.

    python -m experiments.fig_point_dec1
"""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from utils import RESULTS  # noqa: E402

OUT = os.path.join(RESULTS, "presentation", "2026-12-01")
DATA_DENSE = os.path.join(OUT, "data")

INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dc"
BLUE, ORANGE, AQUA, PINK = "#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"
DKBLUE, LTORANGE, OLIVE = "#164a85", "#f2a27e", "#8e8d85"

SITE_LABELS = {"stecath": "St-Catherine", "decarie": "Décarie", "ericsson": "Ericsson", "umi": "UMi"}


def style(plt):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
                         "legend.frameon": False, "savefig.dpi": 200})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight")
    print("->", os.path.join(OUT, name))


def load(*p):
    return json.load(open(os.path.join(RESULTS, *p)))


def _try_dense(name):
    p = os.path.join(DATA_DENSE, name)
    if os.path.exists(p):
        try:
            return json.load(open(p))
        except Exception as e:
            print(f"!! données denses {name} illisibles ({e}), on retombe sur les JSON épars")
    return None


# ---------------------------------------------------------------------------------------------------
# fig1 : chaine depuis les pilotes, St-Catherine / Decarie / Ericsson, pilote 20 dB (+ 0 dB en option)
# ---------------------------------------------------------------------------------------------------
def fig1():
    dense = _try_dense("pilotes_sites.json")
    d = dense if (dense and "sets" in dense and "meta" in dense) else load("phase19", "pilot_refine.json")
    meta = d["meta"]
    sites = [("stecath", "St-Catherine"), ("decarie", "Décarie"), ("ericsson", "Ericsson")]
    series = [("v2 + passe (transfert)", "notre modèle (v2 + 2ᵉ passe)", BLUE, "-", "o", 1.8),
              ("v2", "v2 seul", BLUE, ":", None, 1.1),
              ("LMMSE + WMMSE robuste 100 it.", "LMMSE + WMMSE robuste", PINK, "--", "D", 1.4),
              ("Wiener formule fermee + WMMSE 100 it.", "Wiener (retards) + WMMSE", ORANGE, "-.", "s", 1.4)]
    snrs_all = meta["snrs_db"]
    idx30 = [i for i, s in enumerate(snrs_all) if s <= 30]
    snrs = [snrs_all[i] for i in idx30]
    pilots_db = meta.get("pilots_db", [20])
    rows = [20, 0] if 0 in pilots_db else [20]
    fig, axes = plt.subplots(len(rows), 3, figsize=(11.5, 4.1 * len(rows)), squeeze=False)
    for r, pdb in enumerate(rows):
        pkey = f"pilote{pdb}"
        for c, (site, label) in enumerate(sites):
            ax = axes[r][c]
            ref = [d["sets"][site]["csi_parfait"]["WMMSE 300 it."][i] for i in idx30]
            ax.plot(snrs, ref, color=MUTED, ls="-", lw=1.1, label="CSI parfait, WMMSE 300 it. (repère)")
            for key, lab, col, ls, mk, lw in series:
                y = [d["sets"][site][pkey][key][i] for i in idx30]
                ax.plot(snrs, y, color=col, ls=ls, marker=mk, ms=4.5, lw=lw, label=lab)
            ax.set_title(f"{label} — pilote {pdb} dB", color=INK, fontsize=10)
            ax.set_xticks(snrs)
            if r == len(rows) - 1:
                ax.set_xlabel("SNR de données (dB)")
            if c == 0:
                ax.set_ylabel("débit somme (bps/Hz)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, 1.02 if len(rows) == 1 else 1.0))
    fig.suptitle("Chaîne complète depuis les pilotes, M=8, K=4" + ("" if dense else " (SNR 10-30 dB, sparse)"),
                 color=INK, fontsize=10, y=1.1 if len(rows) == 1 else 1.03)
    fig.tight_layout(rect=(0, 0, 1, 0.88 if len(rows) == 1 else 0.93))
    save(fig, "fig1_pilotes_sites")


# ---------------------------------------------------------------------------------------------------
# fig2 : zero-shot CSI parfait, fort SNR, St-Catherine / Decarie / Ericsson
# ---------------------------------------------------------------------------------------------------
def _load_npass():
    dense = _try_dense("zeroshot.json")
    if dense and "csi_parfait" in dense:
        try:
            _ = dense["csi_parfait"]["stecath"]
            return dense
        except Exception:
            pass
    return load("phase18", "refine_npass.json")


def fig2():
    d = _load_npass()["csi_parfait"]
    sites = [("stecath", "St-Catherine"), ("decarie", "Décarie"), ("ericsson", "Ericsson")]
    series = [("base", "précodeur de base (zero-shot)", BLUE, "--", None),
              ("1x_passe2", "base + 2ᵉ passe", BLUE, "-", "o"),
              ("4x_passe2", "base + passe ×4", DKBLUE, "-", "^"),
              ("wmmse300", "WMMSE 300 it. (convergé)", ORANGE, "-", "s")]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), sharey=False)
    for ax, (site, label) in zip(axes, sites):
        snrs = sorted(int(k) for k in d[site] if k != "n" and int(k) <= 30)
        for key, lab, col, ls, mk in series:
            y = [d[site][str(s)][key]["debit"] for s in snrs]
            ax.plot(snrs, y, color=col, ls=ls, marker=mk, ms=4.5, label=lab)
        ax.set_title(label, color=INK, fontsize=10)
        ax.set_xlabel("SNR (dB)")
        ax.set_xticks(snrs)
    axes[0].set_ylabel("débit somme (bps/Hz)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Zero-shot, CSI parfait — on égale WMMSE jusqu'à 30 dB", color=INK, fontsize=10, y=1.12)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, "fig2_zeroshot_fortSNR")


# ---------------------------------------------------------------------------------------------------
# fig3 : plancher d'interference residuelle -- Ericsson et UMi
# ---------------------------------------------------------------------------------------------------
def fig3():
    d = _load_npass()["csi_parfait"]
    sites = [("ericsson", "Ericsson"), ("umi", "UMi")]
    series = [("base", "réseau de base", BLUE, "--", "o"),
              ("1x_passe2", "base + 2ᵉ passe", BLUE, "-", "s"),
              ("wmmse300", "WMMSE 300 it. (convergé)", ORANGE, "-", "^")]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8), sharey=True)
    for ax, (site, label) in zip(axes, sites):
        snrs = sorted(int(k) for k in d[site] if k != "n" and 10 <= int(k) <= 30)
        for key, lab, col, ls, mk in series:
            y = [d[site][str(s)][key]["fuite_db_mediane"] for s in snrs]
            ax.plot(snrs, y, color=col, ls=ls, marker=mk, ms=4.5, label=lab)
        ax.axhline(-45, color=MUTED, ls=":", lw=1)
        ax.annotate("plancher ≈ −45 dB", (snrs[0], -45), fontsize=7, color=MUTED, xytext=(3, 4),
                    textcoords="offset points")
        ax.set_title(label, color=INK, fontsize=10)
        ax.set_xlabel("SNR (dB)")
        ax.set_xticks(snrs)
    axes[0].set_ylabel("fuite d'interférence médiane (dB)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Plancher de précision du réseau de base (SNR 10-30 dB)", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    save(fig, "fig3_plancher")


# ---------------------------------------------------------------------------------------------------
# fig4 : debit vs energie de calcul, St-Catherine / Ericsson
# ---------------------------------------------------------------------------------------------------
def _wmmse_iters_sparse(site_key):
    """Reconstruit la courbe R-WMMSE (forme Gram) 16 bits (donnee directe) et bits mesures (mise a
    l'echelle, voir ci-dessous) a partir des JSON epars existants."""
    cl = load("stecath", "classical_energy.json" if site_key == "stecath" else "classical_energy_ericsson.json")
    methods = cl["methods"]
    aud = load("stecath", "energy_audit.json")["classiques"][site_key]
    iters = sorted(int(k.split()[1]) for k in methods if k.endswith("(forme Gram)"))
    mac = {I: methods[f"WMMSE {I} it. (forme Gram)"]["mac"] for I in iters}
    sr = {I: methods[f"WMMSE {I} it. (forme Gram)"]["sr"] for I in iters}
    e16 = {I: methods[f"WMMSE {I} it. (forme Gram)"]["energy_uJ_16b"] for I in iters}
    # audit : valeurs corrigees (b+1) directement mesurees a I = 5, 30, 100, 300 ("Gram_I")
    anchors = {5: aud["Gram_5"], 30: aud["Gram_30"], 100: aud["Gram_100"], 300: aud["Gram_300"]}
    ratios = [anchors[I]["E_uJ"] / e16[I] for I in anchors]
    coeff = float(np.mean(ratios))  # bits mesures / 16 bits, ~constant (bit-width fixe, cf. commentaire module)
    e_meas = {I: (anchors[I]["E_uJ"] if I in anchors else e16[I] * coeff) for I in iters}
    bits = anchors[30]["bits"]
    return {"iters": iters, "mac": mac, "sr": sr, "e16": e16, "e_meas": e_meas, "bits": bits, "coeff": coeff}


def _load_wmmse_iters(site_key):
    """Schema attendu pour les donnees denses (si l'autre agent les produit un jour) : meme imbrication
    que results/stecath/classical_energy[_ericsson].json + energy_audit.json, juste avec plus de I.
    Si absent ou si le schema ne correspond pas -> repli sur les JSON epars (_wmmse_iters_sparse)."""
    dense = _try_dense("wmmse_iters.json")
    if dense:
        try:
            site = dense[site_key]
            return {"iters": site["iters"], "mac": site["mac"], "sr": site["sr"], "e16": site["e16"],
                    "e_meas": site["e_meas"], "bits": site["bits"], "coeff": site.get("coeff", 1.0)}
        except Exception as e:
            print(f"!! wmmse_iters.json : schéma inattendu ({e}), repli sur les JSON épars")
    return _wmmse_iters_sparse(site_key)


def _panel4(ax, site_key, site_label):
    aud = load("stecath", "energy_audit.json")
    ours_all = aud["ours"]
    rzf_aud = aud["classiques"][site_key]["RZF"]
    cl16 = load("stecath", "classical_energy.json" if site_key == "stecath" else "classical_energy_ericsson.json")
    rzf16 = cl16["methods"]["RZF"]["energy_uJ_16b"]
    wi = _load_wmmse_iters(site_key)
    iters, mac = wi["iters"], wi["mac"]

    # R-WMMSE (Zhao et al., IEEE TSP 2023) : deux conventions de precision
    e_meas = [wi["e_meas"][I] for I in iters]
    e_16 = [wi["e16"][I] for I in iters]
    sr_g = [wi["sr"][I] for I in iters]
    ax.plot(e_meas, sr_g, color=ORANGE, ls="-", marker="o", ms=4, lw=1.4,
             label="R-WMMSE, bits mesurés (audités)")
    ax.plot(e_16, sr_g, color=LTORANGE, ls="--", marker="o", ms=3, lw=1.0, mfc="white",
             label="R-WMMSE, 16 bits (pratique courante)")
    for I in (5, 30, 100, 300):
        if I in wi["e_meas"]:
            txt = "convergé (réf.)" if I == 300 else f"{I} it."
            dy = -9 if I != 100 else 10
            ax.annotate(txt, (wi["e_meas"][I], wi["sr"][I]), fontsize=6.5, color=ORANGE, xytext=(4, dy),
                        textcoords="offset points")
    lo = min(wi["e_meas"].get(5, 1e9), wi["e16"].get(5, 1e9))
    hi = max(wi["e_meas"].get(30, 0), wi["e16"].get(30, 0))
    ax.axvspan(lo, hi, color=GRID, alpha=0.35, lw=0, zorder=0)
    ax.text((lo * hi) ** 0.5, ax.get_ylim()[0], "usage pratique\n(5-30 it.)", fontsize=6, color=MUTED,
             ha="center", va="bottom")

    # WMMSE standard O(M^3), une inversion M x M par iteration (litterature classique)
    std_key = "E13_uJ" if site_key == "stecath" else "E15_uJ"
    std_bits = 13 if site_key == "stecath" else 15
    std_I = [5, 30, 100, 300]
    std_e = [aud["classiques"][site_key][f"standard_{I}"][std_key] for I in std_I]
    std_sr = [aud["classiques"][site_key][f"standard_{I}"]["sr"] for I in std_I]
    ax.plot(std_e, std_sr, color=OLIVE, ls=":", marker="s", ms=4, lw=1.2,
             label="WMMSE standard (M×M/itér., bits mesurés)")

    # RZF : deux conventions
    ax.plot([rzf_aud["E_uJ"]], [rzf_aud["sr"]], color=AQUA, marker="^", ms=8, ls="none",
             label="RZF, bits mesurés (audités)")
    ax.plot([rzf16], [rzf_aud["sr"]], color=AQUA, marker="^", ms=7, ls="none", mfc="white",
             label="RZF, 16 bits")
    ax.text(0.98, 0.03, f"bits mesurés (audités) ici : RZF {rzf_aud['bits']} b, "
            f"R-WMMSE/standard {std_bits} b", transform=ax.transAxes, fontsize=6.3, color=MUTED, va="bottom",
            ha="right")

    # nos reseaux quantifies (ART), 2/4/(8) couches, avec fourchette "+ operations non comptees"
    if site_key == "stecath":
        cfgs = [("stecath_2c", "2 couches"), ("stecath_4c_h32", "4 couches"), ("stecath_8c", "8 couches")]
    else:
        cfgs = [("ericsson_2c", "2 couches"), ("ericsson_4c", "4 couches")]
    pts_e, pts_sr = [], []
    for key, lab in cfgs:
        o = ours_all[key]
        lo_e, hi_e = o["E_corrige_uJ_[b+1, b+1+noncomptes]"]
        sr = o["sr_quant_20k"]
        pts_e.append(lo_e), pts_sr.append(sr)
        ax.plot([lo_e, hi_e], [sr, sr], color=BLUE, lw=2.5, solid_capstyle="butt", alpha=0.5)
        ax.annotate(lab, (lo_e, sr), fontsize=7, color=BLUE, xytext=(-4, 6), textcoords="offset points", ha="right")
    if site_key == "ericsson":  # 8 couches : point seul, fourchette non auditee (cf. rapport)
        pts_e.append(0.19), pts_sr.append(38.48)
        ax.annotate("8 couches\n(~0,19 µJ, non détaillé)", (0.19, 38.48), fontsize=6.5, color=BLUE,
                    xytext=(-4, 6), textcoords="offset points", ha="right")
    ax.plot(pts_e, pts_sr, color=BLUE, marker="o", ms=7, lw=1.3, mfc="white", mew=1.6,
             label="notre précodeur quantifié (ART)")

    # forme structuree T20 : reference non verifiee (FINDINGS.md ~l.1805-1809)
    t20 = {"stecath": (0.107, 27.28), "ericsson": (0.107, 40.90)}[site_key]
    ax.plot([t20[0]], [t20[1]], color=PINK, marker="D", ms=8, mfc="none", mew=1.8, ls="none",
             label="forme structurée T20 (référence, non vérifiée)")

    ax.set_xscale("log")
    ax.set_xlabel("énergie par inférence (µJ)")
    ax.set_title(f"{site_label}, M=64, K=4, CSI parfait", color=INK, fontsize=10)


def fig4():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    _panel4(axes[0], "stecath", "St-Catherine")
    _panel4(axes[1], "ericsson", "Ericsson")
    axes[0].set_ylabel("débit somme (bps/Hz)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=7.3, bbox_to_anchor=(0.5, 0.06))
    fig.suptitle("Débit vs énergie de calcul (audit corrigé, convention b+1)", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0.14, 1, 0.95))
    save(fig, "fig4_energie")


# ---------------------------------------------------------------------------------------------------
# fig5 (optionnelle) : pas frequentiel fixe vs regle adaptative
# ---------------------------------------------------------------------------------------------------
def fig5():
    d = load("phase18", "step_rule_t025.json")
    base_mac = d["meta"]["mac_per_sc_base"]
    fixed_mac = base_mac / d["meta"]["fixed_step"]
    sets = [("umi", "UMi"), ("uma", "UMa"), ("rma", "RMa"), ("stecath", "St-Catherine"), ("decarie", "Décarie"),
            ("ericsson", "Ericsson")]
    snr = "20.0"
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(len(sets))
    mac_fixed = [fixed_mac for _ in sets]
    mac_rule = [d["sets"][s]["rule"][snr]["mac_per_sc"] for s, _ in sets]
    axes[0].bar(x - 0.18, mac_fixed, 0.32, color=OLIVE, label="pas fixe 3")
    axes[0].bar(x + 0.18, mac_rule, 0.32, color=BLUE, label="règle adaptative")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("MAC moyen / sous-porteuse")
    rate_fixed = [d["sets"][s]["fixed3"][snr]["rate"] for s, _ in sets]
    rate_rule = [d["sets"][s]["rule"][snr]["rate"] for s, _ in sets]
    axes[1].bar(x - 0.18, rate_fixed, 0.32, color=OLIVE, label="pas fixe 3")
    axes[1].bar(x + 0.18, rate_rule, 0.32, color=BLUE, label="règle adaptative")
    axes[1].set_ylabel("débit somme (bps/Hz)")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([l for _, l in sets], fontsize=8, rotation=15)
        ax.legend(fontsize=8)
    fig.suptitle(f"Pas fréquentiel, SNR {int(float(snr))} dB, pilote {d['meta']['pilot_snr_db']:.0f} dB",
                 color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    save(fig, "fig5_pas_adaptatif")


# ---------------------------------------------------------------------------------------------------
# fig6 : lancer de rayons (labo), depuis les pilotes -- debits ABSOLUS (equivalent de figE_raytracing,
# 2026-11-25, qui etait en % du WMMSE CSI parfait). Source : data/pilotes_sites.json (meme jeu que fig1).
# ---------------------------------------------------------------------------------------------------
def fig6():
    dense = _try_dense("pilotes_sites.json")
    d = dense if (dense and "sets" in dense and "meta" in dense) else load("phase19", "pilot_refine.json")
    meta = d["meta"]
    sites = [("stecath", "St-Catherine"), ("decarie", "Décarie"), ("ericsson", "Ericsson")]
    pilots_db = meta.get("pilots_db", [20])
    pilots = [p for p in (0, 10, 20) if p in pilots_db] or sorted(pilots_db)
    series = [("v2 + passe (transfert)", "notre modèle v0 (v2 + 2ᵉ passe)", BLUE),
              ("LMMSE + WMMSE robuste 100 it.", "LMMSE + WMMSE robuste", PINK),
              ("Wiener formule fermee + WMMSE 100 it.", "Wiener (retards) + WMMSE", ORANGE)]
    snrs_all = meta["snrs_db"]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.4), squeeze=False)
    x = np.arange(len(pilots))
    for r, snr_db in enumerate((20, 30)):
        i = snrs_all.index(snr_db) if snr_db in snrs_all else len(snrs_all) - 1
        for c, (site, label) in enumerate(sites):
            ax = axes[r][c]
            ref = d["sets"][site]["csi_parfait"]["WMMSE 300 it."][i]
            for n, (key, lab, col) in enumerate(series):
                y = [d["sets"][site][f"pilote{p}"][key][i] for p in pilots]
                ax.bar(x + (n - 1) * 0.26, y, 0.24, color=col, label=lab)
            ax.axhline(ref, color=MUTED, ls="--", lw=1.2,
                       label="CSI parfait, WMMSE 300 it. (repère)" if (r, c) == (0, 0) else None)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{p} dB" for p in pilots])
            ax.set_title(f"{label} — {snr_db} dB", color=INK, fontsize=10)
            if c == 0:
                ax.set_ylabel("débit somme (bps/Hz)")
            if r == 1:
                ax.set_xlabel("pilote (dB)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Canaux de lancer de rayons (labo), depuis les pilotes — débits absolus" +
                 ("" if dense else " (JSON épars)"), color=INK, fontsize=11, y=1.05)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    save(fig, "fig6_lancer_de_rayons")


# ---------------------------------------------------------------------------------------------------
# fig7 : debit REEL de WMMSE selon le nombre d'iterations (equivalent de figC_wmmse_iters, 2026-11-25,
# qui etait rapporte en % de notre precodeur). Source : data/wmmse_iters_m8k4.json, M=8 K=4, CSI parfait.
# ---------------------------------------------------------------------------------------------------
def fig7():
    d = _try_dense("wmmse_iters_m8k4.json")
    if not d:
        print("!! wmmse_iters_m8k4.json absent, fig7 ignorée")
        return
    sites = [("umi", "UMi"), ("stecath", "St-Catherine"), ("decarie", "Décarie"), ("ericsson", "Ericsson")]
    iters = d["meta"]["iters"]
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.2), squeeze=False)
    for r, snr in enumerate((20, 30)):
        for c, (site, label) in enumerate(sites):
            ax = axes[r][c]
            so = d[site]
            y = so[f"rate_wmmse_{snr}dB"]
            ax.plot(iters, y, color=ORANGE, marker="o", ms=3.5, lw=1.4,
                     label="WMMSE (débit réel)" if (r, c) == (0, 0) else None)
            ax.axhline(so[f"rate_base_{snr}dB"], color=BLUE, ls="--", lw=1.3,
                       label="notre précodeur, base" if (r, c) == (0, 0) else None)
            ax.axhline(so[f"rate_base_passe2_{snr}dB"], color=DKBLUE, ls="-", lw=1.3,
                       label="base + 2ᵉ passe" if (r, c) == (0, 0) else None)
            ax.axvspan(5, 30, color=GRID, alpha=0.4, lw=0, zorder=0)
            ax.text((5 * 30) ** 0.5, 0.02, "plage pratique\n(5-30 it.)", transform=ax.get_xaxis_transform(),
                    fontsize=6, color=MUTED, ha="center", va="bottom")
            i300 = iters.index(300)
            ax.annotate("convergé\n(référence)", (300, y[i300]), fontsize=6.5, color=ORANGE, xytext=(-4, 6),
                        textcoords="offset points", ha="right")
            ax.set_xscale("log")
            ax.set_xticks([1, 5, 10, 30, 100, 300])
            ax.set_xticklabels(["1", "5", "10", "30", "100", "300"])
            ax.set_title(f"{label} — {snr} dB", color=INK, fontsize=10)
            if r == 1:
                ax.set_xlabel("itérations WMMSE")
            if c == 0:
                ax.set_ylabel("débit somme (bps/Hz)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Débit réel de WMMSE selon le nombre d'itérations, M=8, K=4, CSI parfait",
                 color=INK, fontsize=11, y=1.05)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save(fig, "fig7_wmmse_iterations")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    style(plt)
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    fig7()
