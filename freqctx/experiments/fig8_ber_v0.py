"""Figure 8 du point d'avancement du 1er decembre 2026 : BER avec modulation, CHAINE COMPLETE depuis les
pilotes (modele v0, suite de fig1_pilotes_sites qui portait sur le debit Shannon). Aucun calcul : tout est
relu depuis results/phase19/ber_v0.json (experiments/phase19_ber_v0.py). Fichier nouveau, independant de
fig_point_dec1.py (non modifie).

Sortie : results/presentation/2026-12-01/fig8_ber.{pdf,png} -- debit TRANSMIS (modulation adaptative par
flux, cible BER 1e-3) vs SNR de donnees, un panneau par jeu (UMi, St-Catherine, Decarie, Ericsson),
pilote 10 dB, debits absolus, meme style (couleurs/police) que les autres figures de ce dossier.

    python -m experiments.fig8_ber_v0
"""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from utils import RESULTS  # noqa: E402

OUT = os.path.join(RESULTS, "presentation", "2026-12-01")

INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dc"
BLUE, ORANGE, AQUA, PINK = "#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"
DKBLUE, OLIVE = "#164a85", "#8e8d85"

SETS = [("umi", "UMi"), ("stecath", "St-Catherine"), ("decarie", "Décarie"), ("ericsson", "Ericsson")]
PILOT_DB = 10
SERIES = [("v0 (v2 + passe au-dela de 20 dB)", "notre modèle v0 (v2 + 2ᵉ passe > 20 dB)", BLUE, "-", "o", 1.8),
          ("v2 seul", "v2 seul (sans la 2ᵉ passe)", BLUE, ":", None, 1.1),
          ("LMMSE + WMMSE robuste 100 it.", "LMMSE + WMMSE robuste", PINK, "--", "D", 1.4),
          ("Wiener formule fermee + WMMSE 100 it.", "Wiener (retards) + WMMSE", ORANGE, "-.", "s", 1.4),
          ("LMMSE + RZF", "LMMSE + RZF", AQUA, ":", "^", 1.2),
          ("MRT", "MRT", OLIVE, ":", "x", 1.0)]


def style(plt):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
                         "legend.frameon": False, "savefig.dpi": 200})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight")
    print("->", os.path.join(OUT, name))


def load():
    return json.load(open(os.path.join(RESULTS, "phase19", "ber_v0.json")))


def fig8():
    d = load()
    meta = d["meta"]
    snrs = meta["snrs_db"]
    pkey = f"pilote{PILOT_DB}"
    fig, axes = plt.subplots(1, len(SETS), figsize=(3.0 * len(SETS) + 1.0, 3.9), sharey=False)
    for ax, (name, label) in zip(axes, SETS):
        so = d["sets"][name][pkey]
        for key, lab, col, ls, mk, lw in SERIES:
            y = so[key]["debit_adapt"]
            ax.plot(snrs, y, color=col, ls=ls, marker=mk, ms=4.5, lw=lw, label=lab)
        ax.set_title(label, color=INK, fontsize=10)
        ax.set_xlabel("SNR de données (dB)")
        ax.set_xticks(snrs)
    axes[0].set_ylabel("débit transmis (bits/symbole = bps/Hz)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f"BER avec modulation, chaîne complète depuis les pilotes — débit transmis, "
                 f"modulation adaptative (cible BER 10⁻³), pilote {PILOT_DB} dB",
                 color=INK, fontsize=10.5, y=1.16)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    save(fig, "fig8_ber")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    style(plt)
    fig8()
