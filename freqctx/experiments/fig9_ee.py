"""Figure 9 (point du 1er decembre) : efficacite energetique EE = debit / energie de calcul par precodeur,
en fonction du debit atteint. Une methode iterative (R-WMMSE) trace une courbe (EE baisse quand on lui
demande plus de debit) ; RZF et nos modeles sont des points. La comparaison juste se lit A DEBIT EGAL
(verticale) : rapport d'EE annote pour chacun de nos points, contre R-WMMSE 16 bits interpole au meme debit.

Panneaux : (a) St-Catherine et (b) Ericsson, M=64, K=4, CSI parfait (protocole du labo, audit corrige) ;
(c) massif M=64, K=8, UMi, CSI parfait, 20 et 30 dB ; (d) M=8, K=4, chaine complete depuis les pilotes
(pilote 10 dB, 30 dB) : v0 quantifiee contre LMMSE + RZF / WMMSE robuste 10 / 100 it.

Sources (aucun calcul nouveau, que des JSON existants) : results/stecath/energy_audit.json,
classical_energy[_ericsson].json (via fig_point_dec1._load_wmmse_iters), energy_massive.json,
results/phase19/v0_quant.json. Classiques a 16 bits (bits mesures en pointille pour (a), (b)) ; nos
reseaux en b+1 bits (ART), sauf massif (non quantifie par ART, 8 bits supposes).
R-WMMSE massif a 500/1000/2000 it. : energie extrapolee lineairement (cout affine en I), marqueurs creux.

    python -m experiments.fig9_ee
"""
import numpy as np

from experiments.fig_point_dec1 import (AQUA, BLUE, GRID, INK, LTORANGE, MUTED, ORANGE, _load_wmmse_iters, load,
                                        plt, save, style)

SITE_COL = {"umi": "#6b6a63", "stecath": "#2a78d6", "decarie": "#1baf7a", "ericsson": "#e87ba4"}
SITE_LAB = {"umi": "UMi", "stecath": "St-Catherine", "decarie": "Décarie", "ericsson": "Ericsson"}


def e_at_rate(iters, rates, energies, r, tol=0.05):
    """Energie de la methode iterative au debit r ; None si non atteint (a tol bps/Hz pres). Le debit est
    concave en nombre d'iterations : on interpole log(I) en fonction du debit, puis l'energie (affine en I)."""
    iters, rates, energies = (np.asarray(x, dtype=float) for x in (iters, rates, energies))
    if r > rates.max() + tol:
        return None
    if r >= rates.max():
        return float(energies[-1])
    if r <= rates.min():
        return float(energies[0])
    i = int(np.searchsorted(rates, r))
    t = (r - rates[i - 1]) / (rates[i] - rates[i - 1])
    I = np.exp(np.log(iters[i - 1]) + t * (np.log(iters[i]) - np.log(iters[i - 1])))
    u = (I - iters[i - 1]) / (iters[i] - iters[i - 1])
    return float(energies[i - 1] + u * (energies[i] - energies[i - 1]))


def annotate_ratio(ax, r, e_ours, iters, rates, energies, dy=8, color=BLUE, show_none=True):
    e_w = e_at_rate(iters, rates, energies, r)
    if e_w is None:
        if not show_none:
            return None
        txt = "WMMSE n'atteint pas\nce débit"
    else:
        txt = f"×{e_w / e_ours:.1f}".replace(".", ",")
    ax.annotate(txt, (r, r / e_ours), fontsize=7.5, color=color, xytext=(6, dy), textcoords="offset points",
                fontweight="bold")
    return e_w


def panel_k4(ax, site_key, site_label):
    aud = load("stecath", "energy_audit.json")
    wi = _load_wmmse_iters(site_key)
    iters = wi["iters"]
    sr = np.array([wi["sr"][I] for I in iters])
    e16 = np.array([wi["e16"][I] for I in iters])
    em = np.array([wi["e_meas"][I] for I in iters])
    ax.plot(sr, sr / e16, color=ORANGE, marker="o", ms=4, lw=1.5, label="R-WMMSE, 16 bits (courbe = itérations)")
    ax.plot(sr, sr / em, color=LTORANGE, marker="o", ms=3, lw=1.0, ls="--", mfc="white",
            label=f"R-WMMSE, bits mesurés ({wi['bits']} b)")
    for I in (1, 5, 30, 100, 300):
        if I in wi["sr"]:
            ax.annotate(f"{I} it.", (wi["sr"][I], wi["sr"][I] / wi["e16"][I]), fontsize=6.5, color=ORANGE,
                        xytext=(-2, -11), textcoords="offset points", ha="right")
    cl16 = load("stecath", "classical_energy.json" if site_key == "stecath" else "classical_energy_ericsson.json")
    rzf = cl16["methods"]["RZF"]
    ax.plot([rzf["sr"]], [rzf["sr"] / rzf["energy_uJ_16b"]], color=AQUA, marker="^", ms=8, ls="none",
            label="RZF, 16 bits")
    if site_key == "stecath":
        cfgs = [("stecath_2c", "2 couches"), ("stecath_4c_h32", "4 couches"), ("stecath_8c", "8 couches")]
    else:
        cfgs = [("ericsson_2c", "2 couches"), ("ericsson_4c", "4 couches")]
    pts = [(aud["ours"][k]["sr_quant_20k"], aud["ours"][k]["E_corrige_uJ_[b+1, b+1+noncomptes]"][0], lab)
           for k, lab in cfgs]
    if site_key == "ericsson":  # 8 couches : energie ~0,19 uJ (b+1), cf. FINDINGS phase 19
        pts.append((38.48, 0.19, "8 couches"))
    ax.plot([p[0] for p in pts], [p[0] / p[1] for p in pts], color=BLUE, marker="o", ms=8, mfc="white", mew=1.8,
            lw=1.2, label="notre précodeur (ART, b+1 bits)")
    for r, e, lab in pts:
        ax.annotate(lab, (r, r / e), fontsize=7, color=BLUE, xytext=(-6, -13), textcoords="offset points",
                    ha="right")
        annotate_ratio(ax, r, e, iters, sr, e16)
    ax.set_title(f"({'a' if site_key == 'stecath' else 'b'}) {site_label} — M=64, K=4, CSI parfait", color=INK,
                 fontsize=10)


def panel_massive(ax):
    m = load("stecath", "energy_massive.json")
    eg = m["energie_uJ"]
    known = {I: eg[f"Gram_{I}"] for I in (5, 10, 30, 100, 300)}
    slope = (known[300] - known[100]) / 200.0
    e_of = lambda I: known.get(I, known[300] + (I - 300) * slope)  # noqa: E731
    ours_e = eg["notre_precodeur_8b+1"]
    for snr, alpha in (("20", 1.0), ("30", 0.45)):
        long = m["wmmse_gram_long"][snr]
        iters = sorted(int(i) for i in long)
        sr = np.array([long[str(I)] for I in iters])
        e = np.array([e_of(I) for I in iters])
        ax.plot(sr, sr / e, color=ORANGE, lw=1.5, alpha=alpha, label="R-WMMSE, 16 bits" if snr == "20" else None)
        for I, r, ee in zip(iters, sr, e):
            ax.plot([r], [r / ee], marker="o", ms=4, color=ORANGE, alpha=alpha, mfc="white" if I > 300 else ORANGE)
            if I in (5, 300, 2000):
                ax.annotate(f"{I} it.", (r, r / ee), fontsize=6.5, color=ORANGE, alpha=alpha, xytext=(-2, -11),
                            textcoords="offset points", ha="right")
        rz = m["rates"][snr]["RZF"]
        ax.plot([rz], [rz / eg["RZF"]], color=AQUA, marker="^", ms=8, ls="none", alpha=alpha,
                label="RZF, 16 bits" if snr == "20" else None)
        r_o = m["notre_precodeur"]["sr"][snr]
        ax.plot([r_o], [r_o / ours_e], color=BLUE, marker="o", ms=8, mfc="white", mew=1.8, ls="none", alpha=alpha,
                label="notre précodeur (8 bits supposés)" if snr == "20" else None)
        annotate_ratio(ax, r_o, ours_e, iters, sr, e, dy=6)
        ax.annotate(f"{snr} dB", (rz, rz / eg["RZF"]), fontsize=7, color=MUTED, xytext=(6, -3),
                    textcoords="offset points")
    ax.set_title("(c) Massif — M=64, K=8, UMi, CSI parfait, 20 et 30 dB", color=INK, fontsize=10)
    ax.text(0.02, 0.03, "marqueurs creux : énergie extrapolée (coût affine en itérations)", transform=ax.transAxes,
            fontsize=6.3, color=MUTED)


def panel_m8k4(ax, pilot="pilote10", snr_idx=1):
    v = load("phase19", "v0_quant.json")
    e16 = v["energie_classiques_par_SC_uJ"]["16 bits"]
    lm = e16["I=0"]["LMMSE"]
    e_cl = {name: lm + e16[f"I={I}"]["WMMSE_gram"] for name, I in
            (("LMMSE + RZF", 0), ("LMMSE + WMMSE robuste 10 it.", 10), ("LMMSE + WMMSE robuste 100 it.", 100))}
    ev0 = v["energie_v0"]["tout quantifie"]["b+1"]["v0_par_SC_uJ_snr>20" if snr_idx == 1 else "v0_par_SC_uJ_snr<=20"]
    LAB_OFF = {"umi": (0, -15), "stecath": (-4, -15), "decarie": (0, 9), "ericsson": (8, -15)}
    reached = False
    for site in ("umi", "stecath", "decarie", "ericsson"):
        d = v["debit_bps_Hz_[20dB,30dB]"][site][pilot]
        names = list(e_cl)
        r_cl = np.array([d[n][snr_idx] for n in names])
        e = np.array([e_cl[n] for n in names])
        col = SITE_COL[site]
        ax.plot(r_cl, r_cl / e, color=col, lw=1.0, ls="--", marker="s", ms=4, mfc="white")
        r0 = d["v0 tout quantifie"][snr_idx]
        ax.plot([r0], [r0 / ev0], color=col, marker="o", ms=8, mew=1.8, mfc="white", ls="none")
        ax.annotate(SITE_LAB[site], (r0, r0 / ev0), fontsize=7.5, color=col, xytext=LAB_OFF[site],
                    textcoords="offset points", ha="center")
        reached |= e_at_rate([10, 100], r_cl[1:], e[1:], r0) is not None
    if not reached:
        ax.text(0.98, 0.03, "LMMSE + WMMSE 100 it. n'atteint notre débit sur aucun jeu", transform=ax.transAxes,
                fontsize=7.5, color=BLUE, ha="right", fontweight="bold")
    ax.plot([], [], color=MUTED, ls="--", marker="s", mfc="white", label="LMMSE + RZF → WMMSE 10 → 100 it. (16 bits)")
    ax.plot([], [], color=MUTED, marker="o", mfc="white", ls="none", label="v0 quantifiée (encodeur compris)")
    ax.set_title(f"(d) M=8, K=4, depuis les pilotes — {pilot[-2:]} dB pilote, {[20, 30][snr_idx]} dB",
                 color=INK, fontsize=10)


def main():
    style(plt)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2))
    panel_k4(axes[0, 0], "stecath", "St-Catherine")
    panel_k4(axes[0, 1], "ericsson", "Ericsson")
    panel_massive(axes[1, 0])
    panel_m8k4(axes[1, 1])
    for ax in axes.flat:
        ax.set_yscale("log")
        ax.set_xlabel("débit somme atteint (bps/Hz)")
        ax.set_ylabel("EE = débit / énergie ((bps/Hz)/µJ)")
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, which="both", color=GRID, lw=0.5)
    fig.suptitle("Efficacité énergétique de calcul en fonction du débit — comparer à débit égal (verticale) ; "
                 "×n = EE de notre point / EE de WMMSE au même débit", color=INK, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "fig9_efficacite_energetique")


if __name__ == "__main__":
    main()
