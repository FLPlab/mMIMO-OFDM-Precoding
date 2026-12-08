# Plan des expériences (mis à jour le 7 déc. 2026, pour la rencontre du 15 déc.)

But : quoi lancer, dans quel ordre, quoi présenter à François le 15 déc. Le plan de l'article viendra ensuite.
Sources : notes du 25 nov. et du 1er déc. (lues de façon critique), `FINDINGS.md` phases 0 à 19.

## 1. Fil conducteur

La partie précodage fournit des variantes du précodeur (profondeur, forme libre ou structurée, 2e passe, pas fréquentiel) avec leur débit dans la chaîne réaliste, quantifiées. La partie FPGA donne le coût de chaque variante pour traiter une bande complète dans le délai T. Chaque scénario fixe une charge et une exigence de débit ; la meilleure implantation est celle qui remplit les deux avec le moins de ressources. Les classiques (RZF, WMMSE) passent par le même outil.

## 2. Décisions de cadre

| Sujet | Décision |
|---|---|
| Bruit à l'entraînement | **toujours** : chaîne Sionna (pilotes, SNR pilote U(0, 20), SNR de données U(0, 25)) ; modèle d'erreur synthétique pour le précodeur seul ; CSI parfait seulement comme borne et pour les diagnostics |
| SNR descendant | 0 à 30 dB, plafond EVM ajouté comme bruit (~29 dB) |
| SNR pilote | évaluation −5 à 25 dB (hors plage d'entraînement pour la sensibilité) |
| Vieillissement | 0 à 5 ms, 3 et 30 km/h |
| Délai T | 0,5 ms (un slot à 30 kHz) = hypothèse déclarée ; sensibilité 0,25 et 1 ms |
| Période SRS P | 5 ms : W calculé une fois par SRS |
| Bande | algorithme à 20 MHz (612 SC) ; la bande (20, 40, 100 MHz) est un paramètre de charge côté FPGA |
| MIMO classique | M8K4 (8T8R, 1 × 4 × 2) |
| MIMO massif | M64K8, panneau 4 × 8 × 2 (64T64R) |
| Hypothèses déclarées | une cellule ; utilisateurs à une antenne |
| Allocation | ordonnanceur classique (sélection semi-orthogonale, par groupe de RB) devant le précodeur ; non appris ; son temps compte dans T |

## 3. Scénarios : chacun a son propre objectif

Tous partagent la contrainte de latence (W de toute la bande en moins de T). L'objectif, lui, change :

| Scénario | Régime radio | Charge | Contrainte | Objectif |
|---|---|---|---|---|
| Petite cellule, embarqué | SNR élevé, bon pilote | 20 MHz, 1 cellule | latence ≤ T ; budget de ressources fixé (petite part de carte ou petit FPGA) | **maximiser le débit** dans ce budget |
| Macro massif | SNR moyen, pilote variable | 100 MHz, 1 cellule, K = 8 | latence ≤ T | **maximiser le débit** (l'efficacité spectrale est ce qui se vend), à ressources raisonnables |
| Cloud-RAN | mélange de cellules | 100 MHz, N cellules | latence ≤ T ; débit de chaque cellule ≥ une référence (meilleure chaîne classique) | **maximiser le nombre de cellules** par carte |

Pas de seuil fixe (« 95 % ») : le seuil serait arbitraire. On trace le **front de Pareto** débit / ressources des implantations qui tiennent T, et chaque scénario y lit son point selon son objectif. Quand un seuil est nécessaire (Cloud-RAN), il est relatif à une référence qui a un sens (débit de la meilleure chaîne classique, ou de WMMSE convergé), avec une sensibilité.

## 4. Métriques FPGA

L'unité de traitement est **une bande complète par SRS** (plus de « lot de 64 SC »).

| Métrique | Définition |
|---|---|
| Latence par bande | H de toute la bande → dernier W ; ≈ profondeur + ⌈N_SC / (s · N_inst)⌉ · cycles par SC ; doit être ≤ T (encodeur et allocation compris) |
| Ressources | LUT, DSP, BRAM (% de la U280) |
| Énergie par bande | énergie pour tous les W d'un SRS |
| Capacité | cellules servies par carte, avec T, P et SRS décalés ou non |

Le nombre de SC par appel (`--nsc`) devient la tranche de bande par instance (N_SC / N_inst).

Premier calcul avec les chiffres existants (précodeur 2 couches, K = 4, s = 1 ; « est. » = estimation de synthèse) :

| Méthode (débit St-Catherine) | Temps par SC | 20 MHz (612 SC) | 100 MHz (3 276 SC) |
|---|---|---|---|
| Notre replié S = 8 (24,6) | 0,45 µs | 1 instance, 277 µs, 5 % LUT | 4 instances, 370 µs, ~20 % LUT |
| Notre stream (24,6) | 0,06 µs (est.) | 1 instance, 36 µs, ~21 % LUT (est.) | 1 instance, 190 µs (est.) |
| RZF (17,0) | 0,43 µs | 1 instance, 266 µs, 5 % LUT | 3 instances, 474 µs, ~15 % LUT |
| WMMSE 30 it. (24,4) | 1,10 µs | 1 instance : 673 µs, hors délai ; 2 instances, 337 µs | 8 instances, 450 µs, ~59 % LUT |

## 5. CSI imparfait : H + E (secondaire, réponse à François)

E = Ĥ − H est connu exactement dans Sionna : E = (A·P − I)·H + A·n (biais d'interpolation + bruit filtré), plus le vieillissement H(t + τ) = ρH(t) + √(1 − ρ²)Δ, ρ = J₀(2π f_D τ).

| Modèle | Forme |
|---|---|
| i. Gaussien i.i.d. (synthétique actuel) | E ~ CN(0, s²·P_k·I), s² en dB ~ U(−25, −5) |
| ii. Gauss-Markov | Ĥ = ρH + √(1 − ρ²)E |
| iii. Gaussien filtré | bruit passé dans l'interpolation (corrélé en fréquence) |
| iv. Chaîne Sionna réelle | pilotes + LS + encodeur |

## 6. Partie A — Précodage

| # | Question | Protocole | Base | Coût | Priorité |
|---|---|---|---|---|---|
| A1 | Banc unifié | toutes les méthodes sur les mêmes tirages (v0, v2, LMMSE + RZF, RZF robuste, LMMSE + WMMSE robuste, Wiener + WMMSE, génie) ; 3GPP + sites ; SNR 0-30 ; pilote −5 à 25 ; plafond EVM ; bootstrap | `phase19_bootstrap.py`, `phase19_genie_gap.py` | 3 h | 1 |
| A2 | Forme structurée dans la chaîne | encodeur + tête (λ, p) + Newton–Schulz T20 et T10, de bout en bout | `phase19_v2_umi_only_train.py` + `models/structured_precoder.py` | 2 × 1 h | 1 |
| A3 | Profondeur | forme libre 2, 4, 8, 12 couches dans la chaîne | `phase19_v2_umi_only_train.py` | 4 × 1 h | 1 |
| A4 | Variantes quantifiées | ART sur chaque variante (A2, A3, ± 2e passe) → débit quantifié dans la chaîne + bits par couche | `torch_port/art_v0.py` | ~1 h par variante | 1 (pont vers le FPGA) |
| A5 | Vieillissement | 0-5 ms par 0,5 ms, 3 et 30 km/h → bps/Hz perdus par slot de latence | `phase8_robust.py` | 2 h | 2 |
| A6 | Massif | M64K8, panneau 4 × 8 × 2, libre et structurée, depuis les pilotes | `phase13_massive_pilots.py` | 3 h | 2 |
| A7 | Ordonnanceur | SUS (4 parmi 16 candidats), allocation par groupe de RB ; allocation de puissance implicite du précodeur | A1 | 1 jour | 2 |
| A8 | Nouveaux jeux, zero-shot | DeepMIMO O1 et Boston5G à 3,5 GHz ; une scène Sionna RT (sélectivité en fréquence) | `phase13_deepmimo.py` | 1-2 jours | 2 |
| A9 | Graines | 3 graines du modèle retenu | idem | 3 h | 2 |
| A10 | Améliorations | bogue de la 2e passe réentraînée ; encodeur à convolution dans v2 | `phase19_pilot_refine_train.py`, `phase12_mix.py` | 2 h | 3 |
| A11 | Modèles d'erreur | caractériser E ; entraîner sur i, ii, iii, évaluer sur iv | `phase14_csi.py`, `phase15_lab_csi.py` | 4 h | 3 |
| A12 | Débit pondéré (option) | poids d'équité par utilisateur en entrée | v2 | 1-2 nuits | option |
| A13 | Bilan de liaison (option) | puissance BS, bruit, contrôle de puissance SRS → CDF du débit, 5e percentile | A1 | 1 jour | option |
| A14 | Massif 100 MHz (option) | encodeur réentraîné à 3 276 SC | A6 | ½ jour | après le 15 |

## 7. Partie B — FPGA

| # | Question | Coût | Dépend de | Priorité |
|---|---|---|---|---|
| B1 | Générateur en mode « bande » : `--nsc` = tranche par instance, latence par bande dans les rapports | ½ jour | — | 1 |
| B2 | Précodeur de la chaîne OFDM (K = 4, entraîné avec bruit, ART), 2 / 4 / 8 couches, replié et stream | 2-3 jours de synthèse | A4 | 1 |
| B3 | Router le stream 2 couches et le 8 couches replié existants | 1-2 nuits | — | 1 |
| B4 | Coût de l'encodeur (FFT + attention sur 306 retards), analytique d'abord | ½ jour | — | 1 |
| B5 | Précision par couche : 8 bits uniformes contre ART mixte | 1 nuit | — | 2 |
| B6 | RZF et WMMSE en mode bande (instances nécessaires pour tenir T) | ½ jour | — | 1 |
| B7 | Modèle paramétrable des scénarios (charge + exigence X %) → implantation de coût minimal, courbes | 1 jour | A3, A4, B2-B6 | 1 |
| B8 | Puissance Vivado + SAIF des variantes routées | en fond | B2, B3 | 2 |
| B9 | Coût du K = 8 (analytique) | ½ jour | — | 2 |
| B10 | Forme structurée en HLS (Newton–Schulz 13-17 bits) | 1-2 jours | si A2 la retient | 2 |
| B11 | Mesure de puissance sur carte (pcflp01, occupée par allaire ; ou programme AMD HACC) | — | accord de François | après le 15 |

## 8. Figures et tableaux pour le 15

| # | Contenu | Données |
|---|---|---|
| **Figure centrale** | débit (chaîne réaliste, quantifié) vs ressources FPGA, pour les implantations qui tiennent T ; une par scénario ; nous 2/4/8 couches (replié, stream), RZF, WMMSE à I itérations | A3, A4, B2, B6, B7 |
| P1 | débit vs SNR descendant, M8K4 et massif, génie en pointillé | A1, A6 |
| P2 | débit vs SNR pilote (−5 à 25), zone hors entraînement grisée | A1 |
| P3 | débit vs âge du canal, délai de chaque implantation marqué | A5, B7 |
| P4 | zero-shot : sites du labo, O1, Boston, Sionna RT, en % du génie | A8 + existant |
| P5 | effet de l'ordonnanceur | A7 |
| P6 | débit vs calcul : profondeur, libre contre structurée | A2, A3 |
| F1 | latence par bande vs ressources (replié, stream, instances) | B2, B3, B6 |
| F2 | bits par couche, mixte contre uniforme | A4, B5 |
| T1 | scénarios : charge, exigence, implantation retenue, ressources, latence, énergie par bande, cellules par carte | B7 |
| T2 | débits principaux, IC 95 % | A1, A9 |

## 9. Moyens de calcul

| Machine | Ressources | Usage |
|---|---|---|
| srvgrm12 | 3 × L40S (GPU 0 partagé : 11 Go occupés), env. `tf-gpu` et `bitadapt` | tous les entraînements, ART, évaluations lourdes |
| srvgrm08 | 4 × P100 (4× plus lent ; convolutions de TA-RB impossibles), 88 cœurs, 251 Go | évaluations, génération de données (DeepMIMO, Sionna RT) |
| srvgrm07 | 24 cœurs, 31 Go, Vitis HLS + Vivado | synthèses, placement-routage (limité par la mémoire : une grosse synthèse à la fois) |
| pcflp01 | U280 | mesure sur carte, après le 15 |
| Alliance de recherche numérique (Rorqual, Nibi, Fir, Trillium) | grappes externes | **pas nécessaire** : un entraînement prend 30-60 min sur une L40S, le plan tient sur srvgrm12 + srvgrm08 en ~4 jours. En réserve pour A14 (massif 100 MHz) ou une génération Sionna RT lourde. |

## 10. Calendrier

| | srvgrm12 GPU 0 | GPU 1 | GPU 2 | srvgrm08 | srvgrm07 |
|---|---|---|---|---|---|
| lun. 7, nuit | A6 libre | A2 (T20, T10) | A3 (2, 4 couches) | préparation A8 (O1, Boston 3,5 GHz) | B3 |
| mar. 8 | A1 | A3 (12 couches), A5 | A7 | A11 | B1, B4, B6, B9 |
| mar. 8, nuit | A6 structurée | A9 (graines de v0) | A10 | A8 (évaluations) | B5 |
| mer. 9 | A4 (ART des variantes) | A4 | A8 Sionna RT | évaluations complémentaires | B2 (synthèses) |
| jeu. 10 | **décision** : libre / structurée, profondeur par scénario ; A9 sur la variante retenue | | | | B2, B10 si besoin, B8 |
| ven. 11 – lun. 14 | B7, figure centrale, figures P1-P6, F1-F2, T1-T2, support | | | | |

## 11. Points de décision

| Quand | Décision | Sur la base de |
|---|---|---|
| jeu. 10 | libre, structurée ou les deux | A2, A3, A4 dans le cadre réaliste |
| jeu. 10 | profondeur par scénario | A3, A4, B7 |
| 15 déc. | T, exigence X %, massif, carte U280, revue visée | discussion avec François |

## 12. Tri du dépôt (avant de lancer)

1. Supprimer les 18 scripts et modèles « code non gardé » (snr40, anchor, angle_delay, feedback, iter, distill, refine_err) et leurs ~45 résultats ; chiffres dans FINDINGS.
2. Supprimer les 66 logs et les JSON `_quick` / `_train` intermédiaires.
3. `.gitignore` : résidus LaTeX, `hls_work/`, `*.pyc`.
4. Committer `results/presentation/2026-12-01/`, `phase19_refine_seed1*`, `docs/PLAN_EXPERIENCES.md`, `docs/PLAN_ARTICLE.md`.
5. Retirer `experiments/phase18_ft_refine.py`.
6. Créer `paper/` (`figs/` un script par figure, `data/` JSON figés, `figures/`, `draft/`).
