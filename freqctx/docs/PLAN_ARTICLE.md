# Plan de l'article et des expériences (7 déc. 2026)

Source : réunions François du 25 nov. et du 1er déc. (`docs/notes/note_2026-12-01.pdf`), `FINDINGS.md` phases 0 à 19.
Brouillon rapide visé : week-end du 12-13 déc. Rencontre suivante : 15 déc., 10 h.

## 1. Message de l'article

Un précodeur appris, sans inversion, calculé à partir des pilotes SRS montants, tient le délai de calcul imposé par la trame TDD 5G avec moins de ressources FPGA que WMMSE, et l'architecture matérielle optimale dépend du scénario (embarqué, massif, Cloud-RAN).

Article unique : algorithme + implémentation. Le délai 5G justifie à la fois le transformer (aucune division, facile à pipeliner) et l'étude des architectures.

## 2. Cadre réaliste (fixé)

| Grandeur | Plage | Justification |
|---|---|---|
| SNR descendant | 0 à 30 dB | l'EVM de l'émetteur (TS 38.104 : 3,5 % en 256-QAM) plafonne le SNR effectif vers 29 dB |
| SNR pilote (SRS) | 0 à 20 dB | entraînement U(0, 20), évaluation 0 / 5 / 10 / 15 / 20 |
| Âge du canal | 0 à 5 ms | période TDD / SRS de 5 ms + délai de calcul |
| Vitesse | 3 et 30 km/h | piétons, véhicules lents |
| Délai de calcul T | 1 slot = 0,5 ms à 30 kHz (référence), paramètre | SRS reçu → poids W de toute la bande prêts |
| Configurations | M8K4 (MIMO classique, 20 MHz, 612 SC) ; M64K8 (massif) | coût du précodeur en K², quasi indépendant de M |

Le CSI parfait n'apparaît que comme borne (courbe « génie » en pointillé).

## 3. Les trois façons dont le CSI est imparfait

| Modèle | Définition | Rôle dans l'article |
|---|---|---|
| **Chaîne Sionna** (principal) | pilotes SRS en peigne, bruit au SNR pilote, LS, puis encodeur appris (ou interpolation LMMSE / Wiener pour les références) ; l'erreur E n'est pas modélisée, elle sort de la chaîne physique | tous les résultats principaux |
| **Erreur synthétique** (phase 14) | ĥ_k = h_k + e_k, e_k ~ CN(0, s²·P_k·I_M), s² en dB ~ U(−25, −5), même s² pour tous les utilisateurs d'un tirage, i.i.d. sur antennes et sous-porteuses | « modèle d'erreur générique » demandé par François : entraîner sur E synthétique, déployer sur la vraie chaîne |
| **Vieillissement** | évolution temporelle Sionna, délai entre sondage et données | relie latence et débit |

Correspondance utile : l'erreur du LS vaut environ −17 dB à pilote 10 dB et −23 dB à pilote 20 dB (phase 0). La plage synthétique [−25, −5] dB couvre donc à peu près les pilotes 0 à 20 dB. On peut tracer les deux modèles sur un même axe : l'erreur quadratique normalisée du CSI.

Limite connue de l'erreur synthétique : la vraie erreur est corrélée en fréquence (interpolation) et dans l'espace (covariance), et ce qui compte pour le précodage est l'erreur de direction. D'où l'écart mesuré : l'entraînement synthétique gagne à pilote faible (+0,75 à 0 dB, interpolation linéaire) et perd 0,2 à 0,3 à pilote 20 dB. La variante « + variance en entrée » ne se transfère pas aux sites (variance calculée avec la mauvaise covariance).

## 4. Forme libre contre forme structurée

| | Forme libre (v0) | Forme structurée (λ, p + Newton–Schulz) |
|---|---|---|
| MAC/SC (M8K4) | 717 k (+ 363 k pour la 2e passe au-delà de 20 dB) | 193 k ; ≈ 19 k avec (λ, p) interpolés tous les 24 SC |
| CSI parfait, ≤ 20 dB | = WMMSE 300 | = WMMSE 300 |
| CSI parfait, 30 dB | plancher à −45 dB de fuite, corrigé par la 2e passe | au-dessus de WMMSE 300 |
| CSI estimé (précodeur seul, pilote 20 dB, 30 dB, Ericsson) | 32,89 (33,24 avec 2e passe) | 33,11 |
| Bits | 3 à 9 | Newton–Schulz : 13 à 17 |
| Dans la chaîne depuis les pilotes | v0, résultats complets | **pas encore testée** |

Dans le cadre réaliste (≤ 30 dB, pilote ≤ 20 dB), la fuite due à l'estimation (−17 à −30 dB) domine le plancher de la forme libre (−45 dB). L'avantage en débit de la forme structurée, visible surtout à 30-40 dB en CSI parfait, s'y réduit. Son avantage en calcul reste entier.

### Cas qui sortent du cadre de la forme structurée

La forme C = (ΛG + σ²I)⁻¹P^½ est optimale (Björnson 2014) pour tout point de Pareto sous quatre hypothèses : précodage linéaire, CSI parfait, contrainte de puissance totale, un flux par utilisateur à une antenne.

| Hypothèse cassée | Cas concret | Testable ici |
|---|---|---|
| CSI parfait | erreur corrélée : le précodeur robuste optimal fait intervenir des covariances d'erreur M×M, hors de la forme K×K en Ĝ | oui, c'est notre régime principal (E2) |
| Puissance totale | **contrainte de puissance par antenne** (un ampli par antenne en massif) | oui, une ligne dans la normalisation, réentraînement |
| Précodage linéaire | DAC faible résolution, non-linéarité d'ampli | non (hors sujet) |
| Un flux par utilisateur | utilisateurs à plusieurs antennes | non |

Les débits cibles par utilisateur (contrôle de débit, piste d'Emery) restent dans la forme : ils changent (λ, p), pas la structure.

### La forme libre est-elle améliorable ?

| Levier | Résultat | Verdict |
|---|---|---|
| Profondeur 12 couches | comble 1/3 à 1/2 de l'écart au fort SNR ; 16 ≈ 12 | sature |
| Largeur réduite (d 8 ou 12) | perd 0,2 à 0,9 en zero-shot sur les sites | la largeur sert la généralisation |
| 2e passe (voit son erreur) | plancher −9 dB, au niveau de WMMSE 300 | retenue |
| Retour d'erreur appris de zéro, bloc partagé, distillation | tous en dessous de la base | écartés |
| Pas fréquentiel adaptatif | calcul ÷ 2 dans la chaîne réelle, < 0,25 % de perte | retenu |
| Encodeur à convolution | meilleur que la base v2 sur Boston et les sites | à reconsidérer |
| 2e passe réentraînée sur la chaîne v2 | moins bonne que son point de départ : incohérence probable | bogue à chercher |

Dans le cadre réaliste, le débit de la forme libre est déjà au niveau de WMMSE robuste. Ce qu'il reste à gagner, c'est le coût, donc l'intérêt pour le FPGA.

## 5. Ce qui existe, ce qui manque

| Bloc | Existe | Manque |
|---|---|---|
| Chaîne depuis les pilotes, M8K4 | v0 > meilleure chaîne classique, significatif dans 17 cas sur 18 (bootstrap) | tableau unifié sur la plage réaliste |
| Débit vs SNR pilote | phase 8 et 19 (pilote 0 / 10 / 20) | courbe fine à SNR descendant fixé |
| Erreur synthétique vs chaîne réelle | phase 14-15 (précodeur seul) | figure sur un axe commun |
| Vieillissement | 0 / 2,5 / 5 ms, une vitesse | courbe 0-5 ms, 3 et 30 km/h, marqueurs de latence |
| Zero-shot | 3 sites du labo, Boston5G 28 GHz | Boston5G 3,5 GHz (même bande que nous) |
| Massif | chaîne depuis les pilotes à puissances égales ; énergie (18× sous R-WMMSE à débit égal) | base v2 / v0 en massif depuis les pilotes |
| Forme structurée | CSI parfait, précodeur seul | dans la chaîne depuis les pilotes |
| Profondeur 2-4-8 | L4 en CSI parfait (phase 6), 2 couches en ART | balayage dans la chaîne, débit et coût |
| Quantification | v0 complète en ART (0,15 µJ/SC) | — |
| FPGA | fold 2 couches routé (300 MHz, 1,92 µJ) ; RZF et R-WMMSE routés ; stream en cosimulation ; 8 couches synthétisé | router le stream et le 8 couches ; tableau par scénario ; encodeur non implanté |
| Puissance | Vivado + activité SAIF | mesure sur carte (U280 : machine à trouver) |

Incohérence à régler : l'énergie et le FPGA portent sur le précodeur seul (M64K4, St-Catherine, mono-porteuse), alors que les débits portent sur la chaîne OFDM M8K4. L'article doit implanter ce qu'il évalue, ou le dire.

## 6. Expériences, par ordre de priorité

| # | Expérience | Type | Coût | Débloque |
|---|---|---|---|---|
| E1 | Banc unifié : toutes les méthodes sur les mêmes tirages, plage réaliste, M8K4 | évaluation | 1 jour | figures 3, 4, tableau 2 |
| E2 | Encodeur + tête structurée (λ, p + NS), entraînés de bout en bout depuis les pilotes | entraînement | 1 nuit GPU | choix libre / structurée / les deux |
| E3 | Balayage 2-4-8 couches (libre) et T10 / T20 (structurée) dans la chaîne | entraînement ×4 | 2 nuits GPU | figure 8, choix par scénario |
| E4 | Erreur synthétique vs chaîne réelle sur l'axe d'erreur du CSI | évaluation | ½ jour | figure 5 |
| E5 | Vieillissement 0-5 ms, 3 et 30 km/h | évaluation | ½ jour | figure 6 |
| E6 | Base v2 / v0 en massif M64K8 depuis les pilotes | entraînement | 1 nuit GPU | massif dans les figures 3 et 8 |
| E7 | Router le stream et le 8 couches replié ; tableau par scénario | FPGA | machine, en fond | figure 9, tableau 3 |
| E8 | Boston5G 3,5 GHz en zero-shot | évaluation | ½ jour | figure 7 |
| E9 | Contrainte de puissance par antenne (cas hors forme structurée) | entraînement | 1 nuit GPU | facultatif |
| E10 | Mesure de puissance sur carte U280 | matériel | dépend du labo | figure 10 |

## 7. Figures et tableaux

| # | Contenu | Données |
|---|---|---|
| F1 | Chronologie TDD : SRS → calcul → slots descendants ; délai T et âge du canal | schéma |
| F2 | Architecture : encodeur fréquentiel + transformer par paires (+ 2e passe, + tête structurée) | schéma |
| F3 | Débit vs SNR descendant (0-30), pilote 10 dB, M8K4 et massif, toutes les méthodes + génie | E1, E6 |
| F4 | Débit vs SNR pilote (0-20) à SNR descendant 20 dB | E1 |
| F5 | Débit vs erreur du CSI : entraînement synthétique contre chaîne réelle | E4 |
| F6 | Débit vs âge du canal, avec le délai de chaque architecture marqué | E5, E7 |
| F7 | Zero-shot : sites du labo + Boston5G, en % du génie | existant + E8 |
| F8 | Débit vs MAC/SC : libre 2-4-8, structurée, 2e passe, pas adaptatif, WMMSE selon les itérations, RZF | E3 |
| F9 | FPGA : latence vs ressources (repliée, déroulée, instances), zone de chaque scénario | E7 |
| F10 | Énergie par précodeur vs débit (modèle ART et Vivado) | existant + E7 |
| T1 | Scénarios : charge (SC × cellules / T), objectif, architecture retenue | cadre + E7 |
| T2 | Débits principaux avec IC 95 % | E1 |
| T3 | Implantation FPGA : LUT, DSP, Fmax, latence, énergie, bande servie | E7 |

## 8. Calendrier jusqu'au 15 déc.

| Jour | Travail |
|---|---|
| lun. 7 – mar. 8 | tri du dépôt ; lancer E2 et E3 (nuits GPU) ; écrire E1 |
| mer. 9 | E1, E4, E5 ; lancer E6 |
| jeu. 10 | décision libre / structurée / les deux ; figures F3-F6 ; E7 en fond |
| ven. 11 | F8, T1 ; plan rédigé section par section |
| sam. 12 – dim. 13 | brouillon rapide de l'article |
| lun. 14 | relecture, figures finales pour François |

## 9. Tri du dépôt (proposé, pas encore appliqué)

État : 597 fichiers suivis, 129 non suivis dans `freqctx/`, aucun fichier suivi modifié.

| Action | Fichiers | Remarque |
|---|---|---|
| **Supprimer** (pistes écartées, « code non gardé ») | 18 scripts et modèles : `phase15_snr40*`, `phase16_anchor*`, `phase16_angle_delay` + `models/angle_delay.py`, `phase16_feedback*` + `models/feedback_precoder.py`, `phase16_iter*` + `models/iter_precoder.py`, `phase18_distill*`, `phase18_refine_err*` ; ~45 résultats associés | non suivis : suppression définitive, chiffres déjà dans FINDINGS |
| **Supprimer** (logs et intermédiaires) | 66 `.log` (361 Ko), JSON `_quick` et `_train` des phases 14 à 19 | les JSON finaux sont déjà suivis |
| **Ignorer** | résidus LaTeX (16), `hls_work/`, `*.pyc` | ajout au `.gitignore` |
| **Committer** | `results/presentation/2026-12-01/` (figures, POINT.md, notes LaTeX en PDF), `phase19_refine_seed1*.py` (résultat retenu) | aujourd'hui non suivis |
| **À trancher** | `experiments/phase18_ft_refine.py` (suivi, piste écartée) | retirer ou garder |

Organisation pour l'article : nouveau dossier `paper/`, un script par figure (`paper/figs/fN_*.py`) qui lit des JSON figés (`paper/data/`), sortie dans `paper/figures/`. Les dossiers `results/phaseN/` restent le journal ; le brouillon LaTeX va dans `paper/draft/`.
