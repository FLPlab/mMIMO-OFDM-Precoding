# Plan des expériences (mis à jour le 7 déc. 2026, après la relecture neutre)

Liste de tâches par priorité, sans calendrier : on en fait le plus possible avant la rencontre du 15 déc., priorité 1 d'abord.
Sources : notes du 25 nov. et du 1er déc. (lues de façon critique), `FINDINGS.md` phases 0 à 19, relecture neutre du 7 déc.

## 1. Fil conducteur

La partie précodage fournit des variantes du précodeur (profondeur, forme libre ou structurée, 2e passe, granularité en fréquence) avec leur débit dans la chaîne réaliste, quantifiées. La partie FPGA donne le coût de chaque variante pour produire les poids d'un slot dans le délai T. Chaque scénario a sa charge et son objectif ; la meilleure implantation est lue sur le front de Pareto débit / ressources. RZF et WMMSE passent par le même outil.

Nouveauté revendiquée : la combinaison encodeur appris depuis des SRS standard + précodeur sans inversion à 3-9 bits + implantation bit à bit et exploration sous délai 5G, face aux classiques implantés par le même outil. Les briques (R-WMMSE, forme de Björnson, Newton–Schulz, domaine des retards) sont connues.

## 2. Cadre adopté

| Sujet | Décision |
|---|---|
| Bruit à l'entraînement | toujours (chaîne Sionna, ou modèle d'erreur pour le précodeur seul) ; CSI parfait = référence seulement |
| SNR descendant | 0 à 25 dB dans la plage d'entraînement, 30 dB avec plafond EVM (~29 dB) |
| SNR pilote | défini par RE après le gain du peigne ; évaluation −5 à 25 dB |
| Vieillissement | 0 à 20 ms (période SRS réelle de 10 à 40 ms avec beaucoup d'utilisateurs), 3 et 30 km/h |
| Calcul des poids | **à chaque slot** (le groupe d'utilisateurs change) ; l'encodeur tourne par utilisateur et par SRS |
| Délai T | 0,5 ms, justifié par le motif TDD `DDDSU` ; sensibilité 0,15 / 0,25 / 1 ms |
| Granularité de W | paramètre : par PRG (2 ou 4 RB, conforme 5G), interpolé entre ancres (pas adaptatif), par SC |
| Débit | calculé avec une estimation DMRS côté téléphone (A15), pas avec un canal effectif supposé connu |
| Bande | algorithme à 20 MHz ; 100 MHz = 5 blocs de 20 MHz pour l'encodeur |
| Configurations | 8T8R K = 4 ; 64T64R (4 × 8 × 2) K = 8, coût aussi en K = 16 |
| Hypothèses déclarées | une cellule ; un flux par utilisateur ; SRS pleine bande |
| Ordonnanceur | dans la couche MAC, hors du budget T matériel ; seul son effet sur le débit est mesuré |
| Borne | « oracle-covariance » (ancien génie) ; meilleure borne = WMMSE à départs multiples |

## 3. Granularité en fréquence et estimation côté téléphone

Le téléphone estime son canal effectif H(f)·W(f) sur les DMRS précodés ; la 5G l'autorise à supposer W constant dans un PRG. Ce qui le gêne, ce sont les sauts de W : un W lisse donne un canal effectif lisse, que l'interpolateur DMRS suit comme il suit H(f).

| Régime | Rôle |
|---|---|
| W constant par PRG (2 et 4 RB) | conforme 5G, pour toutes les méthodes |
| W par SC, tel quel | effet des sauts de phase |
| W par SC, phase alignée d'une SC à l'autre | effet de la seule continuité de phase |
| W interpolé entre ancres, pas adaptatif | proposition : lisse, moins de calcul |

## 4. Scénarios

| Scénario | Configuration | Bande | Cellules | Contrainte | Objectif |
|---|---|---|---|---|---|
| Petite cellule, embarqué | 8T8R, K = 4 | 20-40 MHz | 1 | latence ≤ T ; budget de ressources (part d'un RFSoC ou d'un Versal, cible réelle des radios) | maximiser le débit |
| Macro massif | 64T64R, K = 8 (16) | 100 MHz | 1 | latence ≤ T | maximiser le débit |
| Cloud-RAN | K = 4 ou 8 | 100 MHz | N | latence ≤ T ; débit de chaque cellule ≥ meilleure chaîne classique ; entrées/sorties comprises | maximiser les cellules par carte |

Pas de seuil fixe : chaque scénario lit son point sur le front de Pareto des implantations qui tiennent T.

## 5. Charge et métriques FPGA

Poids par slot = groupes d'utilisateurs × unités de fréquence (PRG, ancres ou SC). Encodeur = utilisateurs × coût de l'encodeur, une fois par SRS.

| Unités de fréquence par groupe | 20 MHz (51 RB) | 100 MHz (273 RB) |
|---|---|---|
| PRG 4 RB | 13 | 69 |
| PRG 2 RB | 26 | 137 |
| Ancres, s = 3 | 204 | 1 092 |
| Par SC | 612 | 3 276 |

| Métrique | Définition |
|---|---|
| Latence par slot | canal disponible → derniers poids ; ≤ T |
| Débit de traitement | ≥ une bande (tous les groupes) par slot |
| Ressources | LUT, DSP, BRAM (% U280 ; % RFSoC / Versal au prorata) |
| Énergie | dynamique + statique au prorata de la surface ; fourchette SAIF / sans vecteurs ; Vivado et modèle de Moons jamais mélangés |
| Entrées/sorties | octets par slot (canal en entrée, C ou W par PRG en sortie) contre le lien disponible |

Au PRG de 2 RB et K = 4, le délai n'est pas contraignant (replié : ~60 µs pour 100 MHz) : le régime difficile est K = 8-16, plusieurs groupes par slot, et le Cloud-RAN.

## 6. Tâches — Précodage

### Priorité 1

| # | Tâche | Base | Coût |
|---|---|---|---|
| P1 | Banc unifié : toutes les méthodes sur les mêmes tirages ; références ajoutées : **RZF + allocation de puissance**, WMMSE à départs multiples ; CDF du débit par utilisateur et 5e percentile ; IC 95 % | `phase19_bootstrap.py`, `phase19_genie_gap.py` | ½ jour |
| P2 | Forme structurée dans la chaîne (T20, T10) | `phase19_v2_umi_only_train.py` + `models/structured_precoder.py` | 2 × 1 h GPU |
| P3 | Profondeur 2, 4, 8 couches dans la chaîne | idem | 3 × 1 h GPU |
| P4 | ART sur chaque variante : débit quantifié dans la chaîne, bits par couche | `torch_port/art_v0.py` | ~1 h par variante |
| P5 | Massif 64T64R K = 8 depuis les pilotes, libre et structurée | `phase13_massive_pilots.py` | 3 h GPU |
| P6 | Granularité + estimation DMRS côté téléphone (4 régimes, toutes les méthodes) | nouveau, sur P1 | 1 jour |
| P7 | Bogue de la 2e passe réentraînée (normalisation qui peut toucher toute la chaîne) ; plafond ½ jour | `phase19_pilot_refine_train.py` | ½ jour |

### Priorité 2

| # | Tâche | Coût |
|---|---|---|
| P8 | Vieillissement 0-20 ms, 3 et 30 km/h → bps/Hz perdus par slot de latence | 2 h |
| P9 | Ordonnanceur (sélection semi-orthogonale, par groupe de RB) : effet sur le débit | 1 jour |
| P10 | 3 graines du modèle retenu | 3 h GPU |
| P11 | Débit pondéré (poids d'équité en entrée) | 1-2 nuits GPU |
| P12 | Références sans inversion : TPE (Neumann) ; WMMSE déplié (Pellaco et al.) | 1 jour |
| P13 | Bilan de liaison 3GPP → régime radio de chaque scénario | 1 jour |

### Priorité 3 (après le 15)

Nouveaux jeux en zero-shot (DeepMIMO O1 et Boston5G à 3,5 GHz, Sionna RT) ; modèles d'erreur i à iv (annexe) ; encodeur à convolution ; 12 couches ; massif réentraîné à 100 MHz ; confirmation de la convention d'angles des sites du labo avec Jérôme.

## 7. Tâches — FPGA

### Priorité 1

| # | Tâche | Coût |
|---|---|---|
| F1 | Générateur : latence par slot, tranche par instance, granularité en paramètre | ½ jour |
| F2 | Précodeur de la chaîne OFDM (K = 4, entraîné avec bruit, ART), 2 couches replié, routé : premier vrai point de la figure centrale | 1-2 nuits srvgrm07 |
| F3 | Encodeur fréquentiel : coût analytique, puis estimation HLS (FFT + attention sur 306 retards) | 1-2 jours |
| F4 | Classiques en front : RZF et R-WMMSE en replié et pipeliné × instances (au moins 2 points chacun) | 1 jour + synthèses |
| F5 | Modèle paramétrable : régime de granularité, K, bande, cellules, T → implantation de coût minimal ; entrées/sorties | 1 jour |
| F6 | Coût analytique en K = 8 et 16 | ½ jour |

### Priorité 2

| # | Tâche | Coût |
|---|---|---|
| F7 | 4 couches replié routé ; stream et 8 couches en estimation de synthèse, étiquetée | 2 nuits |
| F8 | Précision par couche : 8 bits uniformes contre ART mixte | 1 nuit |
| F9 | Puissance : fourchette SAIF / sans vecteurs, statique au prorata | en fond |
| F10 | Générateur en K = 8 (64 paires) | 1-2 jours |
| F11 | Tableau face aux implantations publiées (LuMaMi ; IIT Madras, 64 × 8 en 500 µs) ; % RFSoC / Versal | ½ jour |

### Priorité 3 (après le 15)

Forme structurée en HLS (si retenue) ; 8 couches routé ; mesure sur carte (pcflp01, occupée par allaire, ou programme AMD HACC).

## 8. À montrer le 15 déc.

| Livrable | Tâches |
|---|---|
| Une page de cadre corrigé : poids par slot, encodeur par SRS, T justifié, granularité, charge pour chaque régime | §2-5 |
| Débit vs SNR et vs SNR pilote, nouvelles références, IC 95 %, CDF par utilisateur | P1 |
| Décision libre / structurée, profondeur | P2, P3, P4 |
| Effet de la granularité avec estimation DMRS | P6 |
| Massif depuis les pilotes + coût en K = 8 et 16 | P5, F6 |
| Figure centrale : débit vs ressources, premiers points réels (nous 2 couches, RZF, R-WMMSE) | F2, F4, F5 |
| Coût de l'encodeur et budget d'entrées/sorties | F3, F5 |

## 9. Décisions ouvertes

| Décision | Tranchée par |
|---|---|
| Régime de granularité principal (PRG ou interpolé) | P6 |
| Forme libre ou structurée | P2, P3, P4 |
| Profondeur par scénario | P3, P4, F5 |
| K du massif (8 ou 16) | F6, P5 |
| Revue visée (TCAS-I ou TMLCN proposées) ; exigences de François | rencontre du 15 |

## 10. Moyens de calcul

| Machine | Usage |
|---|---|
| srvgrm12 (3 × L40S) | entraînements, ART, évaluations lourdes |
| srvgrm08 (4 × P100, 88 cœurs) | évaluations, génération de données |
| srvgrm07 (Vitis HLS + Vivado) | synthèses et routages, une grosse synthèse à la fois : goulot du plan |
| Alliance (Rorqual, Nibi, Fir, Trillium) | en réserve, pas nécessaire |
