# Point d'avancement — rencontre du 1er décembre 2026 (brouillon)

Suite de la réunion du 25 novembre. Débits en bps/Hz, M = 8 antennes et K = 4 utilisateurs sauf mention contraire.
Détails et chiffres complets : `FINDINGS.md`, phases 14 à 19.

## 1. Zero-shot sur les sites du labo (entraîné sur 3GPP seulement)
- Jusqu'à 20 dB, le précodeur est au niveau de WMMSE convergé (300 it.) sur St-Catherine, Décarie et Ericsson, sans aucune donnée de site.
- L'écart au fort SNR est expliqué : ce n'est pas un problème de site mais une limite de précision du réseau (l'interférence résiduelle plafonne vers −45 dB, quel que soit le canal).
- Il est corrigé par une **deuxième passe** : un petit transformer qui reçoit le canal effectif de la première solution (ce que chaque utilisateur recevrait) et la corrige. Activée seulement au-delà de 20 dB.
- Résultat, CSI parfait, 30 dB : St-Catherine 33,7 (WMMSE 33,6), Décarie 35,3 (35,0), Ericsson 35,9, et 36,1 en répétant la passe (36,2). Intervalles de confiance : au niveau de WMMSE convergé (au-dessus seulement à Décarie, de façon significative).
- Entraîner sur UMi seul ou sur le mélange 3GPP ne change rien sur les sites (précodeur seul comme chaîne complète) : ce qui compte est la variété des situations couvertes, pas le nom du scénario. (Figures : `fig2_zeroshot_fortSNR`, `fig3_plancher`, `fig7_wmmse_iterations`.)

## 2. Fine-tuning (complet, LoRA)
- Peu utile : +0,03 à +0,3 bps/Hz avec 400 à 4 000 canaux du site, même en n'adaptant que la deuxième passe.
- Cohérent avec le diagnostic : l'écart ne vient pas du site. **Le zero-shot suffit.**

## 3. CSI imparfait (erreur synthétique à l'entraînement, vrai estimateur au déploiement)
- Précodeur seul + estimateur LMMSE : au niveau de WMMSE robuste ou au-dessus sur UMi et sur les 3 sites jusqu'à un pilote de 10 dB ; avec un bon pilote (20 dB), 0,1 à 0,4 en dessous.
- **Chaîne complète depuis les pilotes** (encodeur fréquentiel + précodeur + deuxième passe), pilote 20 dB, 30 dB : St-Catherine 31,9 contre 30,7 (meilleure chaîne classique), Décarie 33,5 contre 32,3, Ericsson 35,0 contre 34,7. À pilote 0 dB, Ericsson : 30,6 contre 27,5. Écart significatif (bootstrap) dans 17 cas sur 18 (seule exception : Ericsson, pilote 20 dB, 20 dB). (Figures : `fig1_pilotes_sites`, `fig6_lancer_de_rayons`.)
- Avec un très bon pilote, l'écart résiduel du précodeur seul (0,1 à 0,4) vient de la limite de précision qui réapparaît quand l'estimation devient précise ; la deuxième passe le réduit à ~0,1, et la chaîne complète reste devant.

## 4. BER avec modulation
- Modulation adaptative par flux (BER cible 10⁻³, non codé), chaîne complète depuis les pilotes, UMi + 3 sites : **meilleur débit transmis partout**. Pilote 10 dB, 30 dB : Ericsson 24,2 contre 22,2 (Wiener + WMMSE), 18,3 (LMMSE + WMMSE robuste) et 14,9 (LMMSE + RZF). (Figure : `fig8_ber`.)

## 5. Complexité et énergie face à RZF (et WMMSE)
- **Correction par rapport au 25 novembre** : la forme de WMMSE comptée alors n'était pas la meilleure. La meilleure implémentation publiée, R-WMMSE (Zhao et al., IEEE TSP 2023 : itération sur une matrice K×K), donne le même précodeur pour bien moins de calcul. RZF et WMMSE tiennent en 12-15 bits en virgule fixe (vérifié).
- Un audit des calculs a corrigé une erreur de notre côté (bits comptés b au lieu de b + 1).
- **Face à RZF** : il coûte 3 à 5 fois moins en calcul, mais perd 7 bps/Hz à St-Catherine et 5 à Ericsson. **Battre RZF en complexité n'est pas atteignable** ; notre gain est en débit.
- **Face à R-WMMSE** (énergie de calcul, débit égal) : 1,4 à 2 fois moins cher sur le canal difficile (St-Catherine), à égalité sur le canal facile (Ericsson).
- **Massif (M = 64, K = 8)** : WMMSE converge très lentement ; il faut ~2 000 itérations de R-WMMSE pour égaler notre débit à 20 dB, et il ne l'atteint jamais à 30 dB. À débit égal, notre précodeur (non encore quantifié, 8 bits supposés) est ~18 fois moins cher que R-WMMSE. Plus il y a d'utilisateurs et plus le canal est difficile, plus notre avantage grandit.
- Face à WMMSE compté comme dans la littérature classique (une inversion M×M par itération) : 40 à 1 600 fois moins cher. (Figure : `fig4_energie`.)
- **À l'échelle du système**, si le précodeur est recalculé une fois par créneau, son énergie devient négligeable devant la puissance émise dès quelques watts : l'efficacité énergétique est dominée par le débit.
- Notre avantage vient de la tolérance à la quantification (3 à 9 bits contre 13 à 15), pas d'un nombre d'opérations plus faible.
- Pour réduire le calcul : calculer moins de sous-porteuses selon l'étalement des retards et le SNR (÷ 1,3 en CSI parfait ; dans la vraie chaîne depuis les pilotes, la règle recalée divise encore le calcul par ~2 pour < 0,25 % de perte). Ce levier vaut aussi pour les méthodes classiques. Réduire la largeur du réseau fait perdre le zero-shot. (Figure : `fig5_pas_adaptatif`.)

## 6. FPGA
- Précodeur 2 couches quantifié (St-Catherine, coût FPGA intégré à ART : poids 2-3 bits sans DSP), Vitis HLS 2022.2, Alveo U280.
- Architecture repliée (S = 8), **validée jusqu'au placement-routage** : 292 MHz réels, 64 k LUT (5 % de la carte), 422 DSP, cosimulation RTL bit à bit réussie. Une instance traite un tiers de bande 5G (1 092 sous-porteuses par créneau de 0,5 ms) ; de l'ordre de 15 instances par carte.
- **Comparaison équitable : RZF et WMMSE (forme R-WMMSE) implantés avec le même outil** (virgule flottante par bloc 13 bits, sans division, cosimulation, routage, puissance mesurée par activité de simulation). Énergie par précodeur :
  - RZF : 0,59 µJ, mais 17,0 bps/Hz ;
  - WMMSE 5 it. : 1,12 µJ, 21,6 bps/Hz ;
  - WMMSE 30-35 it. (notre débit) : 3,8-4,4 µJ ;
  - **notre précodeur : 1,92 µJ, 24,6 bps/Hz** → à débit égal, **~2× moins d'énergie que WMMSE**, 2,5-2,9× plus rapide par instance. RZF reste ~3× moins cher, avec 7,6 bps/Hz de moins. Confirme le modèle d'énergie.
- Optimisation : quantifier les activations à la sortie de la couche qui les produit (et non à l'entrée de la suivante) donne un résultat bit à bit identique avec 14 % de LUT et 7 % de puissance en moins.
- La cosimulation a révélé deux bogues de synthèse (lecture de tables, profondeur de FIFO), corrigés dans le générateur.
- Version déroulée/pipelinée : cosimulation réussie, 64 sous-porteuses en 1 127 cycles (7,5× plus rapide que la version repliée) ; placement-routage en cours. Version 8 couches : synthèse en cours (limitée par la mémoire du serveur).

## Limites et ce qui manque (à dire nous-mêmes)
- « Entraînement plus général » : aucun changement d'entraînement (UMa seul, mélange 3GPP, données à fort SINR) ne comble l'écart au fort SNR ; c'est la deuxième passe (architecture) qui le fait.
- Battre RZF en complexité : non atteint ; la comparaison d'énergie du 25 novembre est corrigée (forme R-WMMSE, bits b + 1).
- Le FPGA porte sur le précodeur seul, 2 couches (St-Catherine) ; la v0 n'est pas en matériel. Elle est maintenant quantifiée (ART, encodeur compris) : 0,15-0,18 µJ par sous-porteuse, perte de 0,1-0,5 bps/Hz à 20 dB (jusqu'à 1,2 à 30 dB), toujours devant les chaînes classiques sauf à très bon pilote et 20 dB.
- Une seule graine pour la base (la deuxième passe : 2 graines, écart ≤ 0,05) ; intervalles de confiance calculés pour les affirmations principales.
- Convention d'angles des sites du labo (MIMO GenEE) à confirmer avec Jerome.
- Ericsson à 40 dB en CSI parfait : encore sous WMMSE convergé.

## Résultat nouveau
En OFDM, la « décision » du précodeur (qui reçoit quelle puissance) varie très lentement en fréquence, alors que « l'exécution » (annuler l'interférence avec le canal local) doit être refaite à chaque sous-porteuse.

## Suite proposée
- FPGA sur l'architecture retenue ; quantification de l'encodeur.
- Contrainte de puissance par antenne.
- Contrôle de débit par utilisateur (suite d'Emery et al.).
