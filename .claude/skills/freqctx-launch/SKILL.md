---
name: freqctx-launch
description: Lancer et suivre un entraînement ou une évaluation freqctx (experiments/*.py en TensorFlow/Sionna, torch_port/*.py en PyTorch) sur les serveurs GPU du labo srvgrm12 et srvgrm08 — choix du serveur, du GPU (nvidia-smi) et de l'env conda (tf-gpu, freqctx, bitadapt), nohup python -u, file de commandes sur un GPU, logs dans freqctx_logs/, estimation de durée puis notification à la fin. À utiliser dès que l'utilisateur demande de lancer, relancer, enchaîner, mettre en file ou suivre un run, un entraînement, une éval, un script de phase (« lance phase20 », « relance l'éval sur srvgrm08 », « fais tourner art_v0 avec lam 1 », « enchaîne train puis eval », « où en est le run ? »), même sans nommer le serveur ni l'env.
---

# Lancer une expérience freqctx

Un run freqctx part en arrière-plan sur un serveur GPU, écrit un log lisible depuis les deux serveurs, et
l'utilisateur veut savoir vite combien de temps il durera puis être prévenu à la fin. Les scripts fournis
font la partie mécanique ; ton travail est de bien choisir le nom, le serveur, le GPU, et de vérifier les
entrées et sorties du script là où il tourne.

Scripts (dans `scripts/` de ce skill, à appeler avec `bash` : le shell local est tcsh) :

| Script | Rôle |
|---|---|
| `launch.sh` | file de commandes sur un GPU : env conda + fix libstdc++ + `TF_FORCE_GPU_ALLOW_GROWTH` + `nohup python -u`, ssh si serveur distant, journal avec code de sortie par commande ; `--dry-run` pour voir sans lancer |
| `wait_run.sh <nom>` | attend la fin de la file (détecte aussi un process tué), affiche le journal et la fin utile des commandes en échec (ou de la dernière) ; code 0 si tout a réussi |
| `logview.sh <log> [n]` | dernières lignes d'un log sans le bruit TensorFlow/CUDA |
| `eta.py <log> --total N` | durée restante d'après les lignes `{'step': …, 'time_s': …}` |

Racine du code : `/users/sala/Documents/test_projet/Trans/freq/Sionna/freqctx`. Même convention que
`scripts/run20.sh` (qui reste utilisable) : une commande = `"<module> <args>"`, lancée en `python -u -m`.

## Logs

Tous dans `/users/sala/Documents/test_projet/freqctx_logs/` : disque `/users` partagé, donc lisible depuis
srvgrm12 comme srvgrm08, et hors dépôt.

- `<nom>.log` : journal de la file (hôte, GPU, env, commit, pid, début/fin de chaque commande avec son code,
  marqueur final) ;
- `<nom>_<i>.log` : sortie complète de la i-ème commande — c'est là qu'on lit la progression.

Nom : préfixe de phase + ce qui distingue le run, court, sans espace : `p20_m8k4_pairL4`,
`p19_refine_s1_30k`, `v0q_prec_lam0.5`. `launch.sh` refuse d'écraser des logs du même nom : pour une relance,
change le nom (`_r2`) plutôt que `--force`, sauf si l'utilisateur veut remplacer.

## 1. Lire le script avant de lancer

Ouvre l'en-tête (docstring) et l'argparse. On y trouve le nombre de pas par défaut, l'option `--quick`, et
surtout les **chemins d'entrée et de sortie** (résultats JSON, poids ; parfois via une variable
d'environnement comme `FREQCTX_W20`). Trois vérifications évitent les pertes réelles :

- **Run déjà en cours** : d'autres sessions lancent aussi des files (souvent la nuit). Avant de lancer,
  cherche le même module et les mêmes arguments sur les deux serveurs (`ps -u sala -o pid,etime,args | grep
  <module>`, et `ssh srvgrm08 "bash -c '…'"`) et dans les journaux récents de `freqctx_logs/`. S'il tourne
  déjà, le relancer écraserait ses sorties : dis-le, donne son état et propose de le suivre.

- **Sorties fixes déjà présentes** : beaucoup de scripts écrivent toujours au même chemin, quel que soit
  `--steps`. Si un poids ou un JSON de ce nom existe déjà (dans `results/`, `freqctx_weights_backup/` ou
  `/export/tmp/sala/freqctx/weights/` du serveur cible), c'est souvent un résultat retenu : signale-le et
  propose une sauvegarde (`cp … _60k_ref.weights.h5`) avant de lancer. Ne l'écrase pas en silence.
- **Entrées sur le bon disque** : `/export/tmp` est **local** à chaque serveur. Pour un run sur srvgrm08 (ou
  lisant des poids entraînés sur l'autre machine), vérifie que les poids et données lus existent là-bas :
  `ssh srvgrm08 "bash -c 'ls /export/tmp/sala/freqctx/weights/phase13'"`.

Script jamais lancé en entier ou fraîchement modifié : propose d'abord `--quick` s'il existe (quelques
minutes) ; ça évite de perdre une heure sur une faute de frappe.

## 2. Choisir serveur, env et GPU

| | srvgrm12 | srvgrm08 |
|---|---|---|
| GPU | 3 × L40S 46 Go, ~4× plus rapide | 4 × P100 16 Go |
| env TF (`--env tf`) | `tf-gpu` (miniconda) | `freqctx` (anaconda3) ; son `tf-gpu` (TF 2.13) n'est pas équivalent |
| env PyTorch (`--env torch`) | `bitadapt` | `bitadapt` |
| à savoir | serveur par défaut ; les jobs de `rubiales` appartiennent à l'utilisateur, le partage est accepté | TA-RB (Conv1D) ne tourne pas (cuDNN « No algorithm worked ») |

- **Env** : `--env torch` pour un script PyTorch pur (`import torch`, pas de tensorflow), en pratique
  `torch_port/art_*.py`, `fixedpoint_*.py`. Tout le reste, y compris `torch_port/export_*.py` (Keras), est `tf`.
- **GPU** : `launch.sh` affiche `nvidia-smi` et, avec `--gpu auto`, prend le moins chargé. Regarde le tableau
  et juge : un GPU libre d'abord ; plusieurs évaluations légères peuvent partager un GPU ; deux entraînements
  lourds sur le même GPU, non. `ps -o user,args -p <pids>` dit à qui sont les jobs : si ce sont ceux de
  l'utilisateur (autre session), dis-le. Si tout est saturé, dis-le et propose d'attendre ou de partager :
  c'est son choix.

## 3. Lancer

```bash
bash <skill>/scripts/launch.sh --server srvgrm12 --gpu auto --env tf --name p20_m8k4_pairL4 \
     "experiments.phase20_family_train --arch pair --layers 4"
```

Plusieurs commandes dépendantes (entraînement puis évaluation, ou un balayage léger) : mets-les dans la
même file (vérifie l'argparse de chaque script : le nom du modèle produit par l'entraînement, par ex. `name_of()`,
est souvent ce que l'évaluation attend), elles s'enchaînent sur le même GPU et la file continue après un échec (le code final le dit) :

```bash
bash <skill>/scripts/launch.sh --gpu 1 --name p20_pairL4_tr_ev \
     "experiments.phase20_family_train --arch pair --layers 4" \
     "experiments.phase20_family_eval m8k4_pair_L4"
```

Entraînements lourds indépendants : une file par GPU, en parallèle. Le script affiche hôte, GPU, env, pid,
journal et logs ; `--dry-run` montre tout cela sans rien lancer.

## 4. Suivre

1. **Démarrage** (1 à 3 min après ; pas de `sleep` au premier plan, fais autre chose ou attends le prochain
   tour) : `bash logview.sh <freqctx_logs>/<nom>_1.log 15`. Erreur d'import, OOM, fichier absent → la
   commande est morte : montre l'erreur et corrige avant toute chose.
2. **Durée** : dès que deux lignes de progression existent, `python3 eta.py <nom>_<i>.log --total <pas>` (pas
   totaux = `--steps` passé ou défaut de l'argparse). Un run précédent du même script (JSON avec `time_s`,
   ancien log) donne une première fourchette en attendant. Pour une file, additionne les commandes.
   Donne à l'utilisateur **une ligne** : serveur/GPU, durée estimée, heure de fin approximative.
3. **Fin** : lance `bash wait_run.sh <nom>` avec `run_in_background: true` ; tu es réveillé quand il sort.
   Il lit le journal sur `/users`, donc aucune session ssh ne reste ouverte. Pas de points intermédiaires :
   l'utilisateur a demandé une estimation puis une notification. S'il demande « où en est le run ? »,
   réponds avec `logview.sh` + `eta.py`, en une ou deux lignes.

## 5. Compte rendu de fin

Court, affirmatif, chiffres en tableau :

- statut par commande (codes du journal ; process tué → dis-le et montre les dernières lignes) ;
- durée réelle (horodatages du journal) ;
- chiffres clés lus dans le JSON de résultats (débit, ratio à WMMSE/RZF, BER… selon le script), comparés à la
  référence que le script ou l'utilisateur cite ;
- chemins : JSON, logs, poids (avec le serveur où ils sont s'ils sont sur `/export/tmp`).

Ensuite, propose sans le faire d'office : reporter le résultat (FINDINGS.md, page d'architecture, doc
théorique) s'il est validé, et commiter le JSON.

## Pièges connus

- Sans `python -u` le log reste vide pendant des dizaines de minutes : `launch.sh` le met toujours.
- Le shell distant de srvgrm08 est tcsh : toute commande ssh à la main passe par `bash -c '…'`.
- `import sionna` échoue sans le fix `LD_LIBRARY_PATH` (GLIBCXX_3.4.29) : `launch.sh` le fait.
- Résultats comparés entre serveurs : env `freqctx` sur srvgrm08, `tf-gpu` sur srvgrm12 (équivalence vérifiée
  par `tests.test_env_repro`), jamais le `tf-gpu` de srvgrm08.
