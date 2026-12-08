#!/bin/bash
# Lance en arriere-plan (nohup, python -u) une file de commandes freqctx sur un GPU de srvgrm12 ou srvgrm08,
# les commandes s'enchainant dans l'ordre (meme convention que scripts/run20.sh).
#
# usage : launch.sh --name <nom> [--server srvgrm12|srvgrm08] [--gpu N|auto] [--env tf|torch]
#                   [--force] [--dry-run] "<module> <args>" ["<module> <args>" ...]
#
#   --name    nom de la file, prefixe de phase compris (ex. p20_m8k4_pairL4)
#   --server  serveur cible (defaut : la machine courante) ; si distant, relance ce script par ssh
#   --gpu     indice CUDA, ou auto = GPU le moins charge (memoire + utilisation) d'apres nvidia-smi
#   --env     tf (TensorFlow/Sionna, defaut) ou torch (torch_port/ en PyTorch pur, env bitadapt)
#   --force   ecrase des logs existants du meme nom
#   --dry-run affiche serveur, GPU, env, commandes et logs sans rien lancer
#
# Logs dans /users/sala/Documents/test_projet/freqctx_logs/ (partage entre serveurs, hors depot) :
#   <nom>.log      journal de la file : lignes "[launch] ..." (debut, hote, GPU, env, commit, pid), une ligne
#                  par commande (debut / fin avec code), et le marqueur final "[launch] fin ... code=<N>"
#                  (N = 0 si toutes les commandes ont reussi) sur lequel s'appuie wait_run.sh ;
#   <nom>_<i>.log  sortie complete de la i-eme commande.
# La file continue apres une commande en echec (comme run20.sh) ; le code final le signale.
ROOT=/users/sala/Documents/test_projet/Trans/freq/Sionna/freqctx
LOGS=/users/sala/Documents/test_projet/freqctx_logs
SELF=$(readlink -f "$0")
here=$(hostname -s)
server=$here; gpu=auto; name=""; env=tf; force=0; dry=0
while [ $# -gt 0 ]; do
  case $1 in
    --server) server=$2; shift 2;;
    --gpu) gpu=$2; shift 2;;
    --name) name=$2; shift 2;;
    --env) env=$2; shift 2;;
    --force) force=1; shift;;
    --dry-run) dry=1; shift;;
    --) shift; break;;
    -*) echo "option inconnue : $1" >&2; exit 2;;
    *) break;;
  esac
done
[ $# -gt 0 ] || { echo "aucune commande \"<module> <args>\"" >&2; exit 2; }
case $name in ''|*/*|*' '*) echo "--name requis, sans / ni espace (ex. p20_m8k4_pairL4)" >&2; exit 2;; esac

# Serveur distant : on relance ce meme script par ssh (home /users partage). Le shell distant est tcsh,
# d'ou les arguments entre apostrophes et le passage explicite par bash.
if [ "$server" != "$here" ]; then
  opts=(--server "$server" --gpu "$gpu" --name "$name" --env "$env")
  [ $force = 1 ] && opts+=(--force)
  [ $dry = 1 ] && opts+=(--dry-run)
  q=""
  for a in "$SELF" "${opts[@]}" -- "$@"; do
    case $a in *\'*) echo "apostrophe interdite dans les arguments" >&2; exit 2;; esac
    q="$q '$a'"
  done
  exec ssh -o BatchMode=yes "$server" "bash$q"
fi

case $here:$env in
  srvgrm12:tf)    CONDA=/export/tmp/sala/miniconda;  E=tf-gpu;;
  srvgrm12:torch) CONDA=/export/tmp/sala/miniconda;  E=bitadapt;;
  srvgrm08:tf)    CONDA=/export/tmp/sala/anaconda3;  E=freqctx;;   # PAS tf-gpu (TF 2.13, non equivalent)
  srvgrm08:torch) CONDA=/export/tmp/sala/anaconda3;  E=bitadapt;;
  *) echo "hote/env non prevu : $here / $env" >&2; exit 2;;
esac

echo "GPU sur $here (indice, memoire utilisee MiB, memoire totale MiB, utilisation %) :"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits
if [ "$gpu" = auto ]; then
  gpu=$(nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits \
        | awk -F', *' '{print $1, $2/$3 + $4/100}' | sort -k2,2g | head -1 | cut -d' ' -f1)
fi

cd "$ROOT" || exit 1
qlog=$LOGS/$name.log
if [ $force = 0 ] && ls "$qlog" "$LOGS/${name}"_[0-9]*.log >/dev/null 2>&1; then
  echo "des logs existent deja pour $name dans $LOGS (choisir un autre nom ou --force)" >&2; exit 3
fi
commit=$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- . 2>/dev/null || echo -dirty)

if [ $dry = 1 ]; then
  echo "[dry-run] hote=$here gpu=$gpu env=$E commit=$commit"
  echo "[dry-run] journal $qlog"
  i=0; for c in "$@"; do i=$((i + 1))
    echo "[dry-run] $i : TF_FORCE_GPU_ALLOW_GROWTH=true CUDA_VISIBLE_DEVICES=$gpu python -u -m $c > $LOGS/${name}_$i.log"
  done
  exit 0
fi

source "$CONDA/bin/activate" "$E"
export LD_LIBRARY_PATH=$CONDA/envs/$E/lib:$LD_LIBRARY_PATH   # fix GLIBCXX_3.4.29 (libstdc++ de l'env)
mkdir -p "$LOGS"
{
  echo "[launch] debut $(date '+%F %T') host=$here gpu=$gpu env=$E commit=$commit"
  i=0; for c in "$@"; do i=$((i + 1)); echo "[launch] cmd $i : python -u -m $c -> $LOGS/${name}_$i.log"; done
} > "$qlog"
export TF_FORCE_GPU_ALLOW_GROWTH=true CUDA_VISIBLE_DEVICES=$gpu
nohup bash -c '
  L=$1; n=$2; shift 2; i=0; bad=0
  for c in "$@"; do
    i=$((i + 1))
    echo "[launch] $(date "+%F %T") debut $i : $c"
    python -u -m $c > "$L/${n}_$i.log" 2>&1 < /dev/null; r=$?
    echo "[launch] $(date "+%F %T") fin $i code=$r"
    [ $r = 0 ] || bad=$r
  done
  echo "[launch] fin $(date "+%F %T") code=$bad"' _ "$LOGS" "$name" "$@" >> "$qlog" 2>&1 < /dev/null &
pid=$!
echo "[launch] pid=$pid" >> "$qlog"
echo "lance : hote=$here gpu=$gpu env=$E pid=$pid ($# commande(s))"
echo "journal : $qlog"
i=0; for c in "$@"; do i=$((i + 1)); echo "log $i : $LOGS/${name}_$i.log"; done
