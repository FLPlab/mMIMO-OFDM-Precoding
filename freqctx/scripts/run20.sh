#!/bin/bash
# Phase 20 : enchaine des commandes python sur un GPU, en arriere-plan, sortie non tamponnee.
# usage : scripts/run20.sh <gpu> <nom_file> "<module> <args>" ["<module> <args>" ...]
# chaque commande ecrit son log dans /users/sala/Documents/test_projet/freqctx_logs/p20_<nom_file>_<i>.log (partage)
cd /users/sala/Documents/test_projet/Trans/freq/Sionna/freqctx
if [ -d /export/tmp/sala/anaconda3/envs/freqctx ]; then
  source /export/tmp/sala/anaconda3/bin/activate freqctx; LIB=/export/tmp/sala/anaconda3/envs/freqctx/lib
else
  source /export/tmp/sala/miniconda/bin/activate tf-gpu; LIB=/export/tmp/sala/miniconda/envs/tf-gpu/lib
fi
export LD_LIBRARY_PATH=$LIB:$LD_LIBRARY_PATH
gpu=$1; q=$2; shift 2
L=/users/sala/Documents/test_projet/freqctx_logs
mkdir -p $L
i=0
for cmd in "$@"; do
  i=$((i+1))
  log=$L/p20_${q}_${i}.log
  echo "[$(date '+%F %T')] GPU $gpu : python -u -m $cmd -> $log"
  TF_FORCE_GPU_ALLOW_GROWTH=true CUDA_VISIBLE_DEVICES=$gpu python -u -m $cmd > $log 2>&1 < /dev/null
  echo "[$(date '+%F %T')] fin ($?) : $cmd"
done
