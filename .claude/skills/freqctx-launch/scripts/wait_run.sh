#!/bin/bash
# Attend la fin d'une file lancee par launch.sh : marqueur "[launch] fin ... code=N" dans le journal
# <nom>.log (sur /users, lisible depuis les deux serveurs). Toutes les 5 periodes, verifie que le process
# vit encore (ssh si la file tourne sur l'autre serveur) pour detecter une file tuee sans marqueur.
# usage : wait_run.sh <nom ou chemin du journal> [periode_s=60]   -> code 0 si toutes les commandes ont reussi
LOGS=/users/sala/Documents/test_projet/freqctx_logs
case $1 in */*) qlog=$1;; *.log) qlog=$LOGS/$1;; *) qlog=$LOGS/$1.log;; esac
period=${2:-60}
dir=$(dirname "$(readlink -f "$0")")
# juste apres un lancement sur l'autre serveur, NFS peut mettre quelques secondes a montrer le journal
for _ in $(seq 60); do grep -q '^\[launch\] pid=' "$qlog" 2>/dev/null && break; sleep 2; done
grep -q '^\[launch\] pid=' "$qlog" 2>/dev/null || { echo "[wait] journal introuvable ou sans en-tete : $qlog"; exit 2; }
host=$(sed -n 's/^\[launch\] debut .* host=\([^ ]*\) .*/\1/p' "$qlog" | head -1)
pid=$(sed -n 's/^\[launch\] pid=//p' "$qlog" | head -1)
alive() {
  if [ "$host" = "$(hostname -s)" ]; then kill -0 "$pid" 2>/dev/null
  else ssh -o BatchMode=yes "$host" "bash -c 'kill -0 $pid'" 2>/dev/null; fi
}
last_cmd_log() { ls -t "${qlog%.log}"_[0-9]*.log 2>/dev/null | head -1; }
n=0
while ! grep -q '^\[launch\] fin' "$qlog"; do
  sleep "$period"; n=$((n + 1))
  if [ $((n % 5)) -eq 0 ] && ! alive && ! grep -q '^\[launch\] fin' "$qlog"; then
    echo "[wait] process $pid absent sur $host sans marqueur de fin (tue ou machine redemarree ?)"
    cat "$qlog"; l=$(last_cmd_log); [ -n "$l" ] && { echo "--- $l"; bash "$dir/logview.sh" "$l" 30; }
    exit 1
  fi
done
cat "$qlog"
# fin utile de chaque commande en echec, sinon de la derniere
failed=$(sed -n 's/^\[launch\] .* fin \([0-9]*\) code=[1-9][0-9]*$/\1/p' "$qlog")
for i in ${failed:-$(sed -n 's/^\[launch\] .* fin \([0-9]*\) code=.*$/\1/p' "$qlog" | tail -1)}; do
  echo "--- ${qlog%.log}_$i.log"; bash "$dir/logview.sh" "${qlog%.log}_$i.log" 20
done
[ "$(sed -n 's/^\[launch\] fin .* code=\([0-9]*\)$/\1/p' "$qlog" | tail -1)" = 0 ]
