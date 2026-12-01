#!/bin/bash
# Synthese HLS (et simulation C) d'un projet classical_* sur srvgrm07 : bash synth.sh <variante>
# Copie le projet NFS sur le disque local, csim + csynth, recopie les rapports dans le NFS.
V="$1"
NFS=/users/sala/Documents/test_projet/hls_work/$V
LOC=/export/tmp/sala/hls_work/$V
rm -rf "$LOC"; mkdir -p "$LOC"
cp "$NFS"/*.h "$NFS"/*.cpp "$NFS"/*.tcl "$LOC"/
cd "$LOC" || exit 1
export XILINXD_LICENSE_FILE="2100@srvgrm07.grm.polymtl.ca:6062@cadpass.grm.polymtl.ca"
source /CMC/tools/xilinx/Vitis_2022.2/Vitis_HLS/2022.2/settings64.sh
date > synth.log
vitis_hls -f run_synth.tcl >> synth.log 2>&1
date >> synth.log
cp synth.log "$NFS"/synth.log
R=classical_prj/solution1/syn/report
cp $R/*_csynth.rpt "$NFS"/ 2>/dev/null
cp $R/csynth.rpt "$NFS"/csynth.rpt 2>/dev/null
echo "fin $V" >> "$NFS"/synth.log
