#!/bin/bash
# Apres synthese (srvgrm07) : bash postsyn.sh <variante> <impl|cosim> [periode Vivado ns]
# impl : export_design -flow impl (Vivado hors contexte, phys_opt) ; cosim : cosim_design verilog.
V="$1"; J="$2"; CK="$3"
[ -n "$CK" ] && J="${J}_${CK/./}"
SRC=/export/tmp/sala/hls_work/$V
LOC=/export/tmp/sala/hls_work/${V}_$J
NFS=/users/sala/Documents/test_projet/hls_work/$V/$J
mkdir -p "$NFS"
rm -rf "$LOC"; cp -a "$SRC" "$LOC"
cd "$LOC" || exit 1
export XILINXD_LICENSE_FILE="2100@srvgrm07.grm.polymtl.ca:6062@cadpass.grm.polymtl.ca"
source /CMC/tools/xilinx/Vitis_2022.2/Vitis_HLS/2022.2/settings64.sh
{
echo "open_project classical_prj"
echo "open_solution solution1"
if [ "${J%%_*}" = impl ]; then
  [ -n "$CK" ] && echo "config_export -vivado_clock $CK -vivado_phys_opt all"
  echo "export_design -flow impl -rtl verilog -format ip_catalog"
else
  echo "cosim_design -rtl verilog -O -trace_level none"
fi
echo "exit"
} > run_$J.tcl
date > $J.log
vitis_hls -f run_$J.tcl >> $J.log 2>&1
echo "status $?" >> $J.log
date >> $J.log
cp $J.log "$NFS"/
S=classical_prj/solution1
if [ "${J%%_*}" = impl ]; then
  cp -r $S/impl/report "$NFS"/ 2>/dev/null
  find $S/impl/verilog -maxdepth 3 -name "*.rpt" -newer run_$J.tcl -exec cp {} "$NFS"/ \; 2>/dev/null
  find $S/impl -maxdepth 4 -name "*routed*.dcp" | head -3 > "$NFS"/dcp_path.txt
else
  cp -r $S/sim/report "$NFS"/ 2>/dev/null
  cp $S/sim/verilog/*.log "$NFS"/ 2>/dev/null
fi
echo "fin $V $J" >> "$NFS"/$J.log
