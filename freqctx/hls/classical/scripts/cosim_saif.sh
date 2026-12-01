#!/bin/bash
# Cosimulation sur N vecteurs + activite SAIF + puissance Vivado avec activite (srvgrm07) :
#   bash cosim_saif.sh <variante synthetisee> <dossier NFS des vecteurs> <periode ns> <dcp route>
# 1. copie le projet synthetise local (/export/tmp/sala/hls_work/<V>) dans <V>_cs<N>, remplace vectors.h
# 2. cosim_design (verdict bit a bit + latences)
# 3. re-elabore la simulation RTL avec -debug typical, horloge a <periode>, journal SAIF de tout le DUT
# 4. Vivado : ouvre le dcp route, lit la SAIF (hierarchie renommee bd_0_i/hls_inst/inst), report_power
V="$1"; VEC="$2"; CK="$3"; DCP="$4"
N=$(grep -m1 "define N_VEC" "$VEC"/vectors.h | awk '{print $3}')
NI=$(grep -m1 "define NITER" "$VEC"/vectors.h | awk "{print \$3}"); J=cs${N}_n$NI
SRC=/export/tmp/sala/hls_work/$V
LOC=/export/tmp/sala/hls_work/${V}_$J
NFS=/users/sala/Documents/test_projet/hls_work/$V/$J
mkdir -p "$NFS"
rm -rf "$LOC"; cp -a "$SRC" "$LOC"
cp "$VEC"/vectors.h "$LOC"/vectors.h
cd "$LOC" || exit 1
export XILINXD_LICENSE_FILE="2100@srvgrm07.grm.polymtl.ca:6062@cadpass.grm.polymtl.ca"
source /CMC/tools/xilinx/Vitis_2022.2/Vitis_HLS/2022.2/settings64.sh
printf "open_project classical_prj\nopen_solution solution1\ncosim_design -rtl verilog -O -trace_level none\nexit\n" > run_$J.tcl
date > $J.log
vitis_hls -f run_$J.tcl >> $J.log 2>&1
echo "cosim status $?" >> $J.log
date >> $J.log
S=classical_prj/solution1
cp $J.log "$NFS"/; cp -r $S/sim/report "$NFS"/ 2>/dev/null
grep -q "PASS (identique" $J.log || { echo "fin $V $J (cosim sans PASS)" >> "$NFS"/$J.log; exit 1; }

# --- simulation RTL avec SAIF ---
cd $S/sim/verilog || exit 1
H=$(awk "BEGIN{print $CK/2}")
sed -i "s/define AUTOTB_CLOCK_PERIOD_DIV2 .*/define AUTOTB_CLOCK_PERIOD_DIV2 $H/" classical.autotb.v
XE=$(grep xelab run_xsim.sh | sed 's/-s classical/-s classical_dbg -debug typical/')
II=$(grep -A6 "Interval" "$NFS"/report/*cosim.rpt | grep Verilog | awk -F"|" '{print $9+0}')
T0=$(awk "BEGIN{print int($II*$CK*1.15)}"); DT=$(awk "BEGIN{print int(2*$II*$CK)}")
cat > saif.tcl <<EOF
run ${T0}ns
open_saif act.saif
log_saif [get_objects -r /apatb_classical_top/AESL_inst_classical/*]
run ${DT}ns
close_saif
quit
EOF
{ date; eval "$XE"; echo "xelab status $?"; date
  /CMC/tools/xilinx/Vitis_2022.2/Vivado/2022.2/bin/xsim --noieeewarnings classical_dbg -tclbatch saif.tcl; echo "xsim status $?"; date; } > saif.log 2>&1
cp saif.log "$NFS"/
# hierarchie de la SAIF -> celle du dcp (bd_0_wrapper/bd_0_i/hls_inst/inst)
python3 - <<'EOF'
s = open("act.saif").read()
import re
s, n = re.subn(r"\(INSTANCE\s+AESL_inst_classical", "(INSTANCE bd_0_i (INSTANCE hls_inst (INSTANCE inst", s, count=1)
assert n == 1
i = s.rstrip().rfind(")"); i = s[:i].rstrip().rfind(")")
s = s[:i] + "))\n" + s[i:]
open("act_bd.saif", "w").write(s)
EOF

# --- puissance Vivado avec activite ---
source /CMC/tools/xilinx/Vitis_2022.2/Vivado/2022.2/settings64.sh
cat > power.tcl <<EOF
open_checkpoint $DCP
read_saif -strip_path apatb_classical_top act_bd.saif -out_file saif_match.log
report_power -file power_saif.rpt
report_power -hier all -hierarchical_depth 3 -file power_saif_hier.rpt
exit
EOF
vivado -mode batch -source power.tcl > power.log 2>&1
echo "vivado status $?" >> power.log
cp power.log power_saif.rpt power_saif_hier.rpt saif_match.log "$NFS"/ 2>/dev/null
echo "fin $V $J" >> "$NFS"/$J.log
