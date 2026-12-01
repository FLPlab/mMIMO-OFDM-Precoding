#!/bin/bash
# Lance en arriere-plan sur srvgrm07 : bash launch.sh synth <variante> | bash launch.sh post <variante> <impl|cosim> [ck]
D=/users/sala/Documents/test_projet/Trans/freq/Sionna/freqctx/hls/classical/scripts
case "$1" in synth) shift; C="bash $D/synth.sh $*";; saif) shift; C="bash $D/cosim_saif.sh $*";; *) shift; C="bash $D/postsyn.sh $*";; esac
ssh -o BatchMode=yes srvgrm07 "bash -c 'nohup $C > /dev/null 2>&1 &'"
echo "lance sur srvgrm07 : $C"
