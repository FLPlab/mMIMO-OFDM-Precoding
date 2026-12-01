#!/bin/bash
# Jobs Vitis/Vivado actifs sur srvgrm07 (par repertoire de travail) + memoire libre
ssh -o BatchMode=yes srvgrm07 "bash -c 'for p in /proc/[0-9]*; do readlink \$p/cwd 2>/dev/null; done | grep hls_work/ | sed \"s|.*/hls_work/||; s|/.*||\" | sort | uniq -c; free -g | sed -n 2p'"
