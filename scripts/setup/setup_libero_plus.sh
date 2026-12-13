#!/bin/bash
# Build libero_plus_code.tar on scratch: LIBERO-plus repo + its assets (unzipped on login-node /tmp, scratch is slow for small files)
set -e
S=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo
W=/tmp/lp_$USER; mkdir -p $W; cd $W; df -h /tmp | tail -1
[ -d LIBERO-plus ] || git clone -q https://github.com/sylvestf/LIBERO-plus.git
cd LIBERO-plus; git log -1 --format='%h %cd'
[ -f $W/assets.zip ] || curl -sL -o $W/assets.zip https://huggingface.co/datasets/Sylvest/LIBERO-plus/resolve/main/assets.zip
ls -la $W/assets.zip
unzip -q -o $W/assets.zip -d libero/libero/ && ls libero/libero/assets | head
grep -rn "^import wand\|^from wand\|usd" --include=*.py libero/libero/envs | head -5
cd $W; tar cf $S/libero_plus_code.tar LIBERO-plus && ls -la $S/libero_plus_code.tar && echo LP_SETUP_DONE
