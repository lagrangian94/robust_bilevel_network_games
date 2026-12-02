#!/bin/bash
# bash zsi3_job.sh (= zsi2_job.sh running zsi3.jl) <stage> <net> <seed> [extra env ...]: zero-sum interdiction value analysis (zsi.jl), stage dec | eval.  Output and log in scratchpad zsi/<ZI_TAG>/.
#   A lock folder keeps two launchers from running the same job.  Extra env pairs (ZI_TAG=..., ZI_BOX=...) are passed to julia.
stage=$1; net=$2; seed=$3; shift; shift; shift
SP2="C:/Users/user/AppData/Local/Temp/claude/a31bffbb1639accd/0c3bef0c-6225-47f0-9ca2-86d66b8f1023/scratchpad"
tag=main; for kv in "$@"; do case $kv in ZI_TAG=*) tag=${kv#ZI_TAG=};; esac; done
mkdir -p "$SP2/zsi/$tag"; lg="$SP2/zsi/$tag/${stage}_${net}_s${seed}.log"; done_mark=$([ "$stage" = dec ] && echo ZSI_DEC_DONE || echo ZSI_EVAL_DONE)
if grep -q $done_mark "$lg" 2>/dev/null; then echo "$(grep $done_mark "$lg") (already)"; exit 0; fi
mkdir "$lg.lock" 2>/dev/null || { echo "ZSI $stage $net s$seed: locked by another launcher"; exit 0; }
env "$@" ZI_STAGE=$stage ZI_NET=$net ZI_SEED=$seed julia -t 1 "$SP2/zsi3.jl" > "$lg" 2>&1
rmdir "$lg.lock"
if grep -q $done_mark "$lg"; then echo "$(grep $done_mark "$lg") | $(grep "^SEL " "$lg" | sed 's/ (.*): x=/=/; s/ value.*//' | tr '\n' ' ' | cut -c1-300)"; else echo "ZSI $stage $net s$seed FAIL: $(grep -m1 -i "error\|assert" "$lg" | cut -c1-200)"; fi
