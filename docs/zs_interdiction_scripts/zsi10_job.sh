#!/bin/bash
# bash zsi10_job.sh <stage> <net> <seed> [extra env ...] (= zsi7_job.sh running zsi10.jl from docs/zs_interdiction_scripts, output and log in true_dro/factor_5/logs/zsi/<ZI_TAG>/).  Ledger entry 5.
stage=$1; net=$2; seed=$3; shift; shift; shift
R="C:/Users/user/robust_bilevel_network_games"; OD="$R/true_dro/factor_5/logs/zsi"
tag=main; for kv in "$@"; do case $kv in ZI_TAG=*) tag=${kv#ZI_TAG=};; esac; done
mkdir -p "$OD/$tag"; lg="$OD/$tag/${stage}_${net}_s${seed}.log"; done_mark=$([ "$stage" = dec ] && echo ZSI_DEC_DONE || echo ZSI_EVAL_DONE)
if grep -q $done_mark "$lg" 2>/dev/null; then echo "$(grep $done_mark "$lg") (already)"; exit 0; fi
mkdir "$lg.lock" 2>/dev/null || { echo "ZSI $stage $net s$seed: locked by another launcher"; exit 0; }
env "$@" ZI_STAGE=$stage ZI_NET=$net ZI_SEED=$seed julia -t 1 "$R/docs/zs_interdiction_scripts/zsi10.jl" > "$lg" 2>&1
rmdir "$lg.lock"
if grep -q $done_mark "$lg"; then echo "$(grep $done_mark "$lg") | $(grep "^SEL " "$lg" | sed 's/ (.*): x=/=/; s/ value.*//' | tr '\n' ' ' | cut -c1-300)"; else echo "ZSI $stage $net s$seed FAIL: $(grep -m1 -i "error\|assert" "$lg" | cut -c1-200)"; fi
