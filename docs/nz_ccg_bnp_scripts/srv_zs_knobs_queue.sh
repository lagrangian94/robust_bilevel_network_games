#!/usr/bin/env bash
# 2026-11-29 (사용자 "오라킁 상한 ㄱ"): zero-sum oracle 상한 강화 실험실. γ = 3 S = 20 Sioux Falls 시드 42 의 {43;52;72} 에서
#   nz_alpha_bnb (plain) 인자와 nz_alpha_bnb_dr (range_lp = false, range_mip = false: 범위 MIP 없이 나머지 강화만) 을 300 s 씩, target 21.44.
#   한 줄 16 스레드, 판을 차례로. 사용: ./srv_zs_knobs_queue.sh <줄 이름> "MODE|KW" "MODE|KW" ...
name=$1; shift; R=~/rbng_runs; export GRB_LICENSE_FILE=$HOME/gurobi.lic; J=$HOME/.juliaup/bin/julia; RT=$HOME/robust_bilevel_network_games
W=$R/zs_knobs; mkdir -p $W; cd $W || exit 1
echo "시작 $name $(date +%H:%M)"
n=0
for cfg in "$@"; do
  n=$((n + 1)); mode=${cfg%%|*}; kw=${cfg#*|}
  tag=${name}_${n}_${mode}
  ROOT=$RT MODE=$mode KW="$kw" T=21.44 TLIM=300 $J -t 16,1 $R/zs_abb_knobs_lab.jl > $tag.log 2>&1
  echo "== $tag ($cfg) EXIT $? $(date +%H:%M)"; grep -E "^RESULT" $tag.log | cut -c1-300
done
echo "QUEUE DONE $(date +%H:%M)"
