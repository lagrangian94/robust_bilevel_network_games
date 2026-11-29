#!/usr/bin/env bash
# 2026-11-29 (사용자 "시우스부터 ㅇㅇ"): γ = 3 S = 20 Sioux Falls 시드 42 B&P 가 TL (차 13.9%) 로 끝난 원인 진단. 두 줄을 동시에 16 스레드씩 (서버 cykim).
#   orcl: B&P 현재해 {43;52;72} 고정 oracle. (1) B&P oracle (nz_alpha_bnb plain, λᵁ = 10⁴) 3,600 s, (2) Benders oracle (global_bilinear_solve, λᵁ = 10) 3,600 s.
#         B&P 안에서는 300 s 호출 네 번 (967 s) 에 V ∈ [21.17, 22.26] 로 인증 못 함. 끝까지 돌려 인증 시간·값을 본다.
#   bp:   같은 B&P (srv_zs_g3_s20_queue.sh 와 같은 인자) 를 TL 7,200 s 로. 나무가 시간만 더 주면 닫히는지 본다.
#   사용: ./srv_zs_sf20_diag_queue.sh orcl | bp
mode=$1; R=~/rbng_runs; export GRB_LICENSE_FILE=$HOME/gurobi.lic; J=$HOME/.juliaup/bin/julia; RT=$HOME/robust_bilevel_network_games
W=$R/zs_sf20_diag; mkdir -p $W; cd $W || exit 1
echo "시작 $mode $(date +%H:%M)"
if [ "$mode" = orcl ]; then
  ROOT=$RT NET=sioux_falls ZSEED=42 ZGAMMA=3 S=20 XS=43,52,72 LAMU=1e4 TLIM=3600 MODES=plain $J -t 16,1 $R/zs_orcl_g_check.jl > orcl_plain.log 2>&1
  echo "== plain EXIT $? $(date +%H:%M)"; grep -E "^plain" orcl_plain.log
  ROOT=$RT NET=sioux_falls ZSEED=42 ZGAMMA=3 S=20 XS=43,52,72 LAMU=10 TLIM=3600 VERB=1 $J -t 16,1 $R/zs_bd_orcl_g_check.jl > orcl_bd.log 2>&1
  echo "== bd EXIT $? $(date +%H:%M)"; grep -E "^x \{" orcl_bd.log
elif [ "$mode" = bp ]; then
  tag=zs20_sioux_falls_s42_g3_tl7200; ZGAMMA=3 NET=sioux_falls ZSEED=42 S=20 TL=7200 $J -t 16,1 $R/ccgbp_zs_g_srv.jl > $tag.log 2>&1
  echo "== $tag EXIT $? $(date +%H:%M)"; grep -E "^RESULT" $tag.log | cut -c1-300
else echo "mode = orcl | bp"; exit 1; fi
echo "QUEUE DONE $(date +%H:%M)"
