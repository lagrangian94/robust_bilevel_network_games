#!/usr/bin/env bash
# 2026-11-29 (사용자 "시드 1~4 돌려", 이어서 "12 로 맞춰"): zero-sum γ = 3 S = 20 을 시드 1~4 로 넓힘.
#   ε̂ = ε̃ = 0.3, β = 0.4, δ = 0.1, TOL 5e-3, TL 3,600 s (시드 42 시범 srv_zs_g3_s20_queue.sh 와 같음).
#   스레드는 입지 S = 20 회귀와 같은 12: 두 줄 (Benders·B&P) 을 동시에 julia -t 12,1 씩 (서버 cykim 32 스레드 중 24).
#     시드 42 시범과 S = 10 25 개는 16 스레드 (Benders NS_NWORKERS 14) 였음. 여기 Benders 는 NS_NWORKERS = 10 (스레드 ≥ 작업 + 2 조건).
#   Benders = run_nig_gamma_srv.jl (menu, λᵁ = 10, NS_MAXITER = 10⁶), B&P = ccgbp_zs_g_srv.jl (oracle nz_alpha_bnb plain, DD 끔).
#   서버 공유: 입지 세션의 S = 20 회귀 큐 (srv_s20reg_queue.sh, 원고 표 시간이라 다른 julia 없을 때만 지리 시작) 가 도는 동안에는 시작하지 않음.
#     all 은 그 큐가 끝나고 다른 julia 가 60 s 간격 두 번 연속 없을 때 bd·bp 를 함께 띄움. 도는 동안 1 분 부하를 60 s 마다 기록.
#   사용: ./srv_zs_g3_s20_seeds_queue.sh all|bd|bp 시드 ...   (예: all 1 2 3 4)
mode=$1; shift; seeds="$*"; R=~/rbng_runs; export GRB_LICENSE_FILE=$HOME/gurobi.lic; J=$HOME/.juliaup/bin/julia
[ -n "$seeds" ] || { echo "시드를 주세요"; exit 1; }
TAG=t12_$(echo $seeds | tr ' ' '-')
busy() { local a b; a=$(ps -eo args | grep -c "[s]rv_s20reg_queue"); b=$(ps -eo args | grep -E "bin/julia" | grep -v grep | wc -l); echo $((a + b)); }
echo "시작 $mode 시드 $seeds $(date +%m-%d_%H:%M)"
if [ "$mode" = all ]; then
  ok=0; t0=$(date +%s)
  while [ $ok -lt 2 ]; do if [ "$(busy)" -eq 0 ]; then ok=$((ok+1)); else ok=0; fi; [ $ok -ge 2 ] || sleep 60; done
  echo "   (입지 큐·다른 julia 끝날 때까지 $(( $(date +%s) - t0 ))s 기다림, $(date +%m-%d_%H:%M))"
  ( while true; do cut -d" " -f1 /proc/loadavg >> $R/zs_g3s_s20_$TAG.load; sleep 60; done ) & smp=$!
  bash $0 bd $seeds > $R/zs_g3s_s20_${TAG}_bd.out 2>&1 & p1=$!
  bash $0 bp $seeds > $R/zs_g3s_s20_${TAG}_bp.out 2>&1 & p2=$!
  wait $p1 $p2; kill $smp 2>/dev/null
  echo "부하 $(awk '{s+=$1; if($1>m)m=$1} END{printf "최대 %.1f 평균 %.1f (%d 번)", m, s/NR, NR}' $R/zs_g3s_s20_$TAG.load)"
elif [ "$mode" = bd ]; then
  cd ~/robust_bilevel_network_games/true_dro/factor_5 || exit 1
  NS_GAMMA=3 NS_MAXITER=1000000 NS_S=20 NS_EPS=0.3 NS_BETA=0.4 NS_DELTA=0.1 NS_TOL=5e-3 NS_WALL=3600 NS_NWORKERS=10 NS_VARIANTS_LARGE=menu NS_SEEDS=$(echo $seeds | tr ' ' ',') \
    NS_LOGROOT=$R/zs_bd_g3s_s20_t12 $J -t 12,1 $R/run_nig_gamma_srv.jl > $R/zs_bd_g3s_s20_$TAG.stdout 2>&1
  echo "== bd EXIT $? $(date +%m-%d_%H:%M)"; grep -h "^RESULT" $R/zs_bd_g3s_s20_t12/S_20/*.log | cut -c1-260
elif [ "$mode" = bp ]; then
  W=$R/zs_bp_g3s_s20_t12; mkdir -p $W; cd $W || exit 1
  for sd in $seeds; do
    for net in grid5x5 polska abilene nobel_us sioux_falls; do
      tag=zs20_${net}_s${sd}_g3; ZGAMMA=3 NET=$net ZSEED=$sd S=20 TL=3600 $J -t 12,1 $R/ccgbp_zs_g_srv.jl > $tag.log 2>&1
      echo "== $tag EXIT $? $(date +%m-%d_%H:%M)"; grep -E "^RESULT" $tag.log | cut -c1-300
    done
  done
else echo "mode = all | bd | bp"; exit 1; fi
echo "QUEUE DONE $(date +%m-%d_%H:%M)"
