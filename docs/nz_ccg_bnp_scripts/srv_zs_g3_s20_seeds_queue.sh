#!/usr/bin/env bash
# 2026-11-29 (사용자 "시드 1~4 돌려"): zero-sum γ = 3 S = 20 을 시드 1~4 로 넓힘 (시범 시드 42 와 합쳐 25 개). 조건은 srv_zs_g3_s20_queue.sh 와 같음.
#   ε̂ = ε̃ = 0.3, β = 0.4, δ = 0.1, TOL 5e-3, TL 3,600 s, 두 줄 (Benders·B&P) 을 동시에 16 스레드씩 (서버 cykim).
#   Benders = run_nig_gamma_srv.jl (menu, λᵁ = 10, NS_MAXITER = 10⁶), B&P = ccgbp_zs_g_srv.jl (oracle nz_alpha_bnb plain, DD 끔).
#   서버 공유: 입지 세션의 S = 20 회귀 큐 (srv_s20reg_queue.sh, 원고 표 시간이라 다른 julia 없을 때만 지리 시작) 가 도는 동안에는 시작하지 않음.
#     all 은 그 큐가 끝나고 다른 julia 가 60 s 간격 두 번 연속 없을 때 bd·bp 를 함께 띄움. 도는 동안 1 분 부하를 60 s 마다 zs_g3s_s20.load 에 기록.
#   사용: ./srv_zs_g3_s20_seeds_queue.sh all | bd | bp
mode=$1; R=~/rbng_runs; export GRB_LICENSE_FILE=$HOME/gurobi.lic; J=$HOME/.juliaup/bin/julia
busy() { local a b; a=$(ps -eo args | grep -c "[s]rv_s20reg_queue"); b=$(ps -eo args | grep -E "bin/julia" | grep -v grep | wc -l); echo $((a + b)); }
echo "시작 $mode $(date +%m-%d_%H:%M)"
if [ "$mode" = all ]; then
  ok=0; t0=$(date +%s)
  while [ $ok -lt 2 ]; do if [ "$(busy)" -eq 0 ]; then ok=$((ok+1)); else ok=0; fi; [ $ok -ge 2 ] || sleep 60; done
  echo "   (입지 큐·다른 julia 끝날 때까지 $(( $(date +%s) - t0 ))s 기다림, $(date +%m-%d_%H:%M))"
  ( while true; do cut -d" " -f1 /proc/loadavg >> $R/zs_g3s_s20.load; sleep 60; done ) & smp=$!
  bash $0 bd > $R/zs_g3s_s20_bd.out 2>&1 & p1=$!
  bash $0 bp > $R/zs_g3s_s20_bp.out 2>&1 & p2=$!
  wait $p1 $p2; kill $smp 2>/dev/null
  echo "부하 $(awk '{s+=$1; if($1>m)m=$1} END{printf "최대 %.1f 평균 %.1f (%d 번)", m, s/NR, NR}' $R/zs_g3s_s20.load)"
elif [ "$mode" = bd ]; then
  cd ~/robust_bilevel_network_games/true_dro/factor_5 || exit 1
  NS_GAMMA=3 NS_MAXITER=1000000 NS_S=20 NS_EPS=0.3 NS_BETA=0.4 NS_DELTA=0.1 NS_TOL=5e-3 NS_WALL=3600 NS_NWORKERS=14 NS_VARIANTS_LARGE=menu NS_SEEDS=1,2,3,4 \
    NS_LOGROOT=$R/zs_bd_g3s_s20 $J -t 16,1 $R/run_nig_gamma_srv.jl > $R/zs_bd_g3s_s20.stdout 2>&1
  echo "== bd EXIT $? $(date +%m-%d_%H:%M)"; grep -h "^RESULT" $R/zs_bd_g3s_s20/S_20/*.log | cut -c1-260
elif [ "$mode" = bp ]; then
  W=$R/zs_bp_g3s_s20; mkdir -p $W; cd $W || exit 1
  for sd in 1 2 3 4; do
    for net in grid5x5 polska abilene nobel_us sioux_falls; do
      tag=zs20_${net}_s${sd}_g3; ZGAMMA=3 NET=$net ZSEED=$sd S=20 TL=3600 $J -t 16,1 $R/ccgbp_zs_g_srv.jl > $tag.log 2>&1
      echo "== $tag EXIT $? $(date +%m-%d_%H:%M)"; grep -E "^RESULT" $tag.log | cut -c1-300
    done
  done
else echo "mode = all | bd | bp"; exit 1; fi
echo "QUEUE DONE $(date +%m-%d_%H:%M)"
