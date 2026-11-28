#!/usr/bin/env bash
# 2026-11-29 (사용자 "S=20 ㄱ"): zero-sum γ = 3 을 S = 20 으로, 시드 42 다섯 망 시범. 조건은 srv_zs_g3_seeds_queue.sh 와 같고 S 만 20.
#   ε̂ = ε̃ = 0.3, β = 0.4, δ = 0.1, TOL 5e-3, TL 3,600 s, 두 줄을 동시에 16 스레드씩 (서버 cykim).
#   Benders = run_nig_gamma_srv.jl (menu, λᵁ = 10, NS_MAXITER = 10⁶), B&P = ccgbp_zs_g_srv.jl (oracle nz_alpha_bnb plain, DD 끔).
#   γ = 2 S = 20 시드 42 는 이 컴퓨터에서 TL 1,800 s 로 돌렸음 (zs_s20_local_queue.sh).
#   사용: ./srv_zs_g3_s20_queue.sh bd | bp
mode=$1; R=~/rbng_runs; export GRB_LICENSE_FILE=$HOME/gurobi.lic; J=$HOME/.juliaup/bin/julia
echo "시작 $mode $(date +%H:%M)"
if [ "$mode" = bd ]; then
  cd ~/robust_bilevel_network_games/true_dro/factor_5 || exit 1
  NS_GAMMA=3 NS_MAXITER=1000000 NS_S=20 NS_EPS=0.3 NS_BETA=0.4 NS_DELTA=0.1 NS_TOL=5e-3 NS_WALL=3600 NS_NWORKERS=14 NS_VARIANTS_LARGE=menu NS_SEEDS=42 \
    NS_LOGROOT=$R/zs_bd_g3_s20 $J -t 16,1 $R/run_nig_gamma_srv.jl > $R/zs_bd_g3_s20.stdout 2>&1
  echo "== bd EXIT $? $(date +%H:%M)"; grep -h "^RESULT" $R/zs_bd_g3_s20/S_20/*.log | cut -c1-260
elif [ "$mode" = bp ]; then
  W=$R/zs_bp_g3_s20; mkdir -p $W; cd $W || exit 1
  for net in grid5x5 polska abilene nobel_us sioux_falls; do
    tag=zs20_${net}_s42_g3; ZGAMMA=3 NET=$net ZSEED=42 S=20 TL=3600 $J -t 16,1 $R/ccgbp_zs_g_srv.jl > $tag.log 2>&1
    echo "== $tag EXIT $? $(date +%H:%M)"; grep -E "^RESULT" $tag.log | cut -c1-300
  done
else echo "mode = bd | bp"; exit 1; fi
echo "QUEUE DONE $(date +%H:%M)"
