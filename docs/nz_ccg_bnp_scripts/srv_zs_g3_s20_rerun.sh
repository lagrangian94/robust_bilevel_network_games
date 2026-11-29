#!/usr/bin/env bash
# 2026-11-30: zero-sum γ = 3 S = 20 12 스레드 큐 (srv_zs_g3_s20_seeds_queue.sh all 1 2 3 4) 에서 비정상 종료한 B&P 인스턴스를 같은 설정으로 다시 돌림.
#   Sioux Falls 시드 1 이 node 1 직후 Julia GC 오류 ("GC error (probable corruption)", signal 6, 서버 Julia 1.13.1) 로 죽음 (716 s).
#   지금 큐의 B&P 줄이 끝난 뒤 (zs_g3s_s20_t12_1-2-3-4_bp.out 에 QUEUE DONE) 시작 → 원래처럼 Benders 줄과 겹쳐 돎 (Benders 가 먼저 끝났으면 혼자).
#   입지 S = 20 회귀 큐나 이 큐 밖의 julia 가 있으면 기다림. 죽은 로그는 *.crashed.log 로 남김.
#   사용: ./srv_zs_g3_s20_rerun.sh 망:시드 ...   (예: sioux_falls:1)
R=~/rbng_runs; export GRB_LICENSE_FILE=$HOME/gurobi.lic; J=$HOME/.juliaup/bin/julia
W=$R/zs_bp_g3s_s20_t12; cd $W || exit 1
busy() { local a b; a=$(ps -eo args | grep -c "[s]rv_s20reg_queue"); b=$(ps -eo args | grep -E "bin/julia" | grep -vE "grep|run_nig_gamma_srv" | wc -l); echo $((a + b)); }
echo "시작 $* $(date +%m-%d_%H:%M)"
until grep -q "QUEUE DONE" $R/zs_g3s_s20_t12_1-2-3-4_bp.out 2>/dev/null; do sleep 60; done
ok=0; while [ $ok -lt 2 ]; do if [ "$(busy)" -eq 0 ]; then ok=$((ok+1)); else ok=0; fi; [ $ok -ge 2 ] || sleep 60; done
echo "   B&P 줄 끝, 시작 $(date +%m-%d_%H:%M), Benders 줄 $(ps -eo args | grep -c "[r]un_nig_gamma_srv") 개 도는 중"
for item in "$@"; do
  net=${item%%:*}; sd=${item##*:}; tag=zs20_${net}_s${sd}_g3
  [ -f $tag.log ] && mv $tag.log $tag.crashed.log
  ZGAMMA=3 NET=$net ZSEED=$sd S=20 TL=3600 $J -t 12,1 $R/ccgbp_zs_g_srv.jl > $tag.log 2>&1
  echo "== $tag EXIT $? $(date +%m-%d_%H:%M)"; grep -E "^RESULT" $tag.log | cut -c1-300
done
echo "QUEUE DONE $(date +%m-%d_%H:%M)"
