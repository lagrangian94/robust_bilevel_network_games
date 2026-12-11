#!/usr/bin/env bash
# 2026-12-12 (사용자 "그럼 서버에서 다시 돌려"): zero-sum KKT 재실행 큐 (srv_zs_kkt_queue.sh, 01:46 시작) 와 그 밖의 julia 판이
#   모두 끝난 뒤 사다리 큐 (wt_ladder 의 srv_ladder_queue.sh) 를 띄운다. 한 번에 한 판 (규칙 C4-16).
echo "대기 시작 $(date +%m-%d_%H:%M)"
while pgrep -f "[s]rv_zs_kkt_queue.sh" > /dev/null || pgrep -f "[j]ulia -t" > /dev/null; do sleep 60; done
echo "대기 끝 $(date +%m-%d_%H:%M)"
bash $HOME/rbng_runs/wt_ladder/docs/nz_ccg_bnp_scripts/small_ladder/srv_ladder_queue.sh
