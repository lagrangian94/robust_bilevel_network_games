#!/usr/bin/env bash
# 2026-12-12 밤 (사용자 "600 s 유지. 그리고 거기에 추가로 제로섬까지 돌려바 ... S=50 도 좀 돌려보고 싶고"): 서버 한 줄로 차례대로.
#   1. 입지 L4·L3 S 20 → S 50 × 세 방법, TL 600 s   (small_ladder/srv_ladder_S_queue.sh, 출력 ladder_S_queue.out)
#   2. zero-sum 크기 2 (γ 3, S 20) Ours+G → Benders, TL 3,600 s (srv_zs_size2_fill.sh, 출력 zs_size2_fill.out)
#   한 번에 한 판. 앞 단계가 STOP 으로 끝나도 다음 단계는 돈다 (서로 다른 표).
#   사용: ~/rbng_runs 에 세 스크립트를 두고 setsid nohup bash srv_scale_chain.sh > scale_chain.out 2>&1 < /dev/null &
set -u
cd "$HOME/rbng_runs" || exit 1
echo "chain 시작 $(date +%m-%d_%H:%M)"
bash srv_ladder_S_queue.sh 20 50 > ladder_S_queue.out 2>&1
echo "사다리 S 20·50 끝 EXIT $? $(date +%m-%d_%H:%M)"
bash srv_zs_size2_fill.sh grb bd > zs_size2_fill.out 2>&1
echo "zero-sum 크기 2 채우기 끝 EXIT $? $(date +%m-%d_%H:%M)"
echo "CHAIN DONE $(date +%m-%d_%H:%M)"
