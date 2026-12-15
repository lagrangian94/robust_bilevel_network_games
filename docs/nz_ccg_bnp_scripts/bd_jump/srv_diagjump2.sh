#!/usr/bin/env bash
# 2026-12-15 11 시: Benders 진단 v2 (diag_bd_jump2_srv.jl, 저장소 코드 수정 없음). v1 (지리 1 r 0.2) 은 LB 뜀 전에 belief LP 비유계 보고로 죽음.
#   v2 는 belief LP 비유계 보고 (새 모형·barrier·ray) 와 LB 뜀 (열거·새 마스터) 을 둘 다 찍는다.
#   지리 9 r 0.3 먼저 (서버 두 판 모두 it 1,750~1,791, 약 450 s 에 LB 가 0 으로 뜀), 그다음 지리 1 r 0.2. 각 TL 1,200 s, -t 12,1, NW 11.
cd ~/rbng_runs/diagjump || exit 1
while pgrep -u "$USER" -x julia > /dev/null; do sleep 60; done
for spec in "9 0.3 3:300;12:200 -987.02" "1 0.2 3:300;10:200;15:300 -1626.2737"; do
    set -- $spec
    echo "진단 v2 지리 $1 r $2 시작 $(date +%m-%d_%H:%M)"
    GRB_LICENSE_FILE=$HOME/gurobi.lic G=$1 R=$2 XSTAR="$3" UBSTAR=$4 TL=1200 NW=11 $HOME/.juliaup/bin/julia -t 12,1 diag_bd_jump2_srv.jl > diag2_g$1.log 2>&1
    echo "진단 v2 지리 $1 끝 EXIT $? $(date +%m-%d_%H:%M)"
    grep -E "^\[diag|^   cut" diag2_g$1.log | cut -c1-300
done
echo "DIAG2 DONE $(date +%m-%d_%H:%M)"
