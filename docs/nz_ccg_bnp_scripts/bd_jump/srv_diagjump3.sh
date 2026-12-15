#!/usr/bin/env bash
# 2026-12-15 11 시 반: Benders 진단 v3 (diag_bd_jump3_srv.jl, 저장소 코드 수정 없음). v2 지리 9 는 LB 뜀 전에 belief LP 비유계 보고로 죽음
#   (서버 Gurobi 13.0.3 이 tol 1e-9·NumericFocus 2 의 기본·primal 경로에서 이 LP 를 비유계로 봄, solve_blp.jl).
#   v3 는 비유계 보고 뒤 Gurobi 모형을 버리고 (reset_optimizer) dual simplex 로 다시 풀어 계속 가고, LB 뜀 때 새 마스터를 설정 다섯 가지로 푼다.
#   v2 큐 (srv_diagjump2.sh) 가 끝나고 julia 가 없으면 지리 9 r 0.3 → 지리 1 r 0.2, 각 TL 1,200 s, -t 12,1, NW 11.
cd ~/rbng_runs/diagjump || exit 1
while pgrep -f "[s]rv_diagjump2.sh" > /dev/null || pgrep -u "$USER" -x julia > /dev/null; do sleep 60; done
for spec in "9 0.3 3:300;12:200 -987.02" "1 0.2 3:300;10:200;15:300 -1626.2737"; do
    set -- $spec
    echo "진단 v3 지리 $1 r $2 시작 $(date +%m-%d_%H:%M)"
    GRB_LICENSE_FILE=$HOME/gurobi.lic G=$1 R=$2 XSTAR="$3" UBSTAR=$4 TL=1200 NW=11 $HOME/.juliaup/bin/julia -t 12,1 diag_bd_jump3_srv.jl > diag3_g$1.log 2>&1
    echo "진단 v3 지리 $1 끝 EXIT $? $(date +%m-%d_%H:%M)"
    grep -E "^\[diag|^   cut" diag3_g$1.log | cut -c1-300
done
echo "DIAG3 DONE $(date +%m-%d_%H:%M)"
