#!/usr/bin/env bash
# 2026-12-15: bdfix8 큐 (srv_bd_fix8.sh) 가 끝나고 julia 가 없으면 Benders 하한 뜀 진단 (diag_bd_jump_srv.jl, 저장소 코드 수정 없음) 을 지리 1 r 0.2 로 한 번.
#   지리 1 r 0.2 는 서버 수정 코드 판에서 it 1,918 (545 s) 에 LB 가 0 으로 뜀, PC 재생은 재현 안 됨. -t 12,1, NW 11, TL 1200.
cd ~/rbng_runs/diagjump || exit 1
while pgrep -f "[s]rv_bd_fix8.sh" > /dev/null || pgrep -u "$USER" -x julia > /dev/null; do sleep 60; done
echo "진단 시작 $(date +%m-%d_%H:%M)"
GRB_LICENSE_FILE=$HOME/gurobi.lic G=1 R=0.2 TL=1200 NW=11 $HOME/.juliaup/bin/julia -t 12,1 diag_bd_jump_srv.jl > diag_g1.log 2>&1
echo "진단 끝 EXIT $? $(date +%m-%d_%H:%M)"
grep -E "^\[diag\]|^   cut" diag_g1.log | cut -c1-300
