#!/usr/bin/env bash
# 2026-12-02 17:45 (사용자 "L6 중단하고 얘네부터", 시드 10 개로 늘리기): 원고 모형판 L4·L3 를 시드 2~10 까지 세 방법으로.
#   ladder.sh·ladder2.sh 와 같은 설정 (coupled r 0.2, δ r/3, β 0.4, λᵁ 10⁴, S 10, TL 600 s, 이 컴퓨터 -t 12,1, 하나씩). 시드 1 은 ladder2.sh 판.
#   순서: 시드 바깥 고리 → L4·L3 → 우리 B&P (abb)·Gurobi oracle B&P (grb)·Benders (bd). 중간에 멈춰도 시드 단위로 세 방법이 맞춰져 있게.
D=/c/Users/user/AppData/Local/Temp/claude/a31bffbb1639accd/310f4530-ff69-4912-9a26-69df1bdd76ba/scratchpad/ltk; cd $D
R=/c/Users/user/robust_bilevel_network_games; export GRB_LICENSE_FILE=C:/Users/user/gurobi.lic
J="julia -t 12,1 --project=$R"; TLP=${TLP:-600}; SEEDS=${SEEDS:-"2 3 4 5 6 7 8 9 10"}
abb() { local L=$1 s=$2; GEO=$L S=10 SEED=$s TL=$TLP $J $D/ccgbp_L.jl > abb_L${L}_s${s}.log 2>&1
        echo "abb L$L s$s EXIT $? $(date +%H:%M)"; grep -E "^RESULT" abb_L${L}_s${s}.log | cut -c1-200; }
grb() { local L=$1 s=$2; GEO=$L S=10 SEED=$s TL=$TLP ORACLE=grb $J $D/ccgbp_L.jl > grb_L${L}_s${s}.log 2>&1
        echo "grb L$L s$s EXIT $? $(date +%H:%M)"; grep -E "^RESULT" grb_L${L}_s${s}.log | cut -c1-200; }
bd()  { local L=$1 s=$2; LT_G=$L LT_S=10 LT_SEEDS=$s LT_MODEL=coupled LT_R=0.2 LT_LAMBDA=1e4 LT_TL=$TLP LT_WORKERS=11 $J $D/run_loc_tkp_L.jl > bd_L${L}_s${s}.log 2>&1
        echo "bd  L$L s$s EXIT $? $(date +%H:%M)"; grep -E "^RESULT" bd_L${L}_s${s}.log | cut -c1-240; }
for s in $SEEDS; do for L in 4 3; do for m in abb grb bd; do $m $L $s; done; done; done
echo SEEDS DONE
