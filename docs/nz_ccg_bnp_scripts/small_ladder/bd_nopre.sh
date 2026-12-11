#!/usr/bin/env bash
# 2026-12-11 (사용자 "프리솔브 끄고 재실행"): md 11.42 의 L4·L3 시드 1~10 Benders 를 반응 프리솔브 끄고 (LT_PRE=0) 다시.
#   12-02 판과 같은 설정 (coupled r 0.2, δ r/3, β 0.4, λᵁ 10⁴, S 10, TL 600 s, 이 컴퓨터 -t 12,1, 일꾼 11, 하나씩).
#   Benders 는 지금 저장소 run_loc_tkp.jl 의 사본 (root·include·mk 세 줄만 바꿈). 12-02 이후 바뀐 것: 마스터 cut 계수 조임·상태 검사·하한 = objective_bound (1f04598), belief LP 재시도 (1236de0).
D=/c/Users/user/AppData/Local/Temp/claude/a31bffbb1639accd/310f4530-ff69-4912-9a26-69df1bdd76ba/scratchpad/ltk2; cd $D
R=/c/Users/user/robust_bilevel_network_games; export GRB_LICENSE_FILE=C:/Users/user/gurobi.lic
J="julia -t 12,1 --project=$R"; TLP=${TLP:-600}; SEEDS=${SEEDS:-"1 2 3 4 5 6 7 8 9 10"}
bd()  { local L=$1 s=$2; LT_G=$L LT_S=10 LT_SEEDS=$s LT_MODEL=coupled LT_R=0.2 LT_LAMBDA=1e4 LT_TL=$TLP LT_WORKERS=11 LT_PRE=0 $J $D/run_loc_tkp_L2.jl > bdnp_L${L}_s${s}.log 2>&1
        echo "bdnp L$L s$s EXIT $? $(date +%H:%M)"; grep -E "^RESULT" bdnp_L${L}_s${s}.log | cut -c1-260; }
for s in $SEEDS; do for L in 4 3; do bd $L $s; done; done
echo BDNP DONE
