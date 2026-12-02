#!/usr/bin/env bash
# 2026-12-02 (사용자 "입지 인스턴스를 좀 작은 걸 가지고 구로비가 풀 만한 걸 찾아볼래, 발표자료에 여기까진 구로비나 벤더스가 풀고 이후부턴 안 된다"):
#   작은 입지 인스턴스에서 Gurobi oracle B&P (ccgbp ORACLE=grb, GRB_CFG 빈 값) 와 Benders (Algorithm 1, run_loc_tkp.jl 사본 = root + max_iter 10^7) 를 잼.
#   크기 축: S (시나리오 수), N_B (출점 수 상한, |X| = 40·742·8,464 for N_B = 1·2·3). 나머지는 B&P S = 10 표와 같음 (coupled r 0.2, 시드 1, λᵁ 10⁴).
#   시범: 지리 10, TL 600 s, 이 컴퓨터 -t 12,1, 하나씩.
S=/c/Users/user/AppData/Local/Temp/claude/a31bffbb1639accd/310f4530-ff69-4912-9a26-69df1bdd76ba/scratchpad/small; cd $S
R=/c/Users/user/robust_bilevel_network_games; export GRB_LICENSE_FILE=C:/Users/user/gurobi.lic
J="julia -t 12,1 --project=$R"; TLP=${TLP:-600}; G=${G:-10}
grb() { local s=$1 nb=$2; GEO=$G S=$s NB=$nb TL=$TLP ORACLE=grb $J $R/docs/nz_ccg_bnp_scripts/ccgbp.jl > grb_g${G}_S${s}_nb${nb}.log 2>&1
        echo "grb S=$s NB=$nb EXIT $? $(date +%H:%M)"; grep -E "^RESULT" grb_g${G}_S${s}_nb${nb}.log | cut -c1-200; }
bd()  { local s=$1 nb=$2; LT_G=$G LT_S=$s LT_NB=$nb LT_SEEDS=1 LT_MODEL=coupled LT_R=0.2 LT_LAMBDA=1e4 LT_TL=$TLP LT_WORKERS=11 $J $S/run_loc_tkp_mi.jl > bd_g${G}_S${s}_nb${nb}.log 2>&1
        echo "bd  S=$s NB=$nb EXIT $? $(date +%H:%M)"; grep -E "^RESULT" bd_g${G}_S${s}_nb${nb}.log | cut -c1-260; }
CELLS=${CELLS:-"grb:3:3 grb:5:3 grb:10:1 bd:10:1 bd:10:2 bd:3:3"}
for c in $CELLS; do IFS=: read -r m s nb <<< "$c"; $m $s $nb; done
echo PILOT DONE
