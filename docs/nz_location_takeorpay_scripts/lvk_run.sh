#!/bin/bash
# lvk_run.sh <g> <s> (2026-12-19, experiment_todo E1, 사용자 "나머지 실험도 돌려봐"): 입지 r 0.3 결정 여섯 (N, D0.3, B0.3e, C0.3e, Cd0.0e = γ 0, Cd0.6e = Product-DR) 을
#   zsK.jl (= 서버 zsW.jl 1~173 줄 + zsK_body.jl) 로 평가. 결정은 가치 실험 서버 판 (sel_dwps3g) 그대로. 씨앗 9797, M 100, 출력 geo/zsk.
g=$1; s=$2
R=/home/swkim/rbng_runs/locval/repo; D=$R/docs/nz_location_takeorpay_scripts; SPD=$D/recover/scratch_old
J=/home/swkim/.julia/juliaup/julia-1.13.1+0.x64.linux.gnu/bin/julia
envs=$(grep "^dwps3 " $D/scr_cfg.txt | cut -d' ' -f2-)
cd $SPD || exit 1; eval "export $(python3 -I geo/pick_cities.py $g)"; mkdir -p geo/zsk
lg=geo/zsk/zk_g${g}_s$s.log; grep -q ZK_DONE $lg 2>/dev/null && exit 0
t=$(date +%s)
env $envs ZS_CFG=dwps3g ZS_SEEDBASE=9797 ZS_M=100 FB_G=$g ON_SEED=$s C0H_SEED=$s ZS_OUT=zsk ZS_MODELS=N,D0.3,B0.3e,C0.3e,Cd0.0e,Cd0.6e \
    C0H_TAG=zk_g${g}_s$s $J -t 1 $D/zsK.jl > $lg 2>&1
grep -q ZK_DONE $lg && echo "LVK_DONE g$g s$s $(( $(date +%s) - t )) s" || echo "LVK g$g s$s FAIL: $(grep -m1 -i 'error\|assert' $lg | cut -c1-200)"
