#!/bin/bash
# lvx_eval.sh <g> <s> (2026-12-19, 사용자 "r 0.2 지금 평가"): 입지 가치 실험 평가 (zsW.jl) 를 r 0.2 정확 결정으로 다시. 코드는 그대로, 입력 결정 파일만 새로:
#   geo/dw/sel_lvx02_g<g>_s<s>.csv (lvx_prep.py 가 만듦. N 은 sel_dwps3g 그대로, C0.2x·B0.2x 는 기존 평가에 없는 정확 결정).
#   주 격자: lv_run.sh 12 단계와 같은 인자 (γ 0.1~10 × ζ 다섯, 씨앗 9595, M 100, ρ 1·0.75·0.5·0), 출력 geo/zsfin_x.
#   γ 30·100 격자: lvh_run.sh 와 같은 인자 (ζ 0, 씨앗 9696), 출력 geo/zsfin_hx.
#   평가 표본은 (씨앗, g, s, 격자 위치) 로만 정해지고 결정과 무관하므로, 같이 평가한 N 의 값이 기존 zsfin·zsfin_h 와 같아야 한다 (모으는 쪽에서 확인).
g=$1; s=$2
R=/home/swkim/rbng_runs/locval/repo; D=$R/docs/nz_location_takeorpay_scripts; SPD=$D/recover/scratch_old
J=/home/swkim/.julia/juliaup/julia-1.13.1+0.x64.linux.gnu/bin/julia
envs=$(grep "^dwps3 " $D/scr_cfg.txt | cut -d' ' -f2-)
cd $SPD || exit 1; eval "export $(python3 -I geo/pick_cities.py $g)"; mkdir -p geo/zsfin_x geo/zsfin_hx
[ -f geo/dw/sel_lvx02_g${g}_s$s.csv ] || { echo "LVX g$g s$s 입력 없음"; exit 1; }
COM="ZS_CFG=lvx02 ZS_M=100 FB_G=$g ON_SEED=$s C0H_SEED=$s ZS_MODELS=N,C0.2x,B0.2x ZS_RHO=1,0.75,0.5,0"
t=$(date +%s)
for run in "zsfin_x zx ZS_GAMMA=0.1,0.3,0.5,1,3,10 ZS_SEEDBASE=9595" "zsfin_hx zhx ZS_GAMMA=30,100 ZS_ZETA=0 ZS_SEEDBASE=9696"; do
    set -- $run; out=$1; pre=$2; shift 2; lg=geo/$out/${pre}_g${g}_s$s.log
    grep -q ZS_DONE $lg 2>/dev/null && continue
    env $envs $COM "$@" ZS_OUT=$out C0H_TAG=${pre}_g${g}_s$s $J -t 1 $D/zsW.jl > $lg 2>&1
    grep -q ZS_DONE $lg || { echo "LVX g$g s$s FAIL at $out: $(grep -m1 -i 'error\|assert' $lg | cut -c1-200)"; exit 1; }
done
echo "LVX_DONE g$g s$s $(( $(date +%s) - t )) s"
