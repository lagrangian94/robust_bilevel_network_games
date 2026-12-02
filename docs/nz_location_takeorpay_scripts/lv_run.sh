#!/bin/bash
# lv_run.sh <g> <s> (2026-12-02, ledger 4.40): the location value pipeline for one instance on the server (Julia 1.13 instances), original scripts in the
#   order of ledger 4.24 -> 4.26 -> 4.31 -> 4.34 -> 4.35 -> 4.36 -> evaluation, paths rewritten to the server copy (recover/scratch_old = the old scratchpad).
#   1 dwLeanB (dwps3: N, D0.1-0.3, B0.1-0.2 on candidates)  2 coupW (C r 0.1 on candidates)  3 dwB3W (B0.3)  4 coupWE C0.2, C0.3  5 merge x
#   6 coupWE Cd0.0, Cd0.6 (r 0.3)  7 merge d  8 coupX (C0.1e-0.3e, no candidate restriction)  9 merge e  10 coupY (B0.1e-0.3e, Cd0.0e, Cd0.6e)  11 merge g
#   12 zsW (worlds K, rho 1, 0.75, 0.5, 0)  13 zsD (truth only)  14 mechW (hedging analysis).  Each step is skipped when its log already has the done mark.
g=$1; s=$2
R=/home/swkim/rbng_runs/locval/repo; D=$R/docs/nz_location_takeorpay_scripts; SPD=$D/recover/scratch_old; W=$SPD/geo/dw
J=/home/swkim/.julia/juliaup/julia-1.13.1+0.x64.linux.gnu/bin/julia
envs=$(grep "^dwps3 " $D/scr_cfg.txt | cut -d' ' -f2-)
cd $SPD || exit 1; eval "export $(python3 -I geo/pick_cities.py $g)"; mkdir -p $W geo/zsfin geo/zsfin_d geo/mechfin
T0=$(date +%s)
step() {   # step <log> <done mark> <script> [env ...]
    local lg=$1 mark=$2 sc=$3; shift 3
    grep -q "$mark" "$lg" 2>/dev/null && return 0
    local t=$(date +%s); env $envs "$@" $J -t 1 "$sc" > "$lg" 2>&1
    grep -q "$mark" "$lg" || { echo "LV g$g s$s FAIL at $(basename $lg): $(grep -m1 -i 'error\|assert' $lg | cut -c1-200)"; exit 1; }
    echo "LV g$g s$s $(basename $lg .log) $(( $(date +%s) - t )) s"
}
merge() { python3 -I $D/lv_merge.py $1 $g $s $W > $W/merge_$1_g${g}_s$s.log 2>&1 || { echo "LV g$g s$s FAIL at merge $1: $(tail -1 $W/merge_$1_g${g}_s$s.log)"; exit 1; }; }
MODS=N,D0.1,D0.2,D0.3,B0.1e,B0.2e,B0.3e,C0.1e,C0.2e,C0.3e,Cd0.0e,Cd0.6e
step $W/dw_dwps3_g${g}_s$s.log DW_DONE $D/dwLeanB.jl C0H_SEED=$s C0H_TAG=dwps3_g${g}_s$s
step $W/cp_dwps3_g${g}_s$s.log CP_DONE $D/coupW.jl CP_CFG=dwps3 FB_G=$g C0H_SEED=$s C0H_TAG=cp_dwps3_g${g}_s$s
step $W/b3_dwps3_g${g}_s$s.log B3_DONE $D/dwB3W.jl FB_G=$g C0H_SEED=$s C0H_TAG=b3_dwps3_g${g}_s$s
for le in C0.2:0.2 C0.3:0.3; do lab=${le%:*}; eps=${le#*:}
    step $W/cpx_${lab}_g${g}_s$s.log CP_DONE $D/coupWE.jl CP_CFG=dwps3 CP_LAB=$lab CP_EH=$eps CP_ET=$eps FB_G=$g C0H_SEED=$s C0H_TAG=cpx_${lab}_g${g}_s$s; done
merge x
for ld in Cd0.0:0.0 Cd0.6:0.6; do lab=${ld%:*}; dl=${ld#*:}
    step $W/cpx_${lab}_g${g}_s$s.log CP_DONE $D/coupWE.jl CP_CFG=dwps3 CP_LAB=$lab CP_EH=0.3 CP_ET=0.3 CP_DL=$dl FB_G=$g C0H_SEED=$s C0H_TAG=cpx_${lab}_g${g}_s$s; done
merge d
step $W/cpe_dwps3_g${g}_s$s.log CX_DONE $D/coupX.jl CP_CFG=dwps3 CX_RUNS=C0.1,C0.2,C0.3 FB_G=$g C0H_SEED=$s C0H_TAG=cpe_g${g}_s$s
merge e
step $W/cpy_dwps3_g${g}_s$s.log CY_DONE $D/coupY.jl CP_CFG=dwps3 FB_G=$g C0H_SEED=$s C0H_TAG=cpy_g${g}_s$s
merge g
ZA="ZS_CFG=dwps3g ZS_GAMMA=0.1,0.3,0.5,1,3,10 ZS_SEEDBASE=9595 ZS_M=100 FB_G=$g ON_SEED=$s C0H_SEED=$s"
step $SPD/geo/zsfin/zs_g${g}_s$s.log ZS_DONE $D/zsW.jl $ZA ZS_OUT=zsfin ZS_MODELS=$MODS ZS_RHO=1,0.75,0.5,0 C0H_TAG=zs_g${g}_s$s
step $SPD/geo/zsfin_d/zd_g${g}_s$s.log ZD_DONE $D/zsD.jl $ZA ZS_OUT=zsfin_d ZS_MODELS=$MODS C0H_TAG=zd_g${g}_s$s
step $SPD/geo/mechfin/mech_g${g}_s$s.log MECH_DONE $D/mechW.jl $ZA ZS_OUT=mechfin ZS_MODELS=N,D0.1,D0.2,D0.3,B0.1e,B0.2e,B0.3e,C0.1e,C0.2e,C0.3e C0H_TAG=mech_g${g}_s$s
echo "LV_DONE g$g s$s $(( $(date +%s) - T0 )) s"
