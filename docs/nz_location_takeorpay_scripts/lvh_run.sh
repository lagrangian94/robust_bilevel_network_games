#!/bin/bash
# lvh_run.sh <g> <s> (2026-12-03, ledger 4.40, as 4.37): near true distributions, zeta = 0, gamma = 30 and 100, on the server rerun's final decisions (sel_dwps3g),
#   zsW.jl with seed base 9696 (as 4.37, the cell seed hashes the grid position), worlds K, rho 1 / 0.75 / 0.5 / 0, M 100.  Output geo/zsfin_h.
g=$1; s=$2
R=/home/swkim/rbng_runs/locval/repo; D=$R/docs/nz_location_takeorpay_scripts; SPD=$D/recover/scratch_old
J=/home/swkim/.julia/juliaup/julia-1.13.1+0.x64.linux.gnu/bin/julia
envs=$(grep "^dwps3 " $D/scr_cfg.txt | cut -d' ' -f2-)
cd $SPD || exit 1; eval "export $(python3 -I geo/pick_cities.py $g)"; mkdir -p geo/zsfin_h
lg=$SPD/geo/zsfin_h/zh_g${g}_s$s.log; grep -q ZS_DONE $lg 2>/dev/null && exit 0
t=$(date +%s)
env $envs ZS_CFG=dwps3g ZS_GAMMA=30,100 ZS_ZETA=0 ZS_SEEDBASE=9696 ZS_M=100 FB_G=$g ON_SEED=$s C0H_SEED=$s ZS_OUT=zsfin_h \
    ZS_MODELS=N,D0.1,D0.2,D0.3,B0.1e,B0.2e,B0.3e,C0.1e,C0.2e,C0.3e,Cd0.0e,Cd0.6e ZS_RHO=1,0.75,0.5,0 C0H_TAG=zh_g${g}_s$s $J -t 1 $D/zsW.jl > $lg 2>&1
grep -q ZS_DONE $lg && echo "LVH_DONE g$g s$s $(( $(date +%s) - t )) s" || echo "LVH g$g s$s FAIL: $(grep -m1 -i 'error\|assert' $lg | cut -c1-200)"
