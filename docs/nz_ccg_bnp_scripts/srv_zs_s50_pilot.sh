#!/usr/bin/env bash
# 2026-12-12 밤 (사용자 "권장안대로"): zero-sum S = 50 시범. 본 판을 정하기 전에 Ours (abb) 두 판으로 S = 50 이 1 시간 안에 풀리는지 본다.
#   γ = 2 (주 표), S = 50, r = 0.2, 시드 42, 망 grid5x5 (작은 망)·sioux_falls (S = 20 에서 oracle 병목이던 망).
#   설정·코드·스레드·로그 이름은 srv_zs_rad_queue.sh 와 같다 (wt_zs b35f87c, TV ε̂ = ε̃ = r ∩ 상자 r/√S, δ = r/3, β = 0.4,
#   λᵁ = 10⁴, TL 3,600 s, 허용오차 0.5%, abb -t 12,1).
#   출력: ~/rbng_runs/zs_rad, 로그 zs_<망>_s42_g2_S50_r0.2_abb.log (+ .load). RESULT 줄이 있는 로그는 건너뛴다.
#   사용: bash srv_zs_s50_pilot.sh
set -u
RB=$HOME/rbng_runs; WT=$RB/wt_zs; D=$WT/docs/nz_ccg_bnp_scripts
W=$RB/zs_rad; mkdir -p "$W"; cd "$W" || exit 1
export GRB_LICENSE_FILE=$HOME/gurobi.lic
J=$HOME/.juliaup/bin/julia
PCROOT='C:/Users/user/robust_bilevel_network_games'
CODE="wt_zs $(git -C $WT log --oneline -1 | cut -c1-7) 수정 $(git -C $WT status --short | wc -l)"
SRC=$W/ccgbp_zs_rad.jl
PYTHONIOENCODING=utf-8 python3 "$D/gen_zs.py" "$SRC.tmp" > /dev/null || { echo "gen_zs.py 실패"; exit 1; }
sed -e "s|^root = \"$PCROOT\"|root = \"$WT\"|" "$SRC.tmp" > "$SRC"
[ "$(diff "$SRC.tmp" "$SRC" | grep -c "^>")" -eq 1 ] || { echo "B&P 사본 실패 (바뀐 줄이 1 개가 아님)"; exit 1; }
rm -f "$SRC.tmp"
echo "zero-sum S 50 시범 시작 $(date +%m-%d_%H:%M) 코드 [$CODE]"
for net in grid5x5 sioux_falls; do
    tag=zs_${net}_s42_g2_S50_r0.2_abb
    if grep -qaE "^RESULT" "$tag.log" 2>/dev/null; then echo "== $tag 건너뜀 (RESULT 있음)"; continue; fi
    ( while true; do cut -d" " -f1 /proc/loadavg >> "$tag.load"; sleep 60; done ) & smp=$!
    t0=$(date +%s)
    env NET=$net ZSEED=42 ZGAMMA=2 S=50 ZEPS=0.2 ZDELTA=0.0666666667 ZBOX=1 TL=3600 ORACLE=abb GRB_CFG= \
        $J -t 12,1 "$SRC" > "$tag.log" 2>&1; ec=$?; kill $smp 2>/dev/null
    echo "== $tag EXIT $ec $(date +%m-%d_%H:%M) 걸린 시간 $(( $(date +%s) - t0 )) s 부하 $(awk '{s+=$1; if($1>m)m=$1} END{if(NR) printf "최대 %.1f 평균 %.1f (%d 번)", m, s/NR, NR}' "$tag.load")"
    grep -aE "^RESULT" "$tag.log" | cut -c1-360
done
echo "S50 PILOT DONE $(date +%m-%d_%H:%M)"
