#!/usr/bin/env bash
# 2026-12-17 (사용자 "고치고 지리 2 다시"): SGB128 S 50 시범 3, 지리 2 만. 시범 2 에서 c1d6640 재시도로도 생성기 LP 가 INFEASIBLE 이었던 판.
#   원인은 belief d 의 음수 잡음 (d_s = −4.11e-12 → pd 상한 음수, 쌍대 행 우변 양수, 정확한 산술로도 실행 불가능). adc9094 가 블록을 만들 때
#   −1e-9 이상인 음수를 0 으로 둔다 (_bccg_clean_d, 그보다 작으면 오류).
#   서버 worktree wt_s50 = f24e730 (S 20 행 코드) + adc9094 의 nz_belief_ccg.jl·nz_belief_ccg_tree.jl (c1d6640 재시도 + 음수 잡음 정리, 커밋 안 한 수정 두 파일).
#   실행기 ~/rbng_runs/ccgbp_s50fix_srv.jl (= ccgbp_s20_srv.jl 에서 root 만 wt_s50), 생성기 loc_tkp_s20.jl 그대로. -t 12,1, TL 7,200 s, R 0.2, S 50, 시드 1.
#   로그 ~/rbng_runs/s50q/bp17gc_s50fix3_g2.log, 기록 s50q/srv_s50_pilot3.out, 실패 LP 는 s50q/gen_dump.
set -u
W=$HOME/rbng_runs/s50q; mkdir -p "$W/gen_dump"; cd "$W" || exit 1
export GRB_LICENSE_FILE=$HOME/gurobi.lic
export BCCG_GEN_DUMP=$W/gen_dump
J=$HOME/.juliaup/bin/julia; SRC=$HOME/rbng_runs/ccgbp_s50fix_srv.jl; WT=$HOME/rbng_runs/wt_s50
[ "$(git -C $WT rev-parse --short=7 HEAD)" = "f24e730" ] || { echo "wt_s50 이 f24e730 이 아님"; exit 1; }
[ "$(git -C $WT status --short | tr -s " " | tr "\n" "|")" = "M nonzero_sum/nz_belief_ccg.jl|M nonzero_sum/nz_belief_ccg_tree.jl|" ] || { echo "wt_s50 수정이 두 파일이 아님"; exit 1; }
[ "$(git -C $WT diff adc9094 -- nonzero_sum/nz_belief_ccg.jl nonzero_sum/nz_belief_ccg_tree.jl | wc -l)" -eq 0 ] || { echo "wt_s50 의 두 파일이 adc9094 와 다름"; exit 1; }
[ "$(diff $HOME/rbng_runs/ccgbp_s20_srv.jl $SRC | grep -c '^>')" -eq 1 ] || { echo "실행기 사본이 root 한 줄만 다른 게 아님"; exit 1; }
others() { ps -eo args | grep -E "bin/julia" | grep -vE "ccgbp_s50fix_srv|grep" | wc -l; }
waitidle() { local ok=0 t0=$(date +%s); while [ $ok -lt 2 ]; do if [ "$(others)" -eq 0 ]; then ok=$((ok+1)); else ok=0; fi; [ $ok -ge 2 ] || sleep 60; done; local w=$(( $(date +%s) - t0 )); [ $w -gt 120 ] && echo "   (다른 julia 끝날 때까지 ${w}s 기다림, $(date +%m-%d_%H:%M))"; return 0; }
run() {
    local tag=$1; shift; waitidle
    ( while true; do cut -d" " -f1 /proc/loadavg >> "$tag.load"; sleep 60; done ) & local smp=$!
    env "$@" $J -t 12,1 $SRC > "$tag.log" 2>&1; local ec=$?; kill $smp 2>/dev/null
    echo "== $tag EXIT $ec $(date +%m-%d_%H:%M) 부하 $(awk '{s+=$1; if($1>m)m=$1} END{printf "최대 %.1f 평균 %.1f (%d 번)", m, s/NR, NR}' "$tag.load")"
    grep -E "^RESULT" "$tag.log" | cut -c1-320
    grep -E "생성기 재시도|belief d 에 음수" "$tag.log" | cut -c1-240
}
echo "시작 $(date +%m-%d_%H:%M) 지리 2, S 50, TL 7200, worktree wt_s50 = f24e730 + adc9094 (생성기 재시도 + d 음수 잡음 정리)"
run bp17gc_s50fix3_g2 GEO=2 S=50 TL=7200
echo "PILOT3 DONE $(date +%m-%d_%H:%M)"
