#!/usr/bin/env bash
# 2026-12-18 (사용자 "50개부터 구로비 돌려서는 어캐되는지도 나중에 해보고", "지금걸어"): SGB128 S 50 을 Ours+G 로 돌린다.
#   Ours 시범 (srv_s50_pilot*.sh) 은 세 판 모두 TL 이고 원인이 α-B&B oracle 의 노드 처리량이었다 (comp_status 12-18).
#   같은 B&P 에 oracle 만 Gurobi NonConvex Ω (ORACLE=grb, GRB_CFG 빈 값) 로 바꾸면 어떻게 되는지 본다.
#   코드: 서버 worktree wt_orc50 = c62dccf (S 10 grb 판의 wt_orc 와 같음) + adc9094 의 nz_belief_ccg.jl·nz_belief_ccg_tree.jl
#     (c1d6640 생성기 LP 재시도 + adc9094 belief d 음수 잡음 정리, wt_s50 의 두 파일과 같음). 그 밖은 S 10 grb 판과 같다.
#   실행기 ~/rbng_runs/ccgbp_s50grb_srv.jl = ccgbp.jl 에서 root·loc_tkp 두 줄만 바꾼 사본 (radq/ccgbp_rad_grb.jl 과 root 한 줄만 다름).
#   생성기 loc_tkp_s20.jl (Julia 1.11 해시 고정). -t 16,1 (S 10 grb 판과 같음), TL 7,200 s (S 50 Ours 시범과 같음), R 0.2, S 50, 시드 1.
#   지리 13 → 1 → 2 (Ours 시범과 같은 순서), 한 번에 한 판 (다른 julia 가 없을 때 시작). 최대 6 시간.
#   로그 ~/rbng_runs/s50q/bp17grb_s50_g<지리>.log, 기록 s50q/srv_s50_grb.out, 실패 LP 는 s50q/gen_dump_grb (BCCG_GEN_DUMP).
set -u
W=$HOME/rbng_runs/s50q; mkdir -p "$W/gen_dump_grb"; cd "$W" || exit 1
export GRB_LICENSE_FILE=$HOME/gurobi.lic
export BCCG_GEN_DUMP=$W/gen_dump_grb
J=$HOME/.juliaup/bin/julia; SRC=$HOME/rbng_runs/ccgbp_s50grb_srv.jl; WT=$HOME/rbng_runs/wt_orc50
[ "$(git -C $WT rev-parse --short=7 HEAD)" = "c62dccf" ] || { echo "wt_orc50 이 c62dccf 가 아님"; exit 1; }
[ "$(git -C $WT status --short | tr -s ' ' | tr '\n' '|')" = "M nonzero_sum/nz_belief_ccg.jl|M nonzero_sum/nz_belief_ccg_tree.jl|" ] || { echo "wt_orc50 수정이 두 파일이 아님"; exit 1; }
[ "$(git -C $WT diff adc9094 -- nonzero_sum/nz_belief_ccg.jl nonzero_sum/nz_belief_ccg_tree.jl | wc -l)" -eq 0 ] || { echo "wt_orc50 의 두 파일이 adc9094 와 다름"; exit 1; }
[ "$(diff $WT/docs/nz_ccg_bnp_scripts/ccgbp.jl $SRC | grep -c '^>')" -eq 2 ] || { echo "실행기 사본이 두 줄만 다른 게 아님"; exit 1; }
others() { ps -eo args | grep -E "bin/julia" | grep -vE "ccgbp_s50grb_srv|grep" | wc -l; }
waitidle() { local ok=0 t0=$(date +%s); while [ $ok -lt 2 ]; do if [ "$(others)" -eq 0 ]; then ok=$((ok+1)); else ok=0; fi; [ $ok -ge 2 ] || sleep 60; done; local w=$(( $(date +%s) - t0 )); [ $w -gt 120 ] && echo "   (다른 julia 끝날 때까지 ${w}s 기다림, $(date +%m-%d_%H:%M))"; return 0; }
run() {
    local tag=$1; shift; waitidle
    ( while true; do cut -d" " -f1 /proc/loadavg >> "$tag.load"; sleep 60; done ) & local smp=$!
    env "$@" $J -t 16,1 $SRC > "$tag.log" 2>&1; local ec=$?; kill $smp 2>/dev/null
    echo "== $tag EXIT $ec $(date +%m-%d_%H:%M) 부하 $(awk '{s+=$1; if($1>m)m=$1} END{printf "최대 %.1f 평균 %.1f (%d 번)", m, s/NR, NR}' "$tag.load")"
    grep -E "^RESULT" "$tag.log" | cut -c1-320
    grep -E "생성기 재시도|음수" "$tag.log" | cut -c1-240
}
echo "시작 $(date +%m-%d_%H:%M) 지리 13 1 2, S 50, TL 7200, ORACLE grb, worktree wt_orc50 = c62dccf + adc9094 두 파일"
for g in 13 1 2; do run bp17grb_s50_g$g GEO=$g S=50 SEED=1 TL=7200 R=0.2 ORACLE=grb GRB_CFG= ; done
echo "GRB50 DONE $(date +%m-%d_%H:%M)"
