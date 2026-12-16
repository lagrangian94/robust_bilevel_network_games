#!/usr/bin/env bash
# 2026-12-16 (사용자 "고쳐서 다시 시범"): SGB128 S 50 시범 (srv_s50_pilot.sh) 에서 생성기 LP 오류로 죽은 지리 13·2 를 다시 돌린다.
#   고친 것은 하나뿐이다. S 20 행 코드 (f24e730) 에 c1d6640 의 nz_belief_ccg_tree.jl (블록 생성기 LP 재시도: 처음 풀이가 OPTIMAL 이 아니면
#   실패 LP 를 MPS 로 남기고 기저 버리고 다시, 그래도 아니면 Presolve 0 + NumericFocus 3, 그래도 아니면 예전처럼 오류) 만 얹었다.
#   처음 풀이가 OPTIMAL 이면 예전과 같으므로 오류가 안 난 지리 1 (TL, 간격 266.9%) 은 다시 돌리지 않는다.
#   oracle 상한은 그대로 둔다 (S 50 에서 α-B&B 노드 하나의 이완이 S 20 의 30 배 넘게 비싸 상한을 올려도 간격이 안 줄고, S 20 행과 설정이 달라짐).
#   서버 worktree wt_s50 = f24e730 + c1d6640 의 nz_belief_ccg_tree.jl (커밋 안 한 수정 한 파일), 실행기 ~/rbng_runs/ccgbp_s50fix_srv.jl
#     (= ccgbp_s20_srv.jl 에서 root 만 wt_s50). 생성기 loc_tkp_s20.jl (Julia 1.11 해시 고정) 그대로. -t 12,1, TL 7,200 s, R 0.2, S 50, 시드 1.
#   한 번에 한 판 (다른 julia 가 없을 때 시작). 로그 ~/rbng_runs/s50q/bp17gc_s50fix_g<지리>.log, 기록 s50q/srv_s50_pilot2.out,
#   실패 LP 는 s50q/gen_dump (BCCG_GEN_DUMP).
set -u
W=$HOME/rbng_runs/s50q; mkdir -p "$W/gen_dump"; cd "$W" || exit 1
export GRB_LICENSE_FILE=$HOME/gurobi.lic
export BCCG_GEN_DUMP=$W/gen_dump
J=$HOME/.juliaup/bin/julia; SRC=$HOME/rbng_runs/ccgbp_s50fix_srv.jl; WT=$HOME/rbng_runs/wt_s50
[ "$(git -C $WT rev-parse --short=7 HEAD)" = "f24e730" ] || { echo "wt_s50 이 f24e730 이 아님"; exit 1; }
[ "$(git -C $WT status --short | tr -s ' ' | tr '\n' '|')" = "M nonzero_sum/nz_belief_ccg_tree.jl|" ] || { echo "wt_s50 수정이 nz_belief_ccg_tree.jl 하나가 아님"; exit 1; }
[ "$(git -C $WT diff c1d6640 -- nonzero_sum/nz_belief_ccg_tree.jl | wc -l)" -eq 0 ] || { echo "wt_s50 의 nz_belief_ccg_tree.jl 이 c1d6640 과 다름"; exit 1; }
[ "$(diff $HOME/rbng_runs/ccgbp_s20_srv.jl $SRC | grep -c '^>')" -eq 1 ] || { echo "실행기 사본이 root 한 줄만 다른 게 아님"; exit 1; }
others() { ps -eo args | grep -E "bin/julia" | grep -vE "ccgbp_s50fix_srv|grep" | wc -l; }
waitidle() { local ok=0 t0=$(date +%s); while [ $ok -lt 2 ]; do if [ "$(others)" -eq 0 ]; then ok=$((ok+1)); else ok=0; fi; [ $ok -ge 2 ] || sleep 60; done; local w=$(( $(date +%s) - t0 )); [ $w -gt 120 ] && echo "   (다른 julia 끝날 때까지 ${w}s 기다림, $(date +%m-%d_%H:%M))"; return 0; }
run() {
    local tag=$1; shift; waitidle
    ( while true; do cut -d" " -f1 /proc/loadavg >> "$tag.load"; sleep 60; done ) & local smp=$!
    env "$@" $J -t 12,1 $SRC > "$tag.log" 2>&1; local ec=$?; kill $smp 2>/dev/null
    echo "== $tag EXIT $ec $(date +%m-%d_%H:%M) 부하 $(awk '{s+=$1; if($1>m)m=$1} END{printf "최대 %.1f 평균 %.1f (%d 번)", m, s/NR, NR}' "$tag.load")"
    grep -E "^RESULT" "$tag.log" | cut -c1-320
    grep -E "생성기 재시도" "$tag.log" | cut -c1-240
}
echo "시작 $(date +%m-%d_%H:%M) 지리 13 2, S 50, TL 7200, worktree wt_s50 = f24e730 + c1d6640 생성기 재시도"
for g in 13 2; do run bp17gc_s50fix_g$g GEO=$g S=50 TL=7200; done
echo "PILOT2 DONE $(date +%m-%d_%H:%M)"
