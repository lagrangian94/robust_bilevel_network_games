#!/usr/bin/env bash
# 2026-12-15 (사용자 "a" = 표 3 각주 † 의 지리 Benders 8 판): 원고 tab:computational 의 지리 Benders 칸 (S 10, λᵁ 10⁴, TL 3,600 s) 을 고르게 만든다.
#   1 부 (수정 코드, 3 판): 예전 판이 오류·틀린 최적으로 끝난 판. 지리 1 r 0.2 (belief LP DUAL_INFEASIBLE), 지리 5 r 0.3 (같음),
#     지리 9 r 0.3 (마스터 수치로 x = {} 를 Optimal 로 냄). 코드 = 서버 worktree wt_nested (c1d6640: 1f04598 마스터 cut 계수 조임·상태 검사·
#     objective_bound 하한, 1236de0 belief LP dual simplex 재시도, b35f87c 반응 프리솔브 마감·max_iter 10^7 포함).
#     사본 = run_loc_tkp.jl 에서 두 줄 (root, loc_tkp → loc_tkp_s20_nested.jl). loc_tkp_s20_nested.jl = srv_src/loc_tkp_s20.jl (시드 hash 를
#     Julia 1.11 값으로 고정, 예전 판과 같은 인스턴스) 의 wt_s20 경로를 wt_nested 로 바꾼 것.
#   2 부 (예전 코드, 5 판): 지리 2~6 r 0.2 는 TL 1,800 s 로 돌았다 (다른 지리는 3,600 s). 예전 큐 srv_bd_s10_queue.sh 를 TL=3600 으로 그대로
#     부른다 (코드 wt_s20 f24e730, 같은 r 0.2 칸의 지리 7~15 와 같음). 로그 bdq/bd_s10_g<지리>_tl3600.
#   공통: 서버 cykim, 한 번에 한 판, -t 12,1, LT_WORKERS 11, 허용오차 0.5%, belief cut 켬 (run_loc_tkp.jl 기본). 1 부 로그 ~/rbng_runs/bdfix8.
#   사용: bash srv_bd_fix8.sh
set -u
RB=$HOME/rbng_runs; W=$RB/bdfix8; mkdir -p "$W"; cd "$W" || exit 1
export GRB_LICENSE_FILE=$HOME/gurobi.lic
J=$HOME/.juliaup/bin/julia; WT=$RB/wt_nested
GEN=$RB/srv_src/loc_tkp_s20_nested.jl
sed -e "s|/home/swkim/rbng_runs/wt_s20/nonzero_sum|$WT/nonzero_sum|g" $RB/srv_src/loc_tkp_s20.jl > $GEN
[ "$(diff $WT/nonzero_sum/loc_tkp.jl $GEN | grep -c "^>")" -eq 4 ] || { echo "생성기 사본 실패 (바뀐 줄이 4 개가 아님)"; exit 1; }
SRC=$W/run_loc_tkp_fix_srv.jl
sed -e "s|^root = dirname(@__DIR__)|root = \"$WT\"|" \
    -e "s|^include(joinpath(root, \"nonzero_sum\", \"loc_tkp.jl\")); include|include(\"$GEN\"); include|" $WT/nonzero_sum/run_loc_tkp.jl > $SRC
[ "$(diff $WT/nonzero_sum/run_loc_tkp.jl $SRC | grep -c "^>")" -eq 2 ] || { echo "Benders 사본 실패 (바뀐 줄이 2 개가 아님)"; exit 1; }
CODE="wt_nested $(git -C $WT log --oneline -1 | cut -c1-7) 수정 $(git -C $WT status --short | wc -l)"

run() {
    local tag=$1; shift
    while pgrep -u "$USER" -x julia > /dev/null; do sleep 60; done
    ( while true; do cut -d" " -f1 /proc/loadavg >> "$tag.load"; sleep 60; done ) & local smp=$!
    env "$@" $J -t 12,1 $SRC > "$tag.log" 2>&1; local ec=$?; kill $smp 2>/dev/null
    echo "== $tag EXIT $ec $(date +%m-%d_%H:%M) 부하 $(awk '{s+=$1; if($1>m)m=$1} END{printf "최대 %.1f 평균 %.1f (%d 번)", m, s/NR, NR}' "$tag.load")"
    grep -E "^RESULT" "$tag.log" | cut -c1-360
}

echo "1 부 시작 $(date +%m-%d_%H:%M) 코드 [$CODE]"
for gr in "1 0.2" "5 0.3" "9 0.3"; do
    set -- $gr; g=$1; r=$2
    run loc_g${g}_r${r}_bdfix LT_G=$g LT_S=10 LT_SEEDS=1 LT_MODEL=coupled LT_R=$r LT_LAMBDA=1e4 LT_TL=3600 LT_WORKERS=11
done
echo "1 부 끝 $(date +%m-%d_%H:%M), 2 부 (예전 큐, TL 3600, 지리 2~6 r 0.2) 시작"
TL=3600 bash $RB/srv_bd_s10_queue.sh 2 3 4 5 6
echo "FIX8 DONE $(date +%m-%d_%H:%M)"
