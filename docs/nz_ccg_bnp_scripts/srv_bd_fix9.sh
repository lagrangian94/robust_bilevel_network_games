#!/usr/bin/env bash
# 2026-12-15 (사용자 "고치고 세 판 다시"): 표 3 각주 † 의 지리 Benders 칸에서 오류·틀린 최적으로 끝난 세 판을 고친 코드로 다시.
#   고친 곳 (저장소 main, 서버 worktree wt_nested 를 그 커밋으로 옮김):
#     nz_omega.jl  nz_solve!: belief LP 비유계 보고 → Gurobi 모형을 버리고 새로 만들어 dual simplex (_nz_resolve_fresh!), Method 는 결과를 다 읽은 뒤 복원
#     nz_benders.jl _nz_lp_cut!: MW cut 은 x̄ 값이 z 의 양쪽 허용오차 안일 때만, 버리면 x̄ 해 복원 풀이의 상태·값 확인 (다르면 새 모형 재풀이, 그래도 다르면 오류)
#   판: 지리 9 r 0.3 (bdfix8 반복 1,748 에서 0 cut, 진단 v3 에서 belief LP 비유계 보고), 지리 1 r 0.2 (bdfix8 반복 1,917 에서 0 cut),
#       지리 5 r 0.2 (예전 코드 wt_s20 TL 3,600 s 판이 반복 189 에서 belief LP DUAL_INFEASIBLE 로 죽음).
#   설정은 srv_bd_fix8.sh 1 부와 같음: 서버 cykim, 한 번에 한 판, -t 12,1, LT_WORKERS 11, S 10, λᵁ 10⁴, TL 3,600 s, 허용오차 0.5%, belief cut 켬.
#   로그 ~/rbng_runs/bdfix9. 사용: bash srv_bd_fix9.sh <커밋>
set -u
RB=$HOME/rbng_runs; W=$RB/bdfix9; mkdir -p "$W"; cd "$W" || exit 1
export GRB_LICENSE_FILE=$HOME/gurobi.lic
J=$HOME/.juliaup/bin/julia; WT=$RB/wt_nested
want=${1:?커밋을 인자로}
[ "$(git -C $WT rev-parse --short=7 HEAD)" = "${want:0:7}" ] || { echo "wt_nested 가 $want 가 아님"; exit 1; }
grep -q "_nz_resolve_fresh!" $WT/nonzero_sum/nz_omega.jl || { echo "nz_omega.jl 에 수정 없음"; exit 1; }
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
    grep -cE "belief LP 재풀이|MW cut 버림|x̄ 해 복원 재풀이" "$tag.log" | sed 's/^/   새 검사 출력 줄 수 /'
}

echo "시작 $(date +%m-%d_%H:%M) 코드 [$CODE]"
for gr in "9 0.3" "1 0.2" "5 0.2"; do
    set -- $gr; g=$1; r=$2
    run loc_g${g}_r${r}_bdfix9 LT_G=$g LT_S=10 LT_SEEDS=1 LT_MODEL=coupled LT_R=$r LT_LAMBDA=1e4 LT_TL=3600 LT_WORKERS=11
done
echo "FIX9 DONE $(date +%m-%d_%H:%M)"
