#!/usr/bin/env bash
# 2026-11-30 (사용자 "일단 시드큐 돌려바 서버컴에서"): S = 20 15 지리 B&P 회귀를 수요 시나리오 시드 2~4 로 넓힘 (시드 1 = srv_s20reg_queue.sh, md 11.36). 서버 cykim, 한 번에 하나.
#   코드 = 서버 worktree ~/rbng_runs/wt_s20 (이 스크립트를 넣은 커밋) 의 ccgbp.jl 에서 root·loc_tkp 줄만 바꾼 사본 ~/rbng_runs/ccgbp_s20_srv.jl.
#     ccgbp.jl 은 시드 1 판 (f43c79b) 과 SEED 환경 변수만 다름. loc_tkp_s20.jl 은 시드 1~4 의 Julia 1.11 hash 값을 표로 가짐 (이 컴퓨터 Julia 1.11.2 로 계산,
#     지리 1·2·14 × 시드 1~4 인스턴스가 이 컴퓨터와 같음을 확인).
#   설정은 시드 1 판과 같음: -t 12,1, TL 7,200 s, 나머지 ccgbp 기본값. 로그 bp17gc_s20_g<지리>_seed<시드>, 작업 폴더 ~/rbng_runs/s20q.
#   지리마다 시작 전에 다른 julia 가 없을 때까지 기다리고 (60 s 간격 두 번 연속 없음), 도는 동안 1 분 부하를 60 s 마다 기록.
#   사용: bash srv_s20seed_queue.sh "2 3 4" 지리 ...   (시드 바깥 고리, 지리 안쪽 고리)
set -u
W=$HOME/rbng_runs/s20q; mkdir -p "$W"; cd "$W" || exit 1
export GRB_LICENSE_FILE=$HOME/gurobi.lic
J=$HOME/.juliaup/bin/julia; SRC=$HOME/rbng_runs/ccgbp_s20_srv.jl
[ $# -ge 2 ] || { echo "시드 목록과 지리를 주세요"; exit 1; }
SEEDS=$1; shift
others() { ps -eo args | grep -E "bin/julia" | grep -vE "ccgbp_s20_srv|grep" | wc -l; }
waitidle() { local ok=0 t0=$(date +%s); while [ $ok -lt 2 ]; do if [ "$(others)" -eq 0 ]; then ok=$((ok+1)); else ok=0; fi; [ $ok -ge 2 ] || sleep 60; done; local w=$(( $(date +%s) - t0 )); [ $w -gt 120 ] && echo "   (다른 julia 끝날 때까지 ${w}s 기다림, $(date +%m-%d_%H:%M))"; return 0; }
run() {
    local tag=$1; shift; waitidle
    ( while true; do cut -d" " -f1 /proc/loadavg >> "$tag.load"; sleep 60; done ) & local smp=$!
    env "$@" $J -t 12,1 $SRC > "$tag.log" 2>&1; local ec=$?; kill $smp 2>/dev/null
    echo "== $tag EXIT $ec $(date +%m-%d_%H:%M) 부하 $(awk '{s+=$1; if($1>m)m=$1} END{printf "최대 %.1f 평균 %.1f (%d 번)", m, s/NR, NR}' "$tag.load")"
    grep -E "^RESULT" "$tag.log" | cut -c1-320
}
echo "시작 $(date +%m-%d_%H:%M) 시드 $SEEDS 지리 $*, worktree $(git -C $HOME/rbng_runs/wt_s20 log --oneline -1 | cut -c1-7) $(git -C $HOME/rbng_runs/wt_s20 status --short | wc -l) 개 수정"
for sd in $SEEDS; do
    for g in "$@"; do run bp17gc_s20_g${g}_seed$sd GEO=$g S=20 TL=7200 SEED=$sd; done
    echo "SEED $sd DONE $(date +%m-%d_%H:%M)"
done
echo "QUEUE DONE $(date +%m-%d_%H:%M)"
