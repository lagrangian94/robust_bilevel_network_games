#!/usr/bin/env bash
# 2026-12-16 (사용자 "입지 sgb128 S=50 일단 우리꺼로 해보긴 할래?" → "시범세판"): 표 4 의 SGB128 S 50 칸 ("--") 을 Ours 로 채울지 보려고 지리 셋만 먼저.
#   지리: 13 (S 20 에서 쉬움, 817 s), 1 (중간, 2,133 s), 2 (S 20 에서 TL, 간격 5.56%). 시드 1.
#   코드·설정은 S 20 행 (srv_s20reg_queue.sh·srv_s20seed_queue.sh) 과 같음: 서버 worktree wt_s20 (f24e730) 의 ccgbp.jl 사본 ~/rbng_runs/ccgbp_s20_srv.jl
#     (생성기 loc_tkp_s20.jl = Julia 1.11 해시 고정, 시드 1~4), -t 12,1, TL 7,200 s, R 0.2, 나머지 ccgbp 기본값. S 만 20 → 50.
#   지리 인스턴스는 S 마다 시나리오를 새로 뽑는다 (겹침 묶음 S_pool 은 무작위 L 인스턴스에만 있음). 그래서 S 50 은 S 20 의 시나리오를 포함하지 않는다.
#   서버 cykim, 한 번에 한 판 (다른 julia 가 없을 때 시작). 로그 ~/rbng_runs/s50q/bp17gc_s50_g<지리>.log, 기록 s50q/srv_s50_pilot.out.
set -u
W=$HOME/rbng_runs/s50q; mkdir -p "$W"; cd "$W" || exit 1
export GRB_LICENSE_FILE=$HOME/gurobi.lic
J=$HOME/.juliaup/bin/julia; SRC=$HOME/rbng_runs/ccgbp_s20_srv.jl
[ "$(git -C $HOME/rbng_runs/wt_s20 rev-parse --short=7 HEAD)" = "f24e730" ] || { echo "wt_s20 이 f24e730 이 아님"; exit 1; }
[ "$(git -C $HOME/rbng_runs/wt_s20 status --short | wc -l)" -eq 0 ] || { echo "wt_s20 에 수정 있음"; exit 1; }
others() { ps -eo args | grep -E "bin/julia" | grep -vE "ccgbp_s20_srv|grep" | wc -l; }
waitidle() { local ok=0 t0=$(date +%s); while [ $ok -lt 2 ]; do if [ "$(others)" -eq 0 ]; then ok=$((ok+1)); else ok=0; fi; [ $ok -ge 2 ] || sleep 60; done; local w=$(( $(date +%s) - t0 )); [ $w -gt 120 ] && echo "   (다른 julia 끝날 때까지 ${w}s 기다림, $(date +%m-%d_%H:%M))"; return 0; }
run() {
    local tag=$1; shift; waitidle
    ( while true; do cut -d" " -f1 /proc/loadavg >> "$tag.load"; sleep 60; done ) & local smp=$!
    env "$@" $J -t 12,1 $SRC > "$tag.log" 2>&1; local ec=$?; kill $smp 2>/dev/null
    echo "== $tag EXIT $ec $(date +%m-%d_%H:%M) 부하 $(awk '{s+=$1; if($1>m)m=$1} END{printf "최대 %.1f 평균 %.1f (%d 번)", m, s/NR, NR}' "$tag.load")"
    grep -E "^RESULT" "$tag.log" | cut -c1-320
}
echo "시작 $(date +%m-%d_%H:%M) 지리 13 1 2, S 50, TL 7200, worktree $(git -C $HOME/rbng_runs/wt_s20 log --oneline -1 | cut -c1-7)"
for g in 13 1 2; do run bp17gc_s50_g$g GEO=$g S=50 TL=7200; done
echo "PILOT DONE $(date +%m-%d_%H:%M)"
