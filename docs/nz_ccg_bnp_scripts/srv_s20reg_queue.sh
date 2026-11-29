#!/usr/bin/env bash
# 2026-11-29 오후 (사용자 "응 넣고 진행해"): S = 20 15 지리 B&P 회귀를 이 컴퓨터와 서버 cykim 에 나눔. 이 파일 = 서버 몫 (한 번에 하나).
#   코드 = 저장소 ccgbp.jl (2026-11-29 수정판 + 생성기 복사) 를 서버 전용 worktree ~/rbng_runs/wt_s20 에 두고, root 와 loc_tkp 만 바꾼 사본 ~/rbng_runs/ccgbp_s20_srv.jl 로 실행.
#     loc_tkp_s20.jl = wt_s20 의 loc_tkp.jl 에서 시드 hash 만 Julia 1.11 값으로 고정 (서버 Julia 1.13 의 hash 가 달라 인스턴스가 바뀌는 문제, md 11.27 의 (1)).
#   이 컴퓨터와 맞추려고 -t 12,1 (서버 32 스레드 중 12). TL 7,200 s, 나머지는 ccgbp 기본값. 로그 이름 bp17gc_* (gc = 생성기 복사), 작업 폴더 ~/rbng_runs/s20q.
#   서버 공유 (13:48 에 zero-sum 실험실 둘이 16 스레드씩 시작): 지리마다 시작 전에 다른 julia 가 없을 때까지 기다림 (60 s 간격 두 번 연속 없음).
#     도는 동안 1 분 부하 (loadavg) 를 60 s 마다 재서 끝에 최대·평균을 찍음 → 다른 작업과 겹친 판은 시간 비교에서 표시.
#   사용: bash srv_s20reg_queue.sh 지리 ...
set -u
W=$HOME/rbng_runs/s20q; mkdir -p "$W"; cd "$W" || exit 1
export GRB_LICENSE_FILE=$HOME/gurobi.lic
J=$HOME/.juliaup/bin/julia; SRC=$HOME/rbng_runs/ccgbp_s20_srv.jl
[ $# -ge 1 ] || { echo "지리를 주세요"; exit 1; }
others() { ps -eo args | grep -E "bin/julia" | grep -vE "ccgbp_s20_srv|grep" | wc -l; }
waitidle() { local ok=0 t0=$(date +%s); while [ $ok -lt 2 ]; do if [ "$(others)" -eq 0 ]; then ok=$((ok+1)); else ok=0; fi; [ $ok -ge 2 ] || sleep 60; done; local w=$(( $(date +%s) - t0 )); [ $w -gt 120 ] && echo "   (다른 julia 끝날 때까지 ${w}s 기다림, $(date +%m-%d_%H:%M))"; return 0; }
run() {
    local tag=$1; shift; waitidle
    ( while true; do cut -d" " -f1 /proc/loadavg >> "$tag.load"; sleep 60; done ) & local smp=$!
    env "$@" $J -t 12,1 $SRC > "$tag.log" 2>&1; local ec=$?; kill $smp 2>/dev/null
    echo "== $tag EXIT $ec $(date +%m-%d_%H:%M) 부하 $(awk '{s+=$1; if($1>m)m=$1} END{printf "최대 %.1f 평균 %.1f (%d 번)", m, s/NR, NR}' "$tag.load")"
    grep -E "^RESULT" "$tag.log" | cut -c1-320
}
echo "시작 $(date +%m-%d_%H:%M) 지리 $*, worktree $(git -C $HOME/rbng_runs/wt_s20 log --oneline -1 | cut -c1-7) $(git -C $HOME/rbng_runs/wt_s20 status --short | wc -l) 개 수정"
for g in "$@"; do run bp17gc_s20_g$g GEO=$g S=20 TL=7200; done
echo "QUEUE DONE $(date +%m-%d_%H:%M)"
