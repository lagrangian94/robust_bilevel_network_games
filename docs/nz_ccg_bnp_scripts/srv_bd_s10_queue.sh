#!/usr/bin/env bash
# 2026-12-01 (사용자 "서버에서 재기"): 입지 게임 Benders (원고 Algorithm 1 = nz_belief_menu_benders, run_loc_tkp.jl) 를 S = 10 15 지리에서 잰다.
#   목적: 계산 성능 표의 Benders 칸. B&P (ccgbp) 와 같은 인스턴스 = loc_tkp coupled r = 0.2 (δ = r/3), β = 0.4, 상자, 크기 200·300·400, N_B ≤ 3,
#     |X| = 8,464, 시드 1, λᵁ = 10⁴ (B&P 의 oracle λᵁ 와 같음). 방법은 run_loc_tkp.jl 기본 (local cut 먼저 60 s, α-B&B oracle bnb = :dr,
#     허용오차 0.5%, oracle gap 1e-3, 반응 정의역 프리솔브, belief cut 켬).
#   서버 cykim, 한 번에 하나, -t 12,1, LT_WORKERS = 11, TL 1,800 s. 코드 = 서버 worktree ~/rbng_runs/wt_s20 의 run_loc_tkp.jl 에서 세 줄만 바꾼 사본
#     ~/rbng_runs/run_loc_tkp_srv.jl (아래 sed 가 큐 시작 때 만듦): root, loc_tkp → loc_tkp_s20.jl (시드 hash 를 Julia 1.11 값으로 고정, md 11.38),
#     max_iter = 10^7 (run_loc_tkp.jl 은 max_iter 를 넘기지 않아 기본값 500 에서 멈춤: 12-01 첫 판이 지리 1 을 112 s 에 MaxIter 로 끝냄 → TL 만으로 끝나게).
#   지리마다 시작 전에 다른 julia 가 없을 때까지 기다리고, 도는 동안 1 분 부하 기록. 로그 bd_s10_g<지리>, 작업 폴더 ~/rbng_runs/bdq.
#   사용: bash srv_bd_s10_queue.sh 지리 ...   (TL 환경 변수, 기본 1800. 12-01 14:59 사용자 "남은 지리만 3600 으로" → TL=3600 으로 지리 7~15.
#     TL 이 1800 이 아니면 로그 이름에 _tl<TL> 을 붙임)
set -u
TL=${TL:-1800}; SFX=""; [ "$TL" = 1800 ] || SFX="_tl$TL"
W=$HOME/rbng_runs/bdq; mkdir -p "$W"; cd "$W" || exit 1
export GRB_LICENSE_FILE=$HOME/gurobi.lic
J=$HOME/.juliaup/bin/julia; SRC=$HOME/rbng_runs/run_loc_tkp_srv.jl
[ $# -ge 1 ] || { echo "지리를 주세요"; exit 1; }
sed -e "s|^root = dirname(@__DIR__)|root = \"$HOME/rbng_runs/wt_s20\"|" \
    -e "s|^include(joinpath(root, \"nonzero_sum\", \"loc_tkp.jl\")); include|include(\"$HOME/rbng_runs/srv_src/loc_tkp_s20.jl\"); include|" \
    -e "s|nworkers=nw, time_limit=TL,|nworkers=nw, time_limit=TL, max_iter=10^7,|" $HOME/rbng_runs/wt_s20/nonzero_sum/run_loc_tkp.jl > $SRC
[ "$(diff $HOME/rbng_runs/wt_s20/nonzero_sum/run_loc_tkp.jl $SRC | grep -c "^>")" -eq 3 ] || { echo "사본 만들기 실패 (바뀐 줄이 3 개가 아님)"; exit 1; }
others() { ps -eo args | grep -E "bin/julia" | grep -vE "run_loc_tkp_srv|grep" | wc -l; }
waitidle() { local ok=0 t0=$(date +%s); while [ $ok -lt 2 ]; do if [ "$(others)" -eq 0 ]; then ok=$((ok+1)); else ok=0; fi; [ $ok -ge 2 ] || sleep 60; done; local w=$(( $(date +%s) - t0 )); [ $w -gt 120 ] && echo "   (다른 julia 끝날 때까지 ${w}s 기다림, $(date +%m-%d_%H:%M))"; return 0; }
run() {
    local tag=$1; shift; waitidle
    ( while true; do cut -d" " -f1 /proc/loadavg >> "$tag.load"; sleep 60; done ) & local smp=$!
    env "$@" $J -t 12,1 $SRC > "$tag.log" 2>&1; local ec=$?; kill $smp 2>/dev/null
    echo "== $tag EXIT $ec $(date +%m-%d_%H:%M) 부하 $(awk '{s+=$1; if($1>m)m=$1} END{printf "최대 %.1f 평균 %.1f (%d 번)", m, s/NR, NR}' "$tag.load")"
    grep -E "^RESULT" "$tag.log" | cut -c1-330
}
echo "시작 $(date +%m-%d_%H:%M) 지리 $*, TL ${TL} s, worktree $(git -C $HOME/rbng_runs/wt_s20 log --oneline -1 | cut -c1-7) $(git -C $HOME/rbng_runs/wt_s20 status --short | wc -l) 개 수정"
for g in "$@"; do run bd_s10_g$g$SFX LT_G=$g LT_S=10 LT_SEEDS=1 LT_MODEL=coupled LT_R=0.2 LT_LAMBDA=1e4 LT_TL=$TL LT_WORKERS=11; done
echo "QUEUE DONE $(date +%m-%d_%H:%M)"
