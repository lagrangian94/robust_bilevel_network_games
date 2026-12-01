#!/usr/bin/env bash
# 2026-12-01 (사용자 "CCG 를 하되 V*(x) oracle 을 spatial bnb 말고 gurobi bilinear solver 로 바로 푸는 거랑, S = 10 에서 입지·제로섬 둘 다 비교", "전부"):
#   B&P (ccgbp.jl, gen_zs.py) 의 oracle 을 ORACLE = abb (α-B&B, 기본) 과 grb (Ω 를 Gurobi NonConvex 로 직접, BD-G 전역 단계) 로 바꿔 같은 조건에서 잰다.
#   2026-12-01 저녁 (사용자 "alpha-bnb 에서 튜닝한 것들을 최대한 구로비에 넣고 튜닝해서"): oracle 바깥 고리로 바꿈 — abb 를 먼저 모두 돌리고,
#     grb 는 튜닝한 판이 준비되면 따로 띄움 (튜닝 인자는 큐를 띄울 때 환경 변수로 주면 julia 가 물려받음). 서버 cykim, 한 번에 하나, -t 12,1, S = 10, TL 3,600 s, 나머지는 각 스크립트 기본값.
#     입지: loc_tkp coupled r = 0.2, 시드 1, 지리 1~15, λᵁ 10⁴ (ccgbp 기본). 사본 = ccgbp.jl 에서 root·loc_tkp 줄만 바꿈 (loc_tkp_s20.jl = 시드 hash 를 Julia 1.11 값으로 고정).
#     zero-sum: γ = 3, ε̂ = ε̃ = 0.3, β 0.4, δ 0.1, λᵁ 10⁴ (gen_zs.py 기본), 망 5 × 시드 42·1·2·3·4. 사본 = 서버에서 gen_zs.py 로 만든 뒤 root 줄만 바꿈.
#   코드 = 서버 worktree ~/rbng_runs/wt_orc (이 스크립트를 넣은 커밋). 작업 폴더 ~/rbng_runs/orcq, 로그 loc_g<지리>_<oracle>, zs_<망>_s<시드>_<oracle>.
#   지리마다 시작 전에 다른 julia 가 없을 때까지 기다리고 (60 s 간격 두 번 연속 없음), 도는 동안 1 분 부하를 60 s 마다 기록.
#   사용: bash srv_orc_s10_queue.sh "abb grb" "loc zs"   (oracle 바깥 고리, 그 안에서 입지 다음 zero-sum)
set -u
R=$HOME/rbng_runs; WT=$R/wt_orc; W=$R/orcq; mkdir -p "$W"; cd "$W" || exit 1
export GRB_LICENSE_FILE=$HOME/gurobi.lic
NT=${NTHR:-12}   # 스레드 수 (12-01: 기준 α-B&B 판이 16 스레드라 grb 판은 NTHR=16 으로 띄움)
J=$HOME/.juliaup/bin/julia; SRCL=$R/ccgbp_orc_loc_srv.jl; SRCZ=$R/ccgbp_orc_zs_srv.jl
ORCS=${1:-}; PARTS=${2:-}; [ -n "$ORCS" ] && [ -n "$PARTS" ] || { echo "사용: oracle 목록 (abb grb) 과 부분 목록 (loc zs)"; exit 1; }
for o in $ORCS; do case $o in abb|grb) ;; *) echo "oracle = abb | grb"; exit 1;; esac; done
for p in $PARTS; do case $p in loc|zs) ;; *) echo "부분 = loc | zs"; exit 1;; esac; done
B=$WT/docs/nz_ccg_bnp_scripts
sed -e "s|^root = \"C:/Users/user/robust_bilevel_network_games\"|root = \"$WT\"|" \
    -e "s|^include(joinpath(root, \"nonzero_sum\", \"loc_tkp.jl\")); include|include(\"$R/srv_src/loc_tkp_s20.jl\"); include|" $B/ccgbp.jl > $SRCL
[ "$(diff $B/ccgbp.jl $SRCL | grep -c "^>")" -eq 2 ] || { echo "입지 사본 실패 (바뀐 줄이 2 개가 아님)"; exit 1; }
python3 $B/gen_zs.py $W/ccgbp_zs_gen.jl > /dev/null || { echo "gen_zs.py 실패"; exit 1; }
sed -e "s|^root = \"C:/Users/user/robust_bilevel_network_games\"|root = \"$WT\"|" $W/ccgbp_zs_gen.jl > $SRCZ
[ "$(diff $W/ccgbp_zs_gen.jl $SRCZ | grep -c "^>")" -eq 1 ] || { echo "zero-sum 사본 실패 (바뀐 줄이 1 개가 아님)"; exit 1; }
others() { ps -eo args | grep -E "bin/julia" | grep -vE "ccgbp_orc_(loc|zs)_srv|grep" | wc -l; }
waitidle() { local ok=0 t0=$(date +%s); while [ $ok -lt 2 ]; do if [ "$(others)" -eq 0 ]; then ok=$((ok+1)); else ok=0; fi; [ $ok -ge 2 ] || sleep 60; done; local w=$(( $(date +%s) - t0 )); [ $w -gt 120 ] && echo "   (다른 julia 끝날 때까지 ${w}s 기다림, $(date +%m-%d_%H:%M))"; return 0; }
run() {
    local tag=$1 src=$2; shift 2; waitidle
    ( while true; do cut -d" " -f1 /proc/loadavg >> "$tag.load"; sleep 60; done ) & local smp=$!
    env "$@" $J -t $NT,1 $src > "$tag.log" 2>&1; local ec=$?; kill $smp 2>/dev/null
    echo "== $tag EXIT $ec $(date +%m-%d_%H:%M) 부하 $(awk '{s+=$1; if($1>m)m=$1} END{printf "최대 %.1f 평균 %.1f (%d 번)", m, s/NR, NR}' "$tag.load")"
    grep -E "^RESULT" "$tag.log" | cut -c1-360
}
echo "시작 $(date +%m-%d_%H:%M) oracle [$ORCS] 부분 [$PARTS] 스레드 $NT, GRB_CFG [${GRB_CFG:-없음}], worktree $(git -C $WT log --oneline -1 | cut -c1-7) $(git -C $WT status --short | wc -l) 개 수정"
for o in $ORCS; do
    for p in $PARTS; do
        if [ $p = loc ]; then
            for g in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do run loc_g${g}_$o $SRCL GEO=$g S=10 TL=3600 ORACLE=$o; done
        else
            for sd in 42 1 2 3 4; do
                for net in grid5x5 polska abilene nobel_us sioux_falls; do run zs_${net}_s${sd}_$o $SRCZ NET=$net ZSEED=$sd ZGAMMA=3 S=10 TL=3600 ORACLE=$o; done
            done
        fi
        echo "PART $o $p DONE $(date +%m-%d_%H:%M)"
    done
done
echo "QUEUE DONE $(date +%m-%d_%H:%M)"
