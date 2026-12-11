#!/usr/bin/env bash
# 2026-12-12 (사용자 "그럼 서버에서 다시 돌려", 규칙 문서 B3): md 11.42 의 무작위 L4·L3 행 (시드 1~10 × 세 방법) 을 서버에서 다시.
#   PC 판 (ladder2.sh·ladder_seeds.sh·bd_nopre.sh) 과 같은 설정: Coupled-DR r 0.2 (ε̂ = ε̃ = r, δ = r/3, 상자 켬), β 0.4, λᵁ 10⁴,
#   S 10, TL 600 s, 허용오차 0.5%.
#   방법: Ours    = ccgbp.jl (INST=L, ORACLE=abb), -t 12,1
#         Ours+G  = ccgbp.jl (INST=L, ORACLE=grb, GRB_CFG 빈 값), -t 16,1 (P2 큐 srv_p2_queue.sh 와 같은 서버 관례)
#         Benders = small_ladder/run_loc_tkp_L2.jl (반응 프리솔브 끔 LT_PRE=0, 일꾼 11), -t 12,1
#   PC 판과 다른 점: B&P 는 12-02 스크래치 사본 (ccgbp_L.jl) 대신 저장소 ccgbp.jl 의 INST=L (21b187a 이후 코드), Ours+G 스레드 16 (PC 12).
#   코드: 서버 worktree wt_ladder (커밋 고정). 사본은 root 한 줄만 서버 경로로 바꾼다 (바뀐 줄 수 검사).
#   시작 전에 인스턴스 지문 (inst_fp_L.jl) 을 이 컴퓨터 값 (inst_fp_L_pc.txt) 과 맞춰 보고 다르면 멈춘다 (Julia 1.11 대 1.13).
#   출력: ~/rbng_runs/ladder, 로그 L<L>_s<시드>_<abb|bd|grb>.log (+ .load 1 분 부하). RESULT 줄이 있는 로그는 건너뛴다.
#   순서: 시드 바깥 고리 → L4·L3 → abb·bd·grb (중간에 멈춰도 시드 단위로 세 방법이 맞춰져 있게). 한 번에 한 판.
#   사용: bash srv_ladder_queue.sh
set -u
RB=$HOME/rbng_runs; WT=$RB/wt_ladder; D=$WT/docs/nz_ccg_bnp_scripts
W=$RB/ladder; mkdir -p "$W"; cd "$W" || exit 1
export GRB_LICENSE_FILE=$HOME/gurobi.lic
J=$HOME/.juliaup/bin/julia
PCROOT='C:/Users/user/robust_bilevel_network_games'
BP=$W/ccgbp_ladder.jl; BD=$W/run_loc_tkp_ladder.jl
sed -e "s|^root = \"$PCROOT\"|root = \"$WT\"|" "$D/ccgbp.jl" > "$BP"
sed -e "s|^root = \"$PCROOT\"|root = \"$WT\"|" "$D/small_ladder/run_loc_tkp_L2.jl" > "$BD"
[ "$(diff "$D/ccgbp.jl" "$BP" | grep -c "^>")" -eq 1 ] || { echo "B&P 사본 실패 (바뀐 줄이 1 개가 아님)"; exit 1; }
[ "$(diff "$D/small_ladder/run_loc_tkp_L2.jl" "$BD" | grep -c "^>")" -eq 1 ] || { echo "Benders 사본 실패 (바뀐 줄이 1 개가 아님)"; exit 1; }
CODE="wt_ladder $(git -C $WT log --oneline -1 | cut -c1-7) 수정 $(git -C $WT status --short | wc -l)"
echo "사다리 시작 $(date +%m-%d_%H:%M) 코드 [$CODE] julia $($J --version)"

$J "$D/small_ladder/inst_fp_L.jl" "$WT" 2>&1 | grep -a "^FP" > fp_server.txt
if ! diff --strip-trailing-cr "$D/small_ladder/inst_fp_L_pc.txt" fp_server.txt > fp_diff.txt; then
    echo "STOP: 인스턴스 지문이 이 컴퓨터와 다름 ($(wc -l < fp_server.txt) 줄)"; head -8 fp_diff.txt; exit 3
fi
echo "인스턴스 지문 20 줄 모두 이 컴퓨터와 같음"

NFAST=0   # 5 분 안에 RESULT 없이 끝난 판이 잇달아 셋이면 멈춘다 (환경 문제로 줄줄이 실패하는 것을 막음)
run() {   # run <태그> <스레드> <스크립트> <환경 변수 ...>
    local tag=$1 nt=$2 src=$3; shift 3
    if grep -qaE "^RESULT" "$tag.log" 2>/dev/null; then echo "== $tag 건너뜀 (RESULT 있음)"; return; fi
    ( while true; do cut -d" " -f1 /proc/loadavg >> "$tag.load"; sleep 60; done ) & local smp=$!
    local t0=$(date +%s)
    env "$@" $J -t $nt,1 "$src" > "$tag.log" 2>&1; local ec=$?; kill $smp 2>/dev/null
    echo "== $tag EXIT $ec $(date +%m-%d_%H:%M) 걸린 시간 $(( $(date +%s) - t0 )) s 부하 $(awk '{s+=$1; if($1>m)m=$1} END{if(NR) printf "최대 %.1f 평균 %.1f (%d 번)", m, s/NR, NR}' "$tag.load")"
    grep -aE "^RESULT" "$tag.log" | cut -c1-360
    if ! grep -qaE "^RESULT" "$tag.log" && [ $(( $(date +%s) - t0 )) -lt 300 ]; then NFAST=$((NFAST + 1)); else NFAST=0; fi
    [ $NFAST -ge 3 ] && { echo "STOP: 5 분 안에 RESULT 없이 끝난 판이 잇달아 3 개 ($(date +%m-%d_%H:%M))"; exit 2; }
}

for s in 1 2 3 4 5 6 7 8 9 10; do
    for L in 4 3; do
        run L${L}_s${s}_abb 12 "$BP" INST=L GEO=$L S=10 SEED=$s R=0.2 TL=600 ORACLE=abb
        run L${L}_s${s}_bd  12 "$BD" LT_G=$L LT_S=10 LT_SEEDS=$s LT_MODEL=coupled LT_R=0.2 LT_LAMBDA=1e4 LT_TL=600 LT_WORKERS=11 LT_PRE=0
        run L${L}_s${s}_grb 16 "$BP" INST=L GEO=$L S=10 SEED=$s R=0.2 TL=600 ORACLE=grb GRB_CFG=
    done
    echo "시드 $s 끝 $(date +%m-%d_%H:%M)"
done
echo "LADDER DONE $(date +%m-%d_%H:%M)"
