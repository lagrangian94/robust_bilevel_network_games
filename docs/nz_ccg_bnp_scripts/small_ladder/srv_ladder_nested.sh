#!/usr/bin/env bash
# 2026-12-13 (심사 대응 5A, 사용자 "고쳐도 돼"): 겹치는 시나리오 묶음 (S 10 ⊂ 20 ⊂ 50) 으로 L4·L3 세 방법을 다시 돈다.
#   전에는 S 마다 수요를 새로 뽑아 S 축 풀림 수가 단조가 아니었다 (L4 Ours S 20 4/10 → S 50 8/10).
#   인스턴스: make_loc_tkp_L(S_pool = 50). 같은 시드에서 S 10·20 시나리오가 S 50 의 앞부분이다. S 10 도 예전 판과 다른 인스턴스다.
#   설정은 srv_ladder_S_queue.sh 와 같다: Coupled-DR r 0.2 (ε̂ = ε̃ = r, δ = r/3, 상자 켬), β 0.4, λᵁ 10⁴, TL 600 s, 허용오차 0.5%.
#   방법·스레드도 같다 (Ours abb -t 12,1, Benders 프리솔브 끔 일꾼 11 -t 12,1, Ours+G grb -t 16,1). 한 번에 한 판.
#   코드: 서버 worktree wt_nested (이 스크립트가 들어간 커밋). 사본은 root 한 줄만 서버 경로로 바꾼다.
#   지문: inst_fp_L_nested.jl 의 60 줄이 이 컴퓨터 (inst_fp_L_nested_pc.txt) 와 같은지 시작 때 본다.
#   출력: ~/rbng_runs/ladder_N<S>, 로그 L<L>_s<시드>_<abb|bd|grb>.log (+ .load). RESULT 줄이 있는 로그는 건너뛴다.
#   사용: bash srv_ladder_nested.sh <기다릴 PID ...>   (주어진 PID 가 모두 끝난 뒤 시작)
set -u
RB=$HOME/rbng_runs; WT=$RB/wt_nested; D=$WT/docs/nz_ccg_bnp_scripts
export GRB_LICENSE_FILE=$HOME/gurobi.lic
J=$HOME/.juliaup/bin/julia
PCROOT='C:/Users/user/robust_bilevel_network_games'
echo "대기 시작 $(date +%m-%d_%H:%M) (PID $*)"
for p in "$@"; do while kill -0 "$p" 2>/dev/null; do sleep 60; done; done
CODE="wt_nested $(git -C $WT log --oneline -1 | cut -c1-7) 수정 $(git -C $WT status --short | wc -l)"
echo "겹침 사다리 시작 $(date +%m-%d_%H:%M) 코드 [$CODE] julia $($J --version)"

W0=$RB/ladder_N; mkdir -p "$W0"; cd "$W0" || exit 1
$J "$D/small_ladder/inst_fp_L_nested.jl" "$WT" 2>&1 | grep -a "^FP" > fp_server.txt
if ! diff --strip-trailing-cr "$D/small_ladder/inst_fp_L_nested_pc.txt" fp_server.txt > fp_diff.txt; then
    echo "STOP: 인스턴스 지문이 이 컴퓨터와 다름 ($(wc -l < fp_server.txt) 줄)"; head -8 fp_diff.txt; exit 3
fi
echo "인스턴스 지문 60 줄 모두 이 컴퓨터와 같음"

NFAST=0
run() {   # run <태그> <스레드> <스크립트> <환경 변수 ...>
    local tag=$1 nt=$2 src=$3; shift 3
    if grep -qaE "^RESULT" "$tag.log" 2>/dev/null; then echo "== $tag 건너뜀 (RESULT 있음)"; return; fi
    ( while true; do cut -d" " -f1 /proc/loadavg >> "$tag.load"; sleep 60; done ) & local smp=$!
    local t0=$(date +%s)
    env "$@" $J -t $nt,1 "$src" > "$tag.log" 2>&1; local ec=$?; kill $smp 2>/dev/null
    echo "== N$S $tag EXIT $ec $(date +%m-%d_%H:%M) 걸린 시간 $(( $(date +%s) - t0 )) s 부하 $(awk '{s+=$1; if($1>m)m=$1} END{if(NR) printf "최대 %.1f 평균 %.1f (%d 번)", m, s/NR, NR}' "$tag.load")"
    grep -aE "^RESULT" "$tag.log" | cut -c1-360
    if ! grep -qaE "^RESULT" "$tag.log" && [ $(( $(date +%s) - t0 )) -lt 300 ]; then NFAST=$((NFAST + 1)); else NFAST=0; fi
    [ $NFAST -ge 3 ] && { echo "STOP: 5 분 안에 RESULT 없이 끝난 판이 잇달아 3 개 ($(date +%m-%d_%H:%M))"; exit 2; }
}

for S in 10 20 50; do
    W=$RB/ladder_N$S; mkdir -p "$W"; cd "$W" || exit 1
    BP=$W/ccgbp_nested.jl; BD=$W/run_loc_tkp_nested.jl
    sed -e "s|^root = \"$PCROOT\"|root = \"$WT\"|" "$D/ccgbp.jl" > "$BP"
    sed -e "s|^root = \"$PCROOT\"|root = \"$WT\"|" "$D/small_ladder/run_loc_tkp_L2.jl" > "$BD"
    [ "$(diff "$D/ccgbp.jl" "$BP" | grep -c "^>")" -eq 1 ] || { echo "B&P 사본 실패 (바뀐 줄이 1 개가 아님)"; exit 1; }
    [ "$(diff "$D/small_ladder/run_loc_tkp_L2.jl" "$BD" | grep -c "^>")" -eq 1 ] || { echo "Benders 사본 실패 (바뀐 줄이 1 개가 아님)"; exit 1; }
    echo "N$S 시작 $(date +%m-%d_%H:%M)"
    for s in 1 2 3 4 5 6 7 8 9 10; do
        for L in 4 3; do
            run L${L}_s${s}_abb 12 "$BP" INST=L GEO=$L S=$S S_POOL=50 SEED=$s R=0.2 TL=600 ORACLE=abb
            run L${L}_s${s}_bd  12 "$BD" LT_G=$L LT_S=$S LT_S_POOL=50 LT_SEEDS=$s LT_MODEL=coupled LT_R=0.2 LT_LAMBDA=1e4 LT_TL=600 LT_WORKERS=11 LT_PRE=0
            run L${L}_s${s}_grb 16 "$BP" INST=L GEO=$L S=$S S_POOL=50 SEED=$s R=0.2 TL=600 ORACLE=grb GRB_CFG=
        done
        echo "N$S 시드 $s 끝 $(date +%m-%d_%H:%M)"
    done
    echo "N$S 끝 $(date +%m-%d_%H:%M)"
done
echo "NESTED LADDER DONE $(date +%m-%d_%H:%M)"
