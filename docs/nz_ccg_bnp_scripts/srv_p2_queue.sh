#!/usr/bin/env bash
# 2026-12-05 계획 P2 (사용자 "P2 는 맞는 거 같고", "둘 다 진행"): 시나리오 수 스윕.
#   목적: 원고 기여 3 의 "시나리오가 많을 때 α-B&B oracle 이 인증한다" 를 받치는 표 (Sadana–Delage 표 5 대응).
#   인스턴스: 무작위 L4 (d = 20, |I_A| = 3, |I_B| = N_B = 2, |X| = 16, nonzero_sum/loc_tkp_L.jl), 시드 1~10.
#     |X| 가 작아 마스터 반복이 적고 oracle 효과만 남는다.
#   모형: Coupled-DR, r = 0.2 (ε̂ = ε̃ = r, δ = r/3, 상자 r/√S), β = 0.4, λᵁ = 10⁴, 허용오차 0.5%, TL 3,600 s.
#   축: S = 10 → 20 → 50. 방법: Ours (abb, -t 12,1), Ours+G (grb, Gurobi Ω oracle, -t 16,1). 서버 입지·zero-sum 판과 같은 스레드.
#   2026-12-05 밤 (사용자 "(나) 로 해봐"): 세 번째 방법 Ours+K (kkt, oracle = KKT 재정식 비볼록 MIQP 를 Gurobi 로, -t 16,1) 를 S = 10 에서만 더함.
#     세 방법은 같은 B&P 에서 oracle 만 다르다: Ours (Ω + α-B&B), Ours+G (Ω + Gurobi), Ours+K (KKT + Gurobi).
#   코드: 서버 worktree wt_p2 (저장소 커밋). B&P 사본은 ccgbp.jl 의 root 한 줄만 wt_p2 로 바꾼다 (바뀐 줄 수 검사).
#   출력: ~/rbng_runs/p2, 로그 L4_S<S>_s<시드>_<방법>.log (+ .load 1 분 부하). RESULT 줄이 있는 로그는 건너뛴다.
#   순서: S 바깥 고리 → 시드 → abb·grb (중간에 멈춰도 S·시드 단위로 두 방법이 맞춰져 있게). 한 번에 한 판.
#   사용: bash srv_p2_queue.sh
set -u
RB=$HOME/rbng_runs; WT=$RB/wt_p2; D=$WT/docs/nz_ccg_bnp_scripts
W=$RB/p2; mkdir -p "$W"; cd "$W" || exit 1
export GRB_LICENSE_FILE=$HOME/gurobi.lic
J=$HOME/.juliaup/bin/julia
PCROOT='C:/Users/user/robust_bilevel_network_games'
SRC=$W/ccgbp_p2.jl
sed -e "s|^root = \"$PCROOT\"|root = \"$WT\"|" "$D/ccgbp.jl" > "$SRC"
[ "$(diff "$D/ccgbp.jl" "$SRC" | grep -c "^>")" -eq 1 ] || { echo "B&P 사본 실패 (바뀐 줄이 1 개가 아님)"; exit 1; }
CODE="wt_p2 $(git -C $WT log --oneline -1 | cut -c1-7) 수정 $(git -C $WT status --short | wc -l)"

NFAST=0   # 5 분 안에 RESULT 없이 끝난 판이 잇달아 셋이면 멈춘다 (환경 문제로 줄줄이 실패하는 것을 막음)
run() {   # run <태그> <스레드> <환경 변수 ...>
    local tag=$1 nt=$2; shift 2
    if grep -qaE "^RESULT" "$tag.log" 2>/dev/null; then echo "== $tag 건너뜀 (RESULT 있음)"; return; fi
    ( while true; do cut -d" " -f1 /proc/loadavg >> "$tag.load"; sleep 60; done ) & local smp=$!
    local t0=$(date +%s)
    env "$@" $J -t $nt,1 "$SRC" > "$tag.log" 2>&1; local ec=$?; kill $smp 2>/dev/null
    echo "== $tag EXIT $ec $(date +%m-%d_%H:%M) 부하 $(awk '{s+=$1; if($1>m)m=$1} END{if(NR) printf "최대 %.1f 평균 %.1f (%d 번)", m, s/NR, NR}' "$tag.load")"
    grep -aE "^RESULT" "$tag.log" | cut -c1-360
    if ! grep -qaE "^RESULT" "$tag.log" && [ $(( $(date +%s) - t0 )) -lt 300 ]; then NFAST=$((NFAST + 1)); else NFAST=0; fi
    [ $NFAST -ge 3 ] && { echo "STOP: 5 분 안에 RESULT 없이 끝난 판이 잇달아 3 개 ($(date +%m-%d_%H:%M))"; exit 2; }
}

echo "P2 시작 $(date +%m-%d_%H:%M) 코드 [$CODE]"
for S in 10 20 50; do
    for s in 1 2 3 4 5 6 7 8 9 10; do
        run L4_S${S}_s${s}_abb 12 INST=L GEO=4 S=$S SEED=$s R=0.2 TL=3600 ORACLE=abb
        run L4_S${S}_s${s}_grb 16 INST=L GEO=4 S=$S SEED=$s R=0.2 TL=3600 ORACLE=grb GRB_CFG=
        [ $S = 10 ] && run L4_S${S}_s${s}_kkt 16 INST=L GEO=4 S=$S SEED=$s R=0.2 TL=3600 ORACLE=kkt
    done
    echo "S = $S 끝 $(date +%m-%d_%H:%M)"
done
echo "P2 DONE $(date +%m-%d_%H:%M)"
