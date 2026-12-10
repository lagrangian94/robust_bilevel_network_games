#!/usr/bin/env bash
# 2026-12-10 (사용자 "P2 에서 제로섬도 해야 되는 거 아닐까", "PC 점검부터", "MibS 뒤에 넣기"): P2 의 Ours+K (KKT oracle) 를 zero-sum 에도.
#   목적: oracle 절의 "KKT MIQP 대신 쌍선형 Ω" 를 두 게임에서 받친다. Ours·Ours+G 는 zero-sum 주 표 (srv_zs_rad_queue.sh, ~/rbng_runs/zs_rad) 를 그대로 쓴다.
#   집합: 주 표와 같은 설정 (TV ε̂ = ε̃ = r ∩ 상자 r/√S, δ = r/3, β = 0.4, λᵁ = 10⁴, 허용오차 0.5%, TL 3,600 s),
#     γ = 2, S = 10, r = 0.2, 다섯 망 × 시드 42·1 = 10 판, Ours+K 만 (-t 16,1, P2 의 kkt 와 같음).
#   PC 점검 (12-10, grid5x5 시드 42, TL 1,200 s, 16 스레드): Optimal 648 s [33.1061, 33.2724] (서버 Ours 30 s·Ours+G 20 s, [32.9515, 33.1171] 과 겹침).
#     KKT oracle 두 번 모두 300 s 상한에 incumbent 없이 멈췄지만 상계 33.27 이 0.5% 안이라 B&P 가 분기로 끝냄.
#   코드: 서버 worktree wt_p2 (a41ca25, ORACLE = kkt 가 들어간 커밋). zero-sum 주 표의 wt_zs (b35f87c) 와 풀이기 차이는
#     ccgbp.jl 의 ORACLE = kkt·INST/MODEL 스위치 (기본값 예전 그대로) 와 gen_zs.py 치환 문자열뿐.
#     B&P 사본은 gen_zs.py 로 만들고 root 한 줄만 wt_p2 로 바꾼다 (바뀐 줄 수 검사).
#   출력: ~/rbng_runs/zs_kkt, 로그 zs_<망>_s<시드>_g2_S10_r0.2_kkt.log (+ .load 1 분 부하). RESULT 줄이 있는 로그는 건너뛴다. 한 번에 한 판.
#   사용: bash srv_zs_kkt_queue.sh
set -u
RB=$HOME/rbng_runs; WT=$RB/wt_p2; D=$WT/docs/nz_ccg_bnp_scripts
W=$RB/zs_kkt; mkdir -p "$W"; cd "$W" || exit 1
export GRB_LICENSE_FILE=$HOME/gurobi.lic
J=$HOME/.juliaup/bin/julia
NETS="grid5x5 polska abilene nobel_us sioux_falls"
PCROOT='C:/Users/user/robust_bilevel_network_games'
SRC=$W/ccgbp_zs_kkt.jl
PYTHONIOENCODING=utf-8 python3 "$D/gen_zs.py" "$SRC.tmp" > /dev/null || { echo "gen_zs.py 실패"; exit 1; }
sed -e "s|^root = \"$PCROOT\"|root = \"$WT\"|" "$SRC.tmp" > "$SRC"
[ "$(diff "$SRC.tmp" "$SRC" | grep -c "^>")" -eq 1 ] || { echo "B&P 사본 실패 (바뀐 줄이 1 개가 아님)"; exit 1; }
rm -f "$SRC.tmp"
CODE="wt_p2 $(git -C $WT log --oneline -1 | cut -c1-7) 수정 $(git -C $WT status --short | wc -l)"

NFAST=0   # 5 분 안에 RESULT 없이 끝난 판이 잇달아 셋이면 멈춘다 (환경 문제로 줄줄이 실패하는 것을 막음)
run() {   # run <태그> <환경 변수 ...>
    local tag=$1; shift
    if grep -qaE "^RESULT" "$tag.log" 2>/dev/null; then echo "== $tag 건너뜀 (RESULT 있음)"; return; fi
    ( while true; do cut -d" " -f1 /proc/loadavg >> "$tag.load"; sleep 60; done ) & local smp=$!
    local t0=$(date +%s)
    env "$@" $J -t 16,1 "$SRC" > "$tag.log" 2>&1; local ec=$?; kill $smp 2>/dev/null
    echo "== $tag EXIT $ec $(date +%m-%d_%H:%M) 부하 $(awk '{s+=$1; if($1>m)m=$1} END{if(NR) printf "최대 %.1f 평균 %.1f (%d 번)", m, s/NR, NR}' "$tag.load")"
    grep -aE "^RESULT" "$tag.log" | cut -c1-360
    if ! grep -qaE "^RESULT" "$tag.log" && [ $(( $(date +%s) - t0 )) -lt 300 ]; then NFAST=$((NFAST + 1)); else NFAST=0; fi
    [ $NFAST -ge 3 ] && { echo "STOP: 5 분 안에 RESULT 없이 끝난 판이 잇달아 3 개 ($(date +%m-%d_%H:%M))"; exit 2; }
}

echo "zs kkt 시작 $(date +%m-%d_%H:%M) 코드 [$CODE]"
for net in $NETS; do
    for seed in 42 1; do
        run zs_${net}_s${seed}_g2_S10_r0.2_kkt NET=$net ZSEED=$seed ZGAMMA=2 S=10 ZEPS=0.2 ZDELTA=0.0666666667 ZBOX=1 TL=3600 ORACLE=kkt GRB_CFG=
    done
done
echo "zs kkt DONE $(date +%m-%d_%H:%M)"
