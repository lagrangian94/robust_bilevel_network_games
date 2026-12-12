#!/usr/bin/env bash
# 2026-12-12 밤 (사용자 "600 s 유지. 그리고 거기에 추가로 제로섬까지 돌려바"): zero-sum 크기 2 행 (γ = 3, S = 20, r = 0.2,
#   다섯 망 × 시드 42·1~4) 은 srv_zs_rad_queue.sh 에서 Ours (abb) 만 돌렸다. 빈 Ours+G (grb)·Benders (bd) 칸을 채운다.
#   설정·코드·스레드·로그 이름은 srv_zs_rad_queue.sh 와 같다 (wt_zs b35f87c, TV ε̂ = ε̃ = r ∩ 상자 r/√S, δ = r/3, β = 0.4,
#   λᵁ = 10⁴, TL 3,600 s, 허용오차 0.5%, grb -t 16,1, bd -t 12,1 + 일꾼 11). 크기 1 행의 Benders 도 같은 b35f87c 로 돌렸다.
#   주 표·크기 1 행은 다시 돌리지 않는다 (srv_zs_rad_queue.sh 를 다시 부르면 RESULT 없는 오류 판까지 다시 돌기 때문).
#   출력: ~/rbng_runs/zs_rad, 로그 zs_<망>_s<시드>_g3_S20_r0.2_<grb|bd>.log (+ .load). RESULT 줄이 있는 로그는 건너뛴다.
#   사용: bash srv_zs_size2_fill.sh grb bd   (적은 차례대로, 한 번에 한 판)
set -u
[ $# -ge 1 ] || { echo "사용: bash srv_zs_size2_fill.sh grb|bd [...]"; exit 1; }
RB=$HOME/rbng_runs; WT=$RB/wt_zs; D=$WT/docs/nz_ccg_bnp_scripts
W=$RB/zs_rad; mkdir -p "$W"; cd "$W" || exit 1
export GRB_LICENSE_FILE=$HOME/gurobi.lic
J=$HOME/.juliaup/bin/julia
NETS="grid5x5 polska abilene nobel_us sioux_falls"
PCROOT='C:/Users/user/robust_bilevel_network_games'
CODE="wt_zs $(git -C $WT log --oneline -1 | cut -c1-7) 수정 $(git -C $WT status --short | wc -l)"

NFAST=0
run() {
    local tag=$1; shift
    if grep -qaE "^RESULT" "$tag.log" 2>/dev/null; then echo "== $tag 건너뜀 (RESULT 있음)"; return; fi
    ( while true; do cut -d" " -f1 /proc/loadavg >> "$tag.load"; sleep 60; done ) & local smp=$!
    local t0=$(date +%s)
    env "$@" $J -t $NT,1 "$SRC" > "$tag.log" 2>&1; local ec=$?; kill $smp 2>/dev/null
    echo "== $tag EXIT $ec $(date +%m-%d_%H:%M) 걸린 시간 $(( $(date +%s) - t0 )) s 부하 $(awk '{s+=$1; if($1>m)m=$1} END{if(NR) printf "최대 %.1f 평균 %.1f (%d 번)", m, s/NR, NR}' "$tag.load")"
    grep -aE "^RESULT" "$tag.log" | cut -c1-360
    if ! grep -qaE "^RESULT" "$tag.log" && [ $(( $(date +%s) - t0 )) -lt 300 ]; then NFAST=$((NFAST + 1)); else NFAST=0; fi
    [ $NFAST -ge 3 ] && { echo "STOP: 5 분 안에 RESULT 없이 끝난 판이 잇달아 3 개 ($mode 줄 멈춤 $(date +%m-%d_%H:%M))"; exit 2; }
}

for mode in "$@"; do
    case $mode in
        grb)
            SRC=$W/ccgbp_zs_rad.jl
            PYTHONIOENCODING=utf-8 python3 "$D/gen_zs.py" "$SRC.tmp" > /dev/null || { echo "gen_zs.py 실패"; exit 1; }
            sed -e "s|^root = \"$PCROOT\"|root = \"$WT\"|" "$SRC.tmp" > "$SRC"
            [ "$(diff "$SRC.tmp" "$SRC" | grep -c "^>")" -eq 1 ] || { echo "B&P 사본 실패 (바뀐 줄이 1 개가 아님)"; exit 1; }
            rm -f "$SRC.tmp"; NT=16;;
        bd)
            SRC=$W/run_zs_bd_srv.jl
            sed -e "s|^root = \"$PCROOT\"|root = \"$WT\"|" "$D/run_zs_bd.jl" > "$SRC"
            [ "$(diff "$D/run_zs_bd.jl" "$SRC" | grep -c "^>")" -eq 1 ] || { echo "Benders 사본 실패 (바뀐 줄이 1 개가 아님)"; exit 1; }
            NT=12;;
        *) echo "방법 = grb | bd"; exit 1;;
    esac
    echo "크기 2 채우기 $mode 시작 $(date +%m-%d_%H:%M) 스레드 $NT 코드 [$CODE]"
    NFAST=0
    for net in $NETS; do for seed in 42 1 2 3 4; do
        tag=zs_${net}_s${seed}_g3_S20_r0.2_$mode
        case $mode in
            grb) run $tag NET=$net ZSEED=$seed ZGAMMA=3 S=20 ZEPS=0.2 ZDELTA=0.0666666667 ZBOX=1 TL=3600 ORACLE=grb GRB_CFG= ;;
            bd)  run $tag NET=$net ZSEED=$seed ZGAMMA=3 S=20 ZEPS=0.2 ZDELTA=0.0666666667 ZBOX=1 TL=3600 ZB_WORKERS=11 ;;
        esac
    done; done
    echo "크기 2 채우기 $mode 끝 $(date +%m-%d_%H:%M)"
done
echo "SIZE2 FILL DONE $(date +%m-%d_%H:%M)"
