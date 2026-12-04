#!/usr/bin/env bash
# 2026-12-04 밤 (사용자 "애초에 이피씨로 돌리면 안되지 ... 실험은 같은 머신에서 돌려야 되는데"): zs_rad_queue.sh 의 서버판.
#   원고 계산 성능 zero-sum 표 (tab:computational) 를 입지 표와 같은 서버 cykim 에서, 입지 큐가 끝난 뒤 한 번에 한 판씩 돌린다.
#   집합·행·TL 은 zs_rad_queue.sh 와 같다 (TV ε̂ = ε̃ = r ∩ 상자 r/√S, δ = r/3, β = 0.4, λᵁ = 10⁴, TL 3,600 s, 허용오차 0.5%).
#     주 표  γ = 2, S = 10, 다섯 망 × 시드 42·1~9, r = 0.1·0.2·0.3, 세 방법
#     크기 1 γ = 3, S = 10, 다섯 망 × 시드 42·1~4, r = 0.2, 세 방법
#     크기 2 γ = 3, S = 20, 다섯 망 × 시드 42·1~4, r = 0.2, Ours 만
#   코드: 서버 worktree wt_zs (저장소 커밋). B&P 사본은 gen_zs.py 로 만들고 root 한 줄만 wt_zs 로, Benders 는 run_zs_bd.jl 의 root 한 줄만 바꾼다.
#   스레드: 서버 입지 판 (srv_rad_s10_queue_seed.sh) 과 같게 abb -t 12,1, grb -t 16,1, bd -t 12,1 + 일꾼 11.
#   출력: ~/rbng_runs/zs_rad, 로그 zs_<망>_s<시드>_g<γ>_S<S>_r<r>_<방법>.log (+ .load 1 분 부하). RESULT 줄이 있는 로그는 건너뛴다.
#   사용: bash srv_zs_rad_queue.sh abb|grb|bd|all   (all = abb → grb → bd 를 차례로, 동시에 돌리지 않음)
set -u
SELF=$(readlink -f "$0")
RB=$HOME/rbng_runs; WT=$RB/wt_zs; D=$WT/docs/nz_ccg_bnp_scripts
W=$RB/zs_rad; mkdir -p "$W"; cd "$W" || exit 1
export GRB_LICENSE_FILE=$HOME/gurobi.lic
J=$HOME/.juliaup/bin/julia
NETS="grid5x5 polska abilene nobel_us sioux_falls"
PCROOT='C:/Users/user/robust_bilevel_network_games'
mode=${1:-}
[ -n "$mode" ] || { echo "사용: abb|grb|bd|all"; exit 1; }

if [ "$mode" = all ]; then
    echo "all 시작 $(date +%m-%d_%H:%M)"
    for m in abb grb bd; do
        bash "$SELF" $m > "$W/lane_$m.out" 2>&1
        echo "$m 끝 (EXIT $?) $(date +%m-%d_%H:%M)"
    done
    echo "ALL DONE $(date +%m-%d_%H:%M)"
    exit 0
fi

case $mode in
    abb|grb)
        SRC=$W/ccgbp_zs_rad.jl
        PYTHONIOENCODING=utf-8 python3 "$D/gen_zs.py" "$SRC.tmp" > /dev/null || { echo "gen_zs.py 실패"; exit 1; }
        sed -e "s|^root = \"$PCROOT\"|root = \"$WT\"|" "$SRC.tmp" > "$SRC"
        [ "$(diff "$SRC.tmp" "$SRC" | grep -c "^>")" -eq 1 ] || { echo "B&P 사본 실패 (바뀐 줄이 1 개가 아님)"; exit 1; }
        rm -f "$SRC.tmp"
        if [ $mode = abb ]; then NT=12; else NT=16; fi;;
    bd)
        SRC=$W/run_zs_bd_srv.jl
        sed -e "s|^root = \"$PCROOT\"|root = \"$WT\"|" "$D/run_zs_bd.jl" > "$SRC"
        [ "$(diff "$D/run_zs_bd.jl" "$SRC" | grep -c "^>")" -eq 1 ] || { echo "Benders 사본 실패 (바뀐 줄이 1 개가 아님)"; exit 1; }
        NT=12;;
    *) echo "방법 = abb | grb | bd | all"; exit 1;;
esac
CODE="wt_zs $(git -C $WT log --oneline -1 | cut -c1-7) 수정 $(git -C $WT status --short | wc -l)"

NFAST=0   # 5 분 안에 RESULT 없이 끝난 판이 잇달아 셋이면 이 줄을 멈춘다 (서버 Julia 1.13 에서 처음 도는 코드라 환경 문제로 525 판이 줄줄이 실패하는 것을 막음)
run() {
    local tag=$1; shift
    if grep -qaE "^RESULT" "$tag.log" 2>/dev/null; then echo "== $tag 건너뜀 (RESULT 있음)"; return; fi
    ( while true; do cut -d" " -f1 /proc/loadavg >> "$tag.load"; sleep 60; done ) & local smp=$!
    local t0=$(date +%s)
    env "$@" $J -t $NT,1 "$SRC" > "$tag.log" 2>&1; local ec=$?; kill $smp 2>/dev/null
    echo "== $tag EXIT $ec $(date +%m-%d_%H:%M) 부하 $(awk '{s+=$1; if($1>m)m=$1} END{if(NR) printf "최대 %.1f 평균 %.1f (%d 번)", m, s/NR, NR}' "$tag.load")"
    grep -aE "^RESULT" "$tag.log" | cut -c1-360
    if ! grep -qaE "^RESULT" "$tag.log" && [ $(( $(date +%s) - t0 )) -lt 300 ]; then NFAST=$((NFAST + 1)); else NFAST=0; fi
    [ $NFAST -ge 3 ] && { echo "STOP: 5 분 안에 RESULT 없이 끝난 판이 잇달아 3 개 ($mode 줄 멈춤 $(date +%m-%d_%H:%M))"; exit 2; }
}
one() {   # one <망> <시드> <γ> <S> <r>
    local net=$1 seed=$2 gam=$3 S=$4 r=$5 d
    d=$(awk -v r="$r" 'BEGIN{printf "%.10f", r/3}')
    local tag=zs_${net}_s${seed}_g${gam}_S${S}_r${r}_$mode
    case $mode in
        abb|grb) run $tag NET=$net ZSEED=$seed ZGAMMA=$gam S=$S ZEPS=$r ZDELTA=$d ZBOX=1 TL=3600 ORACLE=$mode GRB_CFG= ;;
        bd)      run $tag NET=$net ZSEED=$seed ZGAMMA=$gam S=$S ZEPS=$r ZDELTA=$d ZBOX=1 TL=3600 ZB_WORKERS=11 ;;
    esac
}

echo "시작 $mode $(date +%m-%d_%H:%M) 스레드 $NT 코드 [$CODE]"
for r in 0.1 0.2 0.3; do
    for net in $NETS; do for seed in 42 1 2 3 4 5 6 7 8 9; do one $net $seed 2 10 $r; done; done
    echo "주 표 r = $r 끝 $(date +%m-%d_%H:%M)"
done
for net in $NETS; do for seed in 42 1 2 3 4; do one $net $seed 3 10 0.2; done; done
echo "크기 1 (γ = 3, S = 10) 끝 $(date +%m-%d_%H:%M)"
if [ $mode = abb ]; then
    for net in $NETS; do for seed in 42 1 2 3 4; do one $net $seed 3 20 0.2; done; done
    echo "크기 2 (γ = 3, S = 20) 끝 $(date +%m-%d_%H:%M)"
fi
echo "QUEUE DONE $mode $(date +%m-%d_%H:%M)"
