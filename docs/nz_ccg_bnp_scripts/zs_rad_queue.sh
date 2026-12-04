#!/usr/bin/env bash
# 2026-12-04 (사용자 "반지름 세 값", "둘 다 진행"): 원고 계산 성능 zero-sum 표 (tab:computational) 를 이 컴퓨터에서 돌린다.
#   집합은 가치 실험 main3 와 같다: TV 볼 ε̂ = ε̃ = r ∩ 볼마다 상자 |q_s − q̂_s| ≤ r/√S (ZBOX = 1), δ = r/3, β = 0.4, λᵁ = 10⁴, TL 3,600 s, 허용오차 0.5%.
#   행:  주 표  γ = 2, S = 10, 다섯 망 × 시드 42·1~9 (가치 실험 50 개), r = 0.1·0.2·0.3, 세 방법
#        크기 1 γ = 3, S = 10, 다섯 망 × 시드 42·1~4, r = 0.2, 세 방법
#        크기 2 γ = 3, S = 20, 다섯 망 × 시드 42·1~4, r = 0.2, Ours 만
#   방법: abb = 우리 B&P (gen_zs.py 사본, ORACLE=abb = nz_alpha_bnb plain), grb = B&P + Gurobi Ω oracle (ORACLE=grb, GRB_CFG 빈 값),
#         bd = Benders (run_zs_bd.jl = 입지 Benders 와 같은 nz_belief_menu_benders, oracle nz_alpha_bnb, 반응 프리솔브 끔).
#   스레드: 서버 입지 큐와 같은 순서. abb 를 혼자 -t 12,1 로 먼저, 이어 grb·bd 를 -t 12,1 씩 동시에 (이 컴퓨터 12 코어 24 스레드).
#   출력: 저장소 output/zs_rad (gitignore), 로그 zs_<망>_s<시드>_g<γ>_S<S>_r<r>_<방법>.log. RESULT 줄이 있는 로그는 건너뛴다 (다시 시작해도 이어감).
#   사용: bash zs_rad_queue.sh abb|grb|bd|chain
set -u
SELF=$(readlink -f "$0")
P=C:/Users/user/robust_bilevel_network_games; D=$P/docs/nz_ccg_bnp_scripts
W=$P/output/zs_rad; mkdir -p "$W"; cd "$W" || exit 1
export GRB_LICENSE_FILE=C:/Users/user/gurobi.lic
NETS="grid5x5 polska abilene nobel_us sioux_falls"
SRCB=$W/ccgbp_zs_rad.jl
mode=${1:-}
[ -n "$mode" ] || { echo "사용: abb|grb|bd|chain"; exit 1; }

if [ "$mode" = chain ]; then
    echo "chain 시작 $(date +%m-%d_%H:%M)"
    PYTHONIOENCODING=utf-8 python "$D/gen_zs.py" "$SRCB" || exit 1
    bash "$SELF" abb > "$W/lane_abb.out" 2>&1
    echo "abb 끝 $(date +%m-%d_%H:%M), grb·bd 동시 시작"
    bash "$SELF" grb > "$W/lane_grb.out" 2>&1 &
    bash "$SELF" bd > "$W/lane_bd.out" 2>&1 &
    wait
    echo "CHAIN DONE $(date +%m-%d_%H:%M)"
    exit 0
fi

case $mode in
    abb|grb) [ -f "$SRCB" ] || { PYTHONIOENCODING=utf-8 python "$D/gen_zs.py" "$SRCB" || exit 1; }; SRC=$SRCB;;
    bd) SRC=$D/run_zs_bd.jl;;
    *) echo "방법 = abb | grb | bd | chain"; exit 1;;
esac
CODE="$(git -C $P log --oneline -1 | cut -c1-7), 수정 중 $(git -C $P status --short -- docs/nz_ccg_bnp_scripts/gen_zs.py docs/nz_ccg_bnp_scripts/run_zs_bd.jl docs/nz_ccg_bnp_scripts/ccgbp.jl nonzero_sum | wc -l) 파일"

run() {
    local tag=$1; shift
    if grep -qaE "^RESULT" "$tag.log" 2>/dev/null; then echo "== $tag 건너뜀 (RESULT 있음)"; return; fi
    env "$@" julia -t 12,1 --project="$P" "$SRC" > "$tag.log" 2>&1; local ec=$?
    echo "== $tag EXIT $ec $(date +%m-%d_%H:%M)"
    grep -aE "^RESULT" "$tag.log" | cut -c1-360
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

echo "시작 $mode $(date +%m-%d_%H:%M) 코드 [$CODE]"
for r in 0.1 0.2 0.3; do
    for net in $NETS; do for seed in 42 1 2 3 4 5 6 7 8 9; do one $net $seed 2 10 $r; done; done
    echo "MAIN r=$r DONE $(date +%m-%d_%H:%M)"
done
for net in $NETS; do for seed in 42 1 2 3 4; do one $net $seed 3 10 0.2; done; done
echo "SCALE g3 S10 DONE $(date +%m-%d_%H:%M)"
if [ $mode = abb ]; then
    for net in $NETS; do for seed in 42 1 2 3 4; do one $net $seed 3 20 0.2; done; done
    echo "SCALE g3 S20 DONE $(date +%m-%d_%H:%M)"
fi
echo "QUEUE DONE $mode $(date +%m-%d_%H:%M)"
