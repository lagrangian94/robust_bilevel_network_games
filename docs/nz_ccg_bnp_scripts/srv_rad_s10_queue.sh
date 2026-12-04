#!/usr/bin/env bash
# 2026-12-04 (사용자 "반지름 0.1 0.3 에 대해 입지선정 s=10 을 Ccg ccg(gurobi) benders 돌려바"):
#   원고 계산 성능 표 (tab:loc-comp) 의 반지름 열을 채운다. r = 0.2 판 (md 11.39·11.40, reg13_dd) 과 같은 인스턴스
#   (loc_tkp coupled, δ = r/3, β = 0.4, 상자, 크기 200·300·400, N_B ≤ 3, 시드 1, 지리 1~15, S = 10, λᵁ = 10⁴), TL 3,600 s, 허용오차 0.5%.
#   방법: abb = 우리 B&P (ccgbp.jl, ORACLE=abb), grb = B&P + Gurobi oracle (ORACLE=grb, GRB_CFG 빈 값), bd = Benders (run_loc_tkp.jl, LT_R).
#   코드: ccgbp = 서버 worktree wt_orc (c62dccf, r = 0.2 grb 판과 같음), Benders = wt_s20 (f24e730, r = 0.2 Benders 판과 같음).
#     사본을 만드는 sed 는 srv_orc_s10_queue.sh (root·loc_tkp 두 줄) 와 srv_bd_s10_queue.sh (root·loc_tkp·max_iter 세 줄) 와 같다.
#   스레드: abb -t 12,1 (혼자 먼저), grb -t 16,1 (r = 0.2 grb 판과 같음), bd -t 12,1 + LT_WORKERS 11. grb 와 bd 는 abb 가 끝난 뒤 동시에 돈다
#     (사용자 "스레드 수는 냅두고"). 도는 동안 1 분 부하를 기록한다.
#   작업 폴더 ~/rbng_runs/radq, 로그 loc_g<지리>_r<반지름>_<방법>.log.
#   2026-12-04 시드 인자 (사용자 "수요시드 여러개 주면 되는 거", "둘 다 진행"): 환경 변수 SEED (기본 1, loc_tkp_s20.jl 은 1~4) 를
#     ccgbp 에는 SEED, Benders 에는 LT_SEEDS 로 넘긴다. SEED ≠ 1 이면 로그·줄 출력 이름에 _s<시드> 를 붙인다 (시드 1 은 예전 이름 그대로).
#   사용: [SEED=2] bash srv_rad_s10_queue.sh abb|grb|bd "0.1 0.3" [지리 ...]
#         bash srv_rad_s10_queue.sh chain "0.1 0.3" [지리 ...]   (abb 를 모두 돈 뒤 grb·bd 를 동시에)
set -u
SELF=$(readlink -f "$0")
RB=$HOME/rbng_runs; W=$RB/radq; mkdir -p "$W"; cd "$W" || exit 1
export GRB_LICENSE_FILE=$HOME/gurobi.lic
J=$HOME/.juliaup/bin/julia; WTO=$RB/wt_orc; WTS=$RB/wt_s20
mode=${1:-}; RADS=${2:-}
[ -n "$mode" ] && [ -n "$RADS" ] || { echo "사용: abb|grb|bd|chain \"반지름 목록\" [지리 ...]"; exit 1; }
shift 2; GEOS=${*:-"1 2 3 4 5 6 7 8 9 10 11 12 13 14 15"}
SEED=${SEED:-1}; if [ "$SEED" = 1 ]; then SFX=""; else SFX="_s$SEED"; fi; export SEED

if [ "$mode" = chain ]; then
    echo "chain 시작 $(date +%m-%d_%H:%M) 반지름 [$RADS] 지리 [$GEOS] 시드 $SEED"
    bash "$SELF" abb "$RADS" $GEOS > "$W/lane_abb$SFX.out" 2>&1
    echo "abb 끝 $(date +%m-%d_%H:%M), grb·bd 동시 시작"
    bash "$SELF" grb "$RADS" $GEOS > "$W/lane_grb$SFX.out" 2>&1 &
    bash "$SELF" bd "$RADS" $GEOS > "$W/lane_bd$SFX.out" 2>&1 &
    wait
    echo "CHAIN DONE $(date +%m-%d_%H:%M)"
    exit 0
fi

case $mode in
    abb|grb)
        SRC=$W/ccgbp_rad_$mode.jl; B=$WTO/docs/nz_ccg_bnp_scripts
        sed -e "s|^root = \"C:/Users/user/robust_bilevel_network_games\"|root = \"$WTO\"|" \
            -e "s|^include(joinpath(root, \"nonzero_sum\", \"loc_tkp.jl\")); include|include(\"$RB/srv_src/loc_tkp_s20.jl\"); include|" $B/ccgbp.jl > $SRC
        [ "$(diff $B/ccgbp.jl $SRC | grep -c "^>")" -eq 2 ] || { echo "ccgbp 사본 실패 (바뀐 줄이 2 개가 아님)"; exit 1; }
        if [ $mode = abb ]; then NT=12; else NT=16; fi
        CODE="wt_orc $(git -C $WTO log --oneline -1 | cut -c1-7) 수정 $(git -C $WTO status --short | wc -l)";;
    bd)
        SRC=$W/run_loc_tkp_rad_srv.jl
        sed -e "s|^root = dirname(@__DIR__)|root = \"$WTS\"|" \
            -e "s|^include(joinpath(root, \"nonzero_sum\", \"loc_tkp.jl\")); include|include(\"$RB/srv_src/loc_tkp_s20.jl\"); include|" \
            -e "s|nworkers=nw, time_limit=TL,|nworkers=nw, time_limit=TL, max_iter=10^7,|" $WTS/nonzero_sum/run_loc_tkp.jl > $SRC
        [ "$(diff $WTS/nonzero_sum/run_loc_tkp.jl $SRC | grep -c "^>")" -eq 3 ] || { echo "Benders 사본 실패 (바뀐 줄이 3 개가 아님)"; exit 1; }
        NT=12
        CODE="wt_s20 $(git -C $WTS log --oneline -1 | cut -c1-7) 수정 $(git -C $WTS status --short | wc -l)";;
    *) echo "방법 = abb | grb | bd | chain"; exit 1;;
esac

run() {
    local tag=$1; shift
    ( while true; do cut -d" " -f1 /proc/loadavg >> "$tag.load"; sleep 60; done ) & local smp=$!
    env "$@" $J -t $NT,1 $SRC > "$tag.log" 2>&1; local ec=$?; kill $smp 2>/dev/null
    echo "== $tag EXIT $ec $(date +%m-%d_%H:%M) 부하 $(awk '{s+=$1; if($1>m)m=$1} END{printf "최대 %.1f 평균 %.1f (%d 번)", m, s/NR, NR}' "$tag.load")"
    grep -E "^RESULT" "$tag.log" | cut -c1-360
}

echo "시작 $mode $(date +%m-%d_%H:%M) 반지름 [$RADS] 지리 [$GEOS] 시드 $SEED 스레드 $NT 코드 [$CODE]"
for r in $RADS; do
    for g in $GEOS; do
        case $mode in
            abb|grb) run loc_g${g}_r${r}${SFX}_$mode GEO=$g S=10 SEED=$SEED TL=3600 R=$r ORACLE=$mode GRB_CFG= ;;
            bd)      run loc_g${g}_r${r}${SFX}_bd LT_G=$g LT_S=10 LT_SEEDS=$SEED LT_MODEL=coupled LT_R=$r LT_LAMBDA=1e4 LT_TL=3600 LT_WORKERS=11 ;;
        esac
    done
    echo "RADIUS $r DONE $(date +%m-%d_%H:%M)"
done
echo "QUEUE DONE $mode $(date +%m-%d_%H:%M)"
