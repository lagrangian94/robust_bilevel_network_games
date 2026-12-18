#!/usr/bin/env bash
# 2026-12-19 (사용자 "서버도 쓰기"): 입지 가치 결정 정확 재풀이 (PC 큐 loc_value_exact.sh 와 같은 900 판) 를 서버에서도 나눠 푼다.
#   PC 는 r 0.2 belief → r 0.3 coupled → r 0.3 belief → r 0.1 coupled → r 0.1 belief 를 앞에서부터 푼다 (시드 바깥·지리 안쪽).
#   서버는 r 0.2 belief 를 뒤에서부터 (원고 그림 1 의 r 0.2 를 먼저 끝내려고), 그다음 r 0.1 belief → r 0.1 coupled → r 0.3 belief → r 0.3 coupled 를 뒤에서부터 푼다.
#   레인 둘이 claim/<tag> 디렉터리 (mkdir 는 원자적) 로 판을 나눈다. PC 가 이미 시작한 판 (pc_tags.txt, PC 의 loc_value_sync.sh 가 10 분마다 올림) 은 건너뛴다.
#   코드: wt_lvx (origin/main 2aad791, 수정 없음). 실행기는 ccgbp.jl 의 root 한 줄만 바꾼 사본. PC 와 다른 것은 PC 작업 트리의 nz_alpha_bnb_dr.jl 미커밋 수정 (slope 인자, 기본 :none 이라 ccgbp.jl 판에는 영향 없음) 뿐.
#   생성기: 저장소 loc_tkp.jl 그대로. 서버 Julia 1.13 이라 가치 실험 인스턴스와 같다 (fp_lvx.txt 를 PC 의 fp_pc.txt 와 맞댐).
#   설정은 PC 판과 같음: S 10, TL 3,600 s, ORACLE abb, GRB_CFG 빈 값, -t 12,1. 시간은 쓰지 않는다 (결정과 [LB, UB] 만).
#   사용: bash srv_loc_value_lanes.sh <레인 번호> [check]   (check 이면 먼저 PC 에서 끝난 g1 s1 r0.2 coupled 를 check/ 에 풀어 맞대 본다)
set -u
W=$HOME/rbng_runs/lvx; WT=$HOME/rbng_runs/wt_lvx; J=$HOME/.juliaup/bin/julia; SRC=$W/ccgbp_lvx.jl
export GRB_LICENSE_FILE=$HOME/gurobi.lic
lane=$1; mkdir -p $W/logs $W/claim $W/check $W/lane$lane; cd $W/lane$lane || exit 1
[ "$(git -C $WT rev-parse --short HEAD)" = "2aad791" ] && [ -z "$(git -C $WT status --short)" ] || { echo "wt_lvx 가 2aad791 깨끗한 상태가 아님"; exit 1; }
[ "$(diff $WT/docs/nz_ccg_bnp_scripts/ccgbp.jl $SRC | grep -c '^>')" -eq 1 ] || { echo "실행기 사본이 ccgbp.jl 과 한 줄만 다른 게 아님"; exit 1; }
cmp -s $W/fp_lvx.txt $W/fp_pc.txt || { echo "인스턴스 지문 불일치 (fp_lvx.txt vs fp_pc.txt)"; exit 1; }
run1() {  # run1 <로그> <g> <seed> <r> <model>
    env INST=geo GEO=$2 SEED=$3 S=10 R=$4 MODEL=$5 TL=3600 ORACLE=abb GRB_CFG= $J -t 12,1 $SRC > "$1" 2>&1; local ec=$?
    echo "== $(basename $1 .log) EXIT $ec $(date +%m-%d_%H:%M)"; grep -aE "^RESULT" "$1" | cut -c1-300
}
order() {
    for blk in "0.2 belief" "0.1 belief" "0.1 coupled" "0.3 belief" "0.3 coupled"; do
        set -- $blk
        for seed in 10 9 8 7 6 5 4 3 2 1; do for g in $(seq 15 -1 1); do echo "$g $seed $1 $2"; done; done
    done
}
echo "레인 $lane 시작 $(date +%m-%d_%H:%M) 코드 [$(git -C $WT log --oneline -1 | cut -c1-7)]"
[ "${2:-}" = "check" ] && run1 $W/check/loc_g1_s1_r0.2_coupled_abb.log 1 1 0.2 coupled
order | while read g seed r model; do
    tag=loc_g${g}_s${seed}_r${r}_${model}_abb
    grep -qaE "^RESULT" $W/logs/$tag.log 2>/dev/null && continue
    grep -qx "$tag" $W/pc_tags.txt 2>/dev/null && continue
    mkdir $W/claim/$tag 2>/dev/null || continue
    run1 $W/logs/$tag.log $g $seed $r $model
done
echo "레인 $lane DONE $(date +%m-%d_%H:%M)"; touch $W/lane$lane.done
