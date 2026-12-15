#!/usr/bin/env bash
# 2026-12-16 (사용자 "피씨컴에선 가치결정 이그잭트하게 푸는거 입지선정에서 돌려바", 결정 0A·T1 의 입지 부분):
#   입지 가치 실험 (원고 6.1 가치 절, 서버 lv_run.sh 판 = 대장 4.40) 의 Coupled-DR·Belief-DR 결정을 정확 해법 (Ours = ccgbp.jl, ORACLE abb) 으로 다시 푼다.
#   이 PC 에서, 한 번에 한 판. 시간을 재는 표가 아니라 결정과 [LB, UB] 만 쓴다 (원고 표의 시간은 서버 판).
#   인스턴스: 가치 실험은 서버 Julia 1.13 에서 만든 인스턴스다 (수요 난수 MersenneTwister(hash((4242, seed))) 의 튜플 해시가 1.11·1.12 와 다름).
#     그래서 저장소 생성기 nonzero_sum/loc_tkp.jl 의 사본을 만들어 해시를 서버 1.13.1 값으로 고정한다 (계산 표의 loc_tkp_s20.jl 이 1.11 값으로 고정한 것과 같은 방식).
#     실행 전에 loc_value_fp.jl 로 PC 사본과 서버 (1.13, 저장소 판) 의 150 인스턴스 지문을 맞대어 본다 (지문 파일 fp_pc.txt·fp_srv.txt).
#   모형: MODEL=coupled (ε̂ = ε̃ = r, δ = r/3) = 가치 실험 C_r, MODEL=belief (ε̂ = 0, ε̃ = r, 결합 없음) = B_r. 상자 켬 (make_loc_tkp 기본, |π_s − q̂_s| ≤ r/√S).
#     S 10, β 0.4, N_B 3, 단계 200·300·400, λᵁ 10⁴, TL 3,600 s, 허용오차 0.5%, -t 12,1. Product-DR (δ = ∞) 는 ccgbp.jl 에 MODEL 이 없어 빠짐 (코드 수정 필요).
#   순서: r 0.2 (원고 그림 1) Coupled → Belief, 그다음 r 0.3, r 0.1. 블록 안은 시드 바깥·지리 안쪽 (중간에 멈춰도 지리 15 곳에 고르게 퍼진 표본).
#   출력: output/loc_value_exact (gitignore), 로그 loc_g<지리>_s<시드>_r<r>_<모형>_abb.log. RESULT 줄이 있는 로그는 건너뛴다.
set -u
P=C:/Users/user/robust_bilevel_network_games; D=$P/docs/nz_ccg_bnp_scripts
W=$P/output/loc_value_exact; mkdir -p "$W"; cd "$W" || exit 1
export GRB_LICENSE_FILE=C:/Users/user/gurobi.lic
J=C:/Users/user/AppData/Local/Programs/Julia-1.11.2/bin/julia
# 서버 Julia 1.13.1 의 hash((4242, s)), s = 1..10 (2026-12-16 서버에서 출력)
H113='Dict(1 => 0x08c358b69f3d9803, 2 => 0x9d84bb62032bfa6a, 3 => 0x8362ba0ab2f2971a, 4 => 0x7a51fd6b2648b149, 5 => 0x8c82bb51c43cf7ee, 6 => 0x030bd41559c2eccb, 7 => 0xb9e6e03d0ca980f4, 8 => 0xbf04b93ca1773e3b, 9 => 0xacde9722d80e2b1a, 10 => 0x7f2d303b6425db38)'
GEN=$W/loc_tkp_h113.jl
sed -e "s|MersenneTwister(hash((4242, seed)))|MersenneTwister(get(() -> error(\"loc_tkp_h113: 이 seed 의 Julia 1.13 hash 값이 없음\"), $H113, seed))|" \
    -e "s|@__DIR__|\"$P/nonzero_sum\"|g" $P/nonzero_sum/loc_tkp.jl > $GEN
[ "$(diff $P/nonzero_sum/loc_tkp.jl $GEN | grep -c "^>")" -eq 4 ] || { echo "생성기 사본 실패 (바뀐 줄이 4 개가 아님: 머리말 9 줄, 경로 31·34 줄, 난수 92 줄)"; exit 1; }
SRC=$W/ccgbp_loc_value.jl
sed -e "s|^include(joinpath(root, \"nonzero_sum\", \"loc_tkp.jl\")); include|include(\"$GEN\"); include|" $D/ccgbp.jl > $SRC
[ "$(diff $D/ccgbp.jl $SRC | grep -c "^>")" -eq 1 ] || { echo "실행기 사본 실패 (바뀐 줄이 1 개가 아님)"; exit 1; }
[ "${1:-}" = "gen" ] && { echo "사본만 만듦: $GEN, $SRC"; exit 0; }
cmp -s fp_pc.txt fp_srv.txt || { echo "지문 불일치 또는 없음 (fp_pc.txt·fp_srv.txt): 먼저 loc_value_fp.jl 로 맞대기"; exit 1; }
CODE="$(git -C $P log --oneline -1 | cut -c1-7), 수정 중 $(git -C $P status --short -- docs/nz_ccg_bnp_scripts/ccgbp.jl nonzero_sum | wc -l) 파일"
echo "시작 $(date +%m-%d_%H:%M) 코드 [$CODE]"
for r in 0.2 0.3 0.1; do
    for model in coupled belief; do
        for seed in 1 2 3 4 5 6 7 8 9 10; do for g in $(seq 1 15); do
            tag=loc_g${g}_s${seed}_r${r}_${model}_abb
            if grep -qaE "^RESULT" "$tag.log" 2>/dev/null; then echo "== $tag 건너뜀"; continue; fi
            env INST=geo GEO=$g SEED=$seed S=10 R=$r MODEL=$model TL=3600 ORACLE=abb GRB_CFG= \
                $J -t 12,1 --project="$P" "$SRC" > "$tag.log" 2>&1; ec=$?
            echo "== $tag EXIT $ec $(date +%m-%d_%H:%M)"
            grep -aE "^RESULT" "$tag.log" | cut -c1-300
        done; done
        echo "r=$r $model DONE $(date +%m-%d_%H:%M)"
    done
done
echo "QUEUE DONE $(date +%m-%d_%H:%M)"
