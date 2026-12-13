#!/usr/bin/env bash
# 2026-12-13 (사용자 "가치 결정은 나중에 정확하게 다시 풀 거니깐 ... 틈틈이 풀면 되는 거고", 결정 0A):
#   zero-sum 가치 실험 (main3) 의 Belief-DR 결정을 정확 해법으로 다시 푼다. 이 PC 에서, 한 번에 한 판.
#   시간을 재는 표가 아니라 결정과 [LB, UB] 만 쓴다 (원고 표의 시간은 서버 판).
#   모형: MODEL=belief (ε̂ = 0, ε̃ = r, 결합 없음), 상자 켬 (ZBOX = 1) = 가치 실험 B<r> 과 같은 집합. γ = 2, S = 10, β = 0.4, λᵁ = 10⁴, TL 3,600 s, 허용오차 0.5%.
#   인스턴스: 다섯 망 × 시드 42·1~9 (가치 실험 50 개) × r 0.1·0.2·0.3. 방법 = Ours (ORACLE=abb).
#   Coupled-DR 은 서버 계산 판 (zs_rad) 의 결정을 쓴다 (150 쌍 중 148 쌍이 국소 탐색과 같음, review_decisions_2026-12-13.md ①).
#   출력: output/zs_belief (gitignore), 로그 zs_<망>_s<시드>_g2_S10_r<r>_belief_abb.log. RESULT 줄이 있는 로그는 건너뛴다.
set -u
P=C:/Users/user/robust_bilevel_network_games; D=$P/docs/nz_ccg_bnp_scripts
W=$P/output/zs_belief; mkdir -p "$W"; cd "$W" || exit 1
export GRB_LICENSE_FILE=C:/Users/user/gurobi.lic
SRC=$W/ccgbp_zs_belief.jl
PYTHONIOENCODING=utf-8 python "$D/gen_zs.py" "$SRC" || exit 1
CODE="$(git -C $P log --oneline -1 | cut -c1-7), 수정 중 $(git -C $P status --short -- docs/nz_ccg_bnp_scripts/gen_zs.py docs/nz_ccg_bnp_scripts/ccgbp.jl nonzero_sum | wc -l) 파일"
echo "시작 $(date +%m-%d_%H:%M) 코드 [$CODE]"
for r in 0.2 0.1 0.3; do
    for net in grid5x5 polska abilene nobel_us sioux_falls; do for seed in 42 1 2 3 4 5 6 7 8 9; do
        tag=zs_${net}_s${seed}_g2_S10_r${r}_belief_abb
        if grep -qaE "^RESULT" "$tag.log" 2>/dev/null; then echo "== $tag 건너뜀"; continue; fi
        env NET=$net ZSEED=$seed ZGAMMA=2 S=10 ZEPS=$r ZBOX=1 TL=3600 ORACLE=abb GRB_CFG= MODEL=belief \
            julia -t 12,1 --project="$P" "$SRC" > "$tag.log" 2>&1; ec=$?
        echo "== $tag EXIT $ec $(date +%m-%d_%H:%M)"
        grep -aE "^RESULT" "$tag.log" | cut -c1-300
    done; done
    echo "r=$r DONE $(date +%m-%d_%H:%M)"
done
echo "QUEUE DONE $(date +%m-%d_%H:%M)"
