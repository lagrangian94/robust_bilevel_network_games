#!/usr/bin/env bash
# 2026-12-05 밤 (사용자 "남기고 가볍게"): 범용 bilevel 풀이기 MibS 의 가벼운 비교 (Silva et al. 2026 의 MIX++ 부록과 같은 틀).
#   범용 MIBLP 풀이기는 Belief-DR (ε̂ = 0) 에만 적용된다 (ε̂ > 0 이면 하위 문제에 CVaR 가중치 × φ 쌍선형이 남음, 현황 문서 9 절).
#   인스턴스: zero-sum 다섯 망 × 시드 42, γ = 2, S = 10, ε̃ = 0.2 (상자 ε̃/√S), β = 0.4 (k = 6), Belief-DR (ε̂ 0, 결합 없음).
#   방법 (모두 단일 스레드, TL 3,600 s, Silva 처럼 자원 차이를 없앰):
#     mibs = MibS 1.2.2 공식 빌드, 기본 설정 (하위 MILP 는 SYMPHONY), 입력은 nonzero_sum/nz_mibs.jl (mibs_val.jl, NX = 0) 이 쓴 MPS·aux
#     abb  = Ours (gen_zs.py 로 만든 zero-sum B&P, MODEL = belief), -t 1,1
#   출력: ~/rbng_runs/mibs, 로그 <망>_<방법>.log. RESULT (Ours) 또는 MibS 끝 줄이 있으면 건너뛴다.
#   코드: 서버 worktree wt_p2 (저장소 커밋), MibS 는 ~/opt/mibs-1.2.2/bin/mibs.
set -u
RB=$HOME/rbng_runs; WT=$RB/wt_p2; D=$WT/docs/nz_ccg_bnp_scripts
W=$RB/mibs; mkdir -p "$W"; cd "$W" || exit 1
export GRB_LICENSE_FILE=$HOME/gurobi.lic
J=$HOME/.juliaup/bin/julia; MIBS=$HOME/opt/mibs-1.2.2/bin/mibs
NETS="grid5x5 polska abilene nobel_us sioux_falls"
PCROOT='C:/Users/user/robust_bilevel_network_games'
SRC=$W/ccgbp_zs_mibs.jl
PYTHONIOENCODING=utf-8 python3 "$D/gen_zs.py" "$SRC.tmp" > /dev/null || { echo "gen_zs.py 실패"; exit 1; }
sed -e "s|^root = \"$PCROOT\"|root = \"$WT\"|" "$SRC.tmp" > "$SRC"
[ "$(diff "$SRC.tmp" "$SRC" | grep -c "^>")" -eq 1 ] || { echo "B&P 사본 실패 (바뀐 줄이 1 개가 아님)"; exit 1; }
rm -f "$SRC.tmp"
CODE="wt_p2 $(git -C $WT log --oneline -1 | cut -c1-7) 수정 $(git -C $WT status --short | wc -l)"
echo "MibS 비교 시작 $(date +%m-%d_%H:%M) 코드 [$CODE]"
for net in $NETS; do
    tag=${net}_s42_g2_S10
    # MPS·aux 쓰기 (검증 없이)
    if [ ! -f "$tag.aux" ]; then
        ROOT=$WT NET=$net ZSEED=42 ZGAMMA=2 S=10 ZEPS=0.2 ZBETA=0.4 NX=0 OUT=$W/$tag $J -t 1 "$D/mibs/mibs_val.jl" > "$tag.write.log" 2>&1
        grep -aE "^\[mibs_val\] 썼음" "$tag.write.log" | sed 's/.*: 하위/하위/' || true
    fi
    if ! grep -qaE "Search completed|Reached time limit|No solution|Optimal solution" "${tag}_mibs.log" 2>/dev/null; then
        t0=$(date +%s)
        timeout 4000 $MIBS -Alps_instance $tag.mps -MibS_auxiliaryInfoFile $tag.aux -Alps_timeLimit 3600 > "${tag}_mibs.log" 2>&1
        echo "== ${tag}_mibs EXIT $? $(( $(date +%s) - t0 ))s $(date +%m-%d_%H:%M)"
        grep -aE "Cost =|No solution|gap is|Reached time" "${tag}_mibs.log" | head -4
    fi
    if ! grep -qaE "^RESULT" "${tag}_abb.log" 2>/dev/null; then
        MODEL=belief NET=$net ZSEED=42 ZGAMMA=2 S=10 ZEPS=0.2 ZBETA=0.4 ZBOX=1 TL=3600 ORACLE=abb $J -t 1,1 "$SRC" > "${tag}_abb.log" 2>&1
        echo "== ${tag}_abb EXIT $? $(date +%m-%d_%H:%M)"; grep -aE "^RESULT" "${tag}_abb.log" | cut -c1-300
    fi
done
echo "MIBS DONE $(date +%m-%d_%H:%M)"
