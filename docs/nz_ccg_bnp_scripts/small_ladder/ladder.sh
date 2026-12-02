#!/usr/bin/env bash
# 2026-12-02 (사용자 "돌려"): 발표용 사다리. 옛 L 인스턴스 (Goyal §7.3 / Y–K 7.2 의 B 후보·N_B) 에 원고 모형 (약정 물량 + 크기 단계 200·300·400) 을 얹은 판.
#   L4 = B 2/2 (|X| 16), L3 = 3/3 (64), L6 = 5/5 (1,024). 지리 1~15 = 13/3 (8,464) 은 기존 기록.
#   세 방법: 우리 B&P (ccgbp, oracle α-B&B), Gurobi oracle B&P (ORACLE=grb, 구성 빈 값), Benders (Algorithm 1, run_loc_tkp 사본).
#   공통: coupled r 0.2 (δ r/3), β 0.4, λᵁ 10⁴, S 10, 시드 1, TL 600 s, 이 컴퓨터 -t 12,1, 하나씩.
#   1 단계: L6 을 우리 B&P 로 먼저. Optimal 이면 나머지 8 판, 아니면 멈춤 (사용자와 정한 순서).
D=/c/Users/user/AppData/Local/Temp/claude/a31bffbb1639accd/310f4530-ff69-4912-9a26-69df1bdd76ba/scratchpad/ltk; cd $D
R=/c/Users/user/robust_bilevel_network_games; export GRB_LICENSE_FILE=C:/Users/user/gurobi.lic
J="julia -t 12,1 --project=$R"; TLP=${TLP:-600}
abb() { local L=$1; GEO=$L S=10 TL=$TLP $J $D/ccgbp_L.jl > abb_L${L}.log 2>&1
        echo "abb L$L EXIT $? $(date +%H:%M)"; grep -E "^RESULT" abb_L${L}.log | cut -c1-220; }
grb() { local L=$1; GEO=$L S=10 TL=$TLP ORACLE=grb $J $D/ccgbp_L.jl > grb_L${L}.log 2>&1
        echo "grb L$L EXIT $? $(date +%H:%M)"; grep -E "^RESULT" grb_L${L}.log | cut -c1-220; }
bd()  { local L=$1; LT_G=$L LT_S=10 LT_SEEDS=1 LT_MODEL=coupled LT_R=0.2 LT_LAMBDA=1e4 LT_TL=$TLP LT_WORKERS=11 $J $D/run_loc_tkp_L.jl > bd_L${L}.log 2>&1
        echo "bd  L$L EXIT $? $(date +%H:%M)"; grep -E "^RESULT" bd_L${L}.log | cut -c1-260; }
abb 6
if ! grep -qE "^RESULT.*Optimal" abb_L6.log; then echo "L6 우리 B&P 가 Optimal 아님 → 멈춤"; echo LADDER STOP; exit 0; fi
for c in abb:4 grb:4 bd:4 abb:3 grb:3 bd:3 grb:6 bd:6; do IFS=: read -r m L <<< "$c"; $m $L; done
echo LADDER DONE
