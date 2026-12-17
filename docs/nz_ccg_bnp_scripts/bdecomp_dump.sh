#!/usr/bin/env bash
# 임시 진단 (2026-12-18, 사용자 "H 말고 b 도 분기해서 시나리오 서브프라블럼을 분해"): 지리 1 x={9:200;10:300;15:200} 의 노드 LP 를 덤프.
# 저장소 코드 그대로, NZ_LP_DUMP_EVERY (정상 LP 를 N 번째마다, 최대 6 개) 만 켬. 서버가 비어 있을 때만.
cd $HOME/rbng_runs/s50q/diag; export GRB_LICENSE_FILE=$HOME/gurobi.lic; J=$HOME/.juliaup/bin/julia
others() { ps -eo args | grep -E "bin/julia" | grep -vE "diag_nodecost|grep" | wc -l; }
[ "$(others)" -eq 0 ] || { echo "다른 julia 가 돌고 있어 멈춤"; exit 1; }
X="{9:200;10:300;15:200}"
for cfg in "50 8" "20 150"; do
  set -- $cfg; s=$1; every=$2; d=$PWD/dump_s$s; mkdir -p $d; tag=dump_g1_s$s
  echo "== $tag 시작 $(date +%m-%d_%H:%M:%S)"
  env GEO=1 S=$s XS="$X" T=240 NW=11 NZ_NUMERR_DUMP=$d NZ_LP_DUMP_EVERY=$every $J -t 12,1 diag_nodecost.jl > $tag.log 2>&1
  echo "== $tag EXIT $? $(date +%m-%d_%H:%M:%S)"; grep -aE "^SIZE|^RES" $tag.log; ls -la $d | tail -n +2
done
echo "DUMP DONE $(date +%m-%d_%H:%M)"
