#!/usr/bin/env bash
# 진단을 차례로 (서버가 비어 있을 때만): g1 x={9:200;10:300;15:200}, 각 300 s. 인자 = "S NW" 목록 (없으면 12-18 의 네 판: S 20·50 × worker 11·1)
cd $HOME/rbng_runs/s50q/diag; export GRB_LICENSE_FILE=$HOME/gurobi.lic; J=$HOME/.juliaup/bin/julia
others() { ps -eo args | grep -E "bin/julia" | grep -vE "diag_nodecost|grep" | wc -l; }
[ "$(others)" -eq 0 ] || { echo "다른 julia 가 돌고 있어 멈춤"; exit 1; }
X="{9:200;10:300;15:200}"
CFGS=("$@"); [ ${#CFGS[@]} -eq 0 ] && CFGS=("20 11" "50 11" "20 1" "50 1")
for cfg in "${CFGS[@]}"; do
  set -- $cfg; s=$1; nw=$2; tag=nc_g1_s${s}_w${nw}; th=$((nw+1))
  echo "== $tag 시작 $(date +%m-%d_%H:%M:%S)"
  env GEO=1 S=$s XS="$X" T=300 NW=$nw NZ_NODELP_LOG=$PWD/$tag.nodes NZ_GCSAFE=1 $J -t $th,1 diag_nodecost.jl > $tag.log 2>&1
  echo "== $tag EXIT $? $(date +%m-%d_%H:%M:%S)"; grep -aE "^SIZE|^RES" $tag.log
done
echo "DIAG DONE $(date +%m-%d_%H:%M)"
