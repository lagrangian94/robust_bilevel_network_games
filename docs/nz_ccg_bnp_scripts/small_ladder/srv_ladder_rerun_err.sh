#!/usr/bin/env bash
# 2026-12-13 (사용자 "고침"): ccgbp.jl 허용오차 수정 (INTTOL, 정수 판정·분기 후보 공통 10⁻⁵) 뒤, 사다리 S 20·50 에서
#   "분수 노드인데 분기 변수 없음" 오류로 끝난 B&P 판 (abb·grb) 만 다시 돈다. 처음 난 것은 S 20 L4 시드 4 abb (12-12 23:09).
#   서버 체인 (srv_scale_chain.sh, 인자로 그 PID) 이 끝나기를 기다렸다가 시작한다. 한 번에 한 판.
#   코드: 서버 worktree wt_inttol (수정 커밋 고정). 45d17da (wt_ladder) 와 다른 Julia 줄은 INTTOL 수정뿐이다.
#   사본은 root 한 줄만 서버 경로로 바꾼다 (바뀐 줄 수 검사). 설정·스레드는 srv_ladder_S_queue.sh 와 같다 (TL 600 s, abb -t 12,1, grb -t 16,1).
#   예전 오류 로그는 <태그>_err.log (+ _err.load) 로 옮겨 남기고, 새 판은 같은 이름 <태그>.log 에 쓴다.
#   사용: cd ~/rbng_runs; setsid nohup bash srv_ladder_rerun_err.sh <체인 PID> > ladder_rerun_err.out 2>&1 < /dev/null &
set -u
RB=$HOME/rbng_runs; WT=$RB/wt_inttol; D=$WT/docs/nz_ccg_bnp_scripts
export GRB_LICENSE_FILE=$HOME/gurobi.lic
J=$HOME/.juliaup/bin/julia
PCROOT='C:/Users/user/robust_bilevel_network_games'
CH=${1:?체인 PID}
echo "대기 시작 $(date +%m-%d_%H:%M) (체인 PID $CH)"
while kill -0 "$CH" 2>/dev/null; do sleep 300; done
echo "체인 끝 확인 $(date +%m-%d_%H:%M), 코드 [wt_inttol $(git -C $WT log --oneline -1 | cut -c1-7) 수정 $(git -C $WT status --short | wc -l)]"
for S in 20 50; do
    W=$RB/ladder_S$S; cd "$W" || continue
    BP=$W/ccgbp_inttol.jl
    sed -e "s|^root = \"$PCROOT\"|root = \"$WT\"|" "$D/ccgbp.jl" > "$BP"
    [ "$(diff "$D/ccgbp.jl" "$BP" | grep -c "^>")" -eq 1 ] || { echo "B&P 사본 실패 (바뀐 줄이 1 개가 아님)"; exit 1; }
    for f in $(grep -laE "분기 변수 없음" L*_s*_abb.log L*_s*_grb.log 2>/dev/null); do
        tag=${f%.log}
        grep -qaE "^RESULT" "$f" && continue
        L=$(echo "$tag" | sed -E 's/^L([0-9]+)_s([0-9]+)_.*/\1/'); s=$(echo "$tag" | sed -E 's/^L([0-9]+)_s([0-9]+)_.*/\2/'); m=${tag##*_}
        mv "$f" "${tag}_err.log"; [ -f "$tag.load" ] && mv "$tag.load" "${tag}_err.load"
        if [ "$m" = abb ]; then nt=12; set -- ORACLE=abb; else nt=16; set -- ORACLE=grb GRB_CFG=; fi
        ( while true; do cut -d" " -f1 /proc/loadavg >> "$tag.load"; sleep 60; done ) & smp=$!
        t0=$(date +%s)
        env INST=L GEO=$L S=$S SEED=$s R=0.2 TL=600 "$@" $J -t $nt,1 "$BP" > "$tag.log" 2>&1; ec=$?; kill $smp 2>/dev/null
        echo "== S$S $tag 다시 EXIT $ec $(date +%m-%d_%H:%M) 걸린 시간 $(( $(date +%s) - t0 )) s 부하 $(awk '{s+=$1; if($1>m)m=$1} END{if(NR) printf "최대 %.1f 평균 %.1f (%d 번)", m, s/NR, NR}' "$tag.load")"
        grep -aE "^RESULT" "$tag.log" | cut -c1-360
    done
done
echo "RERUN DONE $(date +%m-%d_%H:%M)"
