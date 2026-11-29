#!/usr/bin/env bash
# 2026-11-29 오후 (사용자 "응 넣고 진행해"): S = 20 15 지리 B&P 회귀를 이 컴퓨터와 서버 cykim 에 나눔. 이 파일 = 서버 몫 (한 번에 하나).
#   코드 = 저장소 ccgbp.jl (2026-11-29 수정판 + 생성기 복사) 를 서버 전용 worktree ~/rbng_runs/wt_s20 에 두고, root 와 loc_tkp 만 바꾼 사본 ~/rbng_runs/ccgbp_s20_srv.jl 로 실행.
#     loc_tkp_s20.jl = wt_s20 의 loc_tkp.jl 에서 시드 hash 만 Julia 1.11 값으로 고정 (서버 Julia 1.13 의 hash 가 달라 인스턴스가 바뀌는 문제, md 11.27 의 (1)).
#   이 컴퓨터와 맞추려고 -t 12,1 (서버 32 스레드 중 12). TL 7,200 s, 나머지는 ccgbp 기본값. 로그 이름 bp17gc_* (gc = 생성기 복사), 작업 폴더 ~/rbng_runs/s20q.
#   사용: bash srv_s20reg_queue.sh 지리 ...
set -u
W=$HOME/rbng_runs/s20q; mkdir -p "$W"; cd "$W" || exit 1
export GRB_LICENSE_FILE=$HOME/gurobi.lic
J=$HOME/.juliaup/bin/julia; SRC=$HOME/rbng_runs/ccgbp_s20_srv.jl
[ $# -ge 1 ] || { echo "지리를 주세요"; exit 1; }
run() { local tag=$1; shift; env "$@" $J -t 12,1 $SRC > "$tag.log" 2>&1; echo "== $tag EXIT $? $(date +%m-%d_%H:%M)"; grep -E "^RESULT" "$tag.log" | cut -c1-320; }
echo "시작 $(date +%m-%d_%H:%M) 지리 $*, worktree $(git -C $HOME/rbng_runs/wt_s20 log --oneline -1 | cut -c1-7) $(git -C $HOME/rbng_runs/wt_s20 status --short | wc -l) 개 수정"
for g in "$@"; do run bp17gc_s20_g$g GEO=$g S=20 TL=7200; done
echo "QUEUE DONE $(date +%m-%d_%H:%M)"
