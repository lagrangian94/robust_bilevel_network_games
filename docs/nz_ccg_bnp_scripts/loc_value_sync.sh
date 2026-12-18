#!/usr/bin/env bash
# 2026-12-19 (사용자 "서버도 쓰기"): PC 큐 (loc_value_exact.sh) 와 서버 레인 (srv_loc_value_lanes.sh) 사이의 판 나누기. PC 에서 10 분마다:
#   1) PC 가 시작한 판 (output/loc_value_exact 의 로그가 있는 판) 목록을 서버 lvx/pc_tags.txt 로 올린다. 서버 레인은 이 판을 건너뛴다.
#   2) 서버에서 끝난 판 (RESULT 줄 있음) 의 로그를 srv/ 로 받는다. PC 에 같은 이름의 로그가 아직 없으면 PC 폴더에도 복사해 PC 큐가 건너뛰게 한다
#      (PC 가 이미 시작한 판의 로그는 건드리지 않는다).
#   PC 큐가 QUEUE DONE 이고 서버 레인 둘이 끝나면 마지막으로 한 번 더 받고 끝낸다.
set -u
W=C:/Users/user/robust_bilevel_network_games/output/loc_value_exact; R=swkim@141.223.44.122; RW=rbng_runs/lvx
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
mkdir -p $W/srv; cd $W || exit 1
sync1() {
    ls loc_g*_abb.log 2>/dev/null | sed 's/\.log$//' > pc_tags.txt
    scp -q -o BatchMode=yes pc_tags.txt $R:$RW/pc_tags.txt.tmp && $SSH $R "mv $RW/pc_tags.txt.tmp $RW/pc_tags.txt" || { echo "올리기 실패 $(date +%m-%d_%H:%M)"; return; }
    local n=0
    for f in $($SSH $R "cd $RW/logs 2>/dev/null && grep -laE '^RESULT' loc_g*_abb.log 2>/dev/null"); do
        [ -f srv/$f ] || { scp -q -o BatchMode=yes $R:$RW/logs/$f srv/$f || continue; n=$((n+1)); }
        [ -e $f ] || cp srv/$f $f
    done
    [ $n -gt 0 ] && echo "$(date +%m-%d_%H:%M) 서버 판 $n 개 받음 (srv/ 모두 $(ls srv | wc -l))"
}
echo "동기화 시작 $(date +%m-%d_%H:%M)"
while true; do
    sync1
    if grep -qa "QUEUE DONE" queue.out && [ "$($SSH $R "ls $RW/lane1.done $RW/lane2.done 2>/dev/null | wc -l")" = "2" ]; then
        sync1; echo "동기화 끝 $(date +%m-%d_%H:%M)"; break
    fi
    sleep 600
done
