#!/bin/bash
# zero-sum interdiction value analysis (ledger docs/zs_interdiction_config_log.md, entry 1): 25 instances (5 networks x seeds 42, 1, 2, 3, 4), ZS_PAR at a time (default 4).
#   phase 1: decisions of config main (box, delta = r/3)   phase 2: evaluation of config main   phase 3: decisions of config valid (no box, delta 0.1) for the comparison with the exact runs.
#   Log zs_run.log.  Jobs already done are skipped by zsi2_job.sh, so the chain can be restarted.
cd "/c/Users/user/AppData/Local/Temp/claude/a31bffbb1639accd/0c3bef0c-6225-47f0-9ca2-86d66b8f1023/scratchpad"
P=${ZS_PAR:-4}; rm -f zs_list.txt; for n in abilene polska nobel_us grid5x5 sioux_falls; do for s in 42 1 2 3 4; do echo "$n $s" >> zs_list.txt; done; done
echo "START $(date +%H:%M), parallel $P" > zs_run.log
echo "== main dec $(date +%H:%M)" >> zs_run.log; sed 's/^/dec /; s/$/ ZI_TAG=main/' zs_list.txt | xargs -P $P -L 1 bash zsi2_job.sh >> zs_run.log 2>&1
n=$(grep -c "^ZSI_DEC_DONE" zs_run.log); if [ "$n" != "25" ]; then echo "ZS_ABORT: main dec done $n" >> zs_run.log; exit 1; fi
echo "== main eval $(date +%H:%M)" >> zs_run.log; sed 's/^/eval /; s/$/ ZI_TAG=main/' zs_list.txt | xargs -P $P -L 1 bash zsi2_job.sh >> zs_run.log 2>&1
echo "== valid dec $(date +%H:%M)" >> zs_run.log; sed 's/^/dec /; s/$/ ZI_TAG=valid ZI_BOX=0 ZI_DELTA=0.1/' zs_list.txt | xargs -P $P -L 1 bash zsi2_job.sh >> zs_run.log 2>&1
echo "ZS_ALL_DONE $(date +%H:%M): main eval $(grep -c "^ZSI_EVAL_DONE" zs_run.log), dec lines $(grep -c "^ZSI_DEC_DONE" zs_run.log), FAIL $(grep -c FAIL zs_run.log)" >> zs_run.log
