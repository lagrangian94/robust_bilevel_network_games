#!/bin/bash
# rerun of the 10 evaluations of config main that stopped on "tie-break LP: OTHER_ERROR" (zsi2.jl), now with zsi3.jl (retry from scratch after a solver failure).  4 at a time, log zs_rerun.log.
cd "/c/Users/user/AppData/Local/Temp/claude/a31bffbb1639accd/0c3bef0c-6225-47f0-9ca2-86d66b8f1023/scratchpad"
echo "START $(date +%H:%M)" > zs_rerun.log
sed 's/^/eval /; s/$/ ZI_TAG=main/' zs_rerun_list.txt | xargs -P 4 -L 1 bash zsi3_job.sh >> zs_rerun.log 2>&1
echo "ZS_RERUN_DONE $(date +%H:%M): done $(grep -c "^ZSI_EVAL_DONE" zs_rerun.log), FAIL $(grep -c FAIL zs_rerun.log)" >> zs_rerun.log
