#!/bin/bash
# ledger entry 2: the 5 evaluations of main2 that failed with zsi5.jl, rerun with zsi6.jl (Gurobi for a cost whose rebuilt HiGHS models fail).  6 at a time, log zs_rerun6.log.
cd "/c/Users/user/AppData/Local/Temp/claude/a31bffbb1639accd/0c3bef0c-6225-47f0-9ca2-86d66b8f1023/scratchpad"
echo "START $(date +%H:%M)" > zs_rerun6.log
sed 's/^/eval /; s/$/ ZI_TAG=main2/' zs_rerun6_list.txt | xargs -P 5 -L 1 bash zsi6_job.sh >> zs_rerun6.log 2>&1
echo "ZS_RERUN6_DONE $(date +%H:%M): done $(grep -c "^ZSI_EVAL_DONE" zs_rerun6.log), FAIL $(grep -c FAIL zs_rerun6.log)" >> zs_rerun6.log
