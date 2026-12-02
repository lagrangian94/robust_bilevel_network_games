#!/bin/bash
# ledger entry 2: the 6 evaluations of main2 that failed with zsi4.jl, rerun with zsi5.jl (rebuild of the response models after a failure).  6 at a time, log zs_rerun5.log.
cd "/c/Users/user/AppData/Local/Temp/claude/a31bffbb1639accd/0c3bef0c-6225-47f0-9ca2-86d66b8f1023/scratchpad"
echo "START $(date +%H:%M)" > zs_rerun5.log
sed 's/^/eval /; s/$/ ZI_TAG=main2/' zs_rerun5_list.txt | xargs -P 6 -L 1 bash zsi5_job.sh >> zs_rerun5.log 2>&1
echo "ZS_RERUN5_DONE $(date +%H:%M): done $(grep -c "^ZSI_EVAL_DONE" zs_rerun5.log), FAIL $(grep -c FAIL zs_rerun5.log)" >> zs_rerun5.log
