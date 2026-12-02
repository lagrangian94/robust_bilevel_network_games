#!/bin/bash
# zero-sum interdiction, ledger docs/zs_interdiction_config_log.md entry 2: rerun with zsi4.jl (source-sink rule of the exact runs + fresh-solver retry).  Tags main2 and valid2.
#   grid5x5 decisions (rule not applied there) and its two finished evaluations were copied from main / valid, so those jobs are skipped.  ZS_PAR at a time (default 4), log zs_run2.log.
cd "/c/Users/user/AppData/Local/Temp/claude/a31bffbb1639accd/0c3bef0c-6225-47f0-9ca2-86d66b8f1023/scratchpad"
P=${ZS_PAR:-4}; rm -f zs_list2.txt; for n in sioux_falls nobel_us polska abilene grid5x5; do for s in 42 1 2 3 4; do echo "$n $s" >> zs_list2.txt; done; done
echo "START $(date +%H:%M), parallel $P" > zs_run2.log
echo "== main2 dec $(date +%H:%M)" >> zs_run2.log; sed 's/^/dec /; s/$/ ZI_TAG=main2/' zs_list2.txt | xargs -P $P -L 1 bash zsi4_job.sh >> zs_run2.log 2>&1
n=$(grep -c "ZSI_DEC_DONE" zs_run2.log); if [ "$n" != "25" ]; then echo "ZS_ABORT: main2 dec done $n" >> zs_run2.log; exit 1; fi
echo "== main2 eval $(date +%H:%M)" >> zs_run2.log; sed 's/^/eval /; s/$/ ZI_TAG=main2/' zs_list2.txt | xargs -P $P -L 1 bash zsi4_job.sh >> zs_run2.log 2>&1
echo "== valid2 dec $(date +%H:%M)" >> zs_run2.log; sed 's/^/dec /; s/$/ ZI_TAG=valid2 ZI_BOX=0 ZI_DELTA=0.1/' zs_list2.txt | xargs -P $P -L 1 bash zsi4_job.sh >> zs_run2.log 2>&1
echo "ZS_ALL_DONE $(date +%H:%M): eval done $(grep -c "ZSI_EVAL_DONE" zs_run2.log), dec done $(grep -c "ZSI_DEC_DONE" zs_run2.log), FAIL $(grep -c FAIL zs_run2.log)" >> zs_run2.log
