#!/bin/bash
# zero-sum interdiction, ledger docs/zs_interdiction_config_log.md entry 3: seeds 5..9 added to config main2, zsi7.jl, WLS license 926906 per job.
#   Per instance: dec then eval.  ZS_PAR at a time (default 8), log zs_run3.log.  Failed jobs are run once more at the end (finished jobs are skipped by the job script).
cd "/c/Users/user/AppData/Local/Temp/claude/a31bffbb1639accd/0c3bef0c-6225-47f0-9ca2-86d66b8f1023/scratchpad"
P=${ZS_PAR:-8}; LIC=GRB_LICENSE_FILE=C:/Users/user/Downloads/gurobi.lic
rm -f zs_list3.txt; for n in sioux_falls polska nobel_us grid5x5 abilene; do for s in 5 6 7 8 9; do echo "$n $s" >> zs_list3.txt; done; done
one() { bash zsi7_job.sh dec $1 $2 ZI_TAG=main2 $LIC && bash zsi7_job.sh eval $1 $2 ZI_TAG=main2 $LIC; }
export -f one; export LIC
echo "START $(date +%H:%M), parallel $P" > zs_run3.log
xargs -P $P -L 1 bash -c 'one $0 $1' < zs_list3.txt >> zs_run3.log 2>&1
nf=$(grep -c FAIL zs_run3.log); if [ "$nf" != "0" ]; then echo "== retry failed jobs once $(date +%H:%M) ($nf FAIL)" >> zs_run3.log; xargs -P $P -L 1 bash -c 'one $0 $1' < zs_list3.txt >> zs_run3.log 2>&1; fi
de=$(cd zsi/main2; for l in $(sed 's/ /_s/' ../../zs_list3.txt); do grep -l ZSI_EVAL_DONE eval_$l.log 2>/dev/null; done | wc -l)
echo "ZS_RUN3_DONE $(date +%H:%M): eval done $de/25, FAIL lines $(grep -c FAIL zs_run3.log)" >> zs_run3.log
