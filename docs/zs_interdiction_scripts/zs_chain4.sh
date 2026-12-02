#!/bin/bash
# zero-sum interdiction, ledger docs/zs_interdiction_config_log.md entry 4 (config delta): r = 0.3, Coupled delta = 0, 0.1 (C0.3), 0.6 (Product), worlds rho = 1, 0.75, 0; the 50 instances of main2.
#   Per instance: dec then eval, ZS_PAR at a time (default 12), log true_dro/factor_5/logs/zsi/zs_run4.log.  Failed jobs are run once more at the end (finished jobs are skipped).
R="C:/Users/user/robust_bilevel_network_games"; D="$R/docs/zs_interdiction_scripts"; OD="$R/true_dro/factor_5/logs/zsi"; mkdir -p "$OD"; cd "$OD"
P=${ZS_PAR:-12}; export GRB_LICENSE_FILE=C:/Users/user/gurobi.lic
ARGS="ZI_TAG=delta ZI_RADII=0.3 ZI_EXTRA=Cd0.0:0.3:0.0,Cd0.6:0.3:0.6 ZI_RHO=1,0.75,0 GRB_LICENSE_FILE=C:/Users/user/gurobi.lic"
rm -f zs_list4.txt; for n in sioux_falls nobel_us grid5x5 polska abilene; do for s in 42 1 2 3 4 5 6 7 8 9; do echo "$n $s" >> zs_list4.txt; done; done
one() { bash "$D/zsi8_job.sh" dec $1 $2 $ARGS && bash "$D/zsi8_job.sh" eval $1 $2 $ARGS; }
export -f one; export ARGS D
echo "START $(date +%H:%M), parallel $P" > zs_run4.log
xargs -P $P -L 1 bash -c 'one $0 $1' < zs_list4.txt >> zs_run4.log 2>&1
nf=$(grep -c FAIL zs_run4.log); if [ "$nf" != "0" ]; then echo "== retry failed jobs once $(date +%H:%M) ($nf FAIL)" >> zs_run4.log; xargs -P $P -L 1 bash -c 'one $0 $1' < zs_list4.txt >> zs_run4.log 2>&1; fi
de=$(cd delta; for l in $(sed 's/ /_s/' ../zs_list4.txt); do grep -l ZSI_EVAL_DONE eval_$l.log 2>/dev/null; done | wc -l)
echo "ZS_RUN4_DONE $(date +%H:%M): eval done $de/50, FAIL lines $(grep -c FAIL zs_run4.log)" >> zs_run4.log
