#!/bin/bash
# lvh_chain.sh (2026-12-03): lvh_run.sh over the 150 instances, LV_PAR at a time (default 30).  Log ~/rbng_runs/locval/lvh_main.log.
D=/home/swkim/rbng_runs/locval/repo/docs/nz_location_takeorpay_scripts; P=${LV_PAR:-30}; L=/home/swkim/rbng_runs/locval/lvh_main.log
echo "START $(date +%m-%d_%H:%M), parallel $P" >> $L
for g in $(seq 1 15); do for s in $(seq 1 10); do echo "$g $s"; done; done | xargs -P $P -L 1 bash $D/lvh_run.sh >> $L 2>&1
echo "LVH_ALL_DONE $(date +%m-%d_%H:%M): $(grep -c '^LVH_DONE' $L) done, FAIL lines $(grep -c FAIL $L)" >> $L
