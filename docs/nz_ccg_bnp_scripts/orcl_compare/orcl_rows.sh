#!/usr/bin/env bash
# oracle 호출 한 줄씩: 파일 태그, x, lo, hi, t0, 목표, 시간, 상한, 풀이기, 노드, 이완(abb)/상태(grb)
cd ~/rbng_runs
emit() { # emit <그룹> <파일...>
  local g=$1; shift
  for f in "$@"; do
    [ -f "$f" ] || continue
    awk -v G="$g" -v F="$(basename $f .log)" '
      /\[orcl\]/ {
        x=$0; sub(/.*x=/,"",x); sub(/ .*/,"",x)
        s=$0; sub(/.*V in \[/,"",s); split(s,a,/[],]/); lo=a[1]; hi=a[2]; gsub(/ /,"",hi)
        t=$0; sub(/.*t0 /,"",t); sub(/,.*/,"",t); t0=t
        m=$0; sub(/.*목표 /,"",m); split(m,b,/[ (s,]+/); tg=b[1]; tm=b[2]; cap=b[4]
        pend=1; next }
      pend && /α-B&B:/ { n=$0; sub(/.*노드 /,"",n); sub(/,.*/,"",n); r=$0; sub(/.*이완 /,"",r); sub(/s,.*/,"",r)
        print G"\t"F"\t"x"\t"lo"\t"hi"\t"t0"\t"tg"\t"tm"\t"cap"\tabb\t"n"\t"r; pend=0; next }
      pend && /Gurobi Ω:/ { st=$0; sub(/.*Gurobi Ω: /,"",st); sub(/,.*/,"",st); n=$0; sub(/.*노드 /,"",n); sub(/,.*/,"",n)
        print G"\t"F"\t"x"\t"lo"\t"hi"\t"t0"\t"tg"\t"tm"\t"cap"\tgrb\t"n"\t"st; pend=0; next }
    ' "$f"
  done
}
emit zs_g2 zs_rad/zs_*_g2_S10_r0.[123]_abb.log zs_rad/zs_*_g2_S10_r0.[123]_grb.log
emit zs_g3S10 zs_rad/zs_*_g3_S10_r0.2_abb.log zs_rad/zs_*_g3_S10_r0.2_grb.log
emit zs_g3S20 zs_rad/zs_*_g3_S20_r0.2_abb.log zs_rad/zs_*_g3_S20_r0.2_grb.log
emit p2 p2/L4_S*_abb.log p2/L4_S*_grb.log
emit lad10 ladder/L*_abb.log ladder/L*_grb.log
