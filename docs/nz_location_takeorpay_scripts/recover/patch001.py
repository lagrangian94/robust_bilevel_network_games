import re
fn = "box/mk_box_copies.py"
t = open(fn, encoding="utf-8").read()
old = '    ("    @constraint(M, sum(d) == 1)\\n",\n     "    @constraint(M, sum(d) == 1)\\n"\n'
new = '    ("    if nz_coupled(nd)\\n",\n'
assert t.count(old) == 1
t = t.replace(old, new)
old2 = '     "        @constraint(M, [s = 1:S], bx.al[s] <= a[s] <= bx.au[s]); @constraint(M, [s = 1:S], bx.dl[s] <= d[s] <= bx.du[s])\\n"\n     "    end\\n"),\n'
new2 = '     "        @constraint(M, [s = 1:S], bx.al[s] <= a[s] <= bx.au[s]); @constraint(M, [s = 1:S], bx.dl[s] <= d[s] <= bx.du[s])\\n"\n     "    end\\n"\n     "    if nz_coupled(nd)\\n"),\n'
assert t.count(old2) == 1
t = t.replace(old2, new2)
open(fn, "w", encoding="utf-8", newline="\n").write(t)
print("patched script")
