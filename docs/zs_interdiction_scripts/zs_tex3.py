# -*- coding: utf-8 -*-
# LaTeX rows for the manuscript tables tab:nig-value (layout of tab:loc-value) and tab:nig-world, from zs_imp3.py's arrays (50 instances, main3, tie rule; zs_tex.py read main2).
import runpy, io, contextlib, numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path("zs_imp3.py")
imp, ig, iz, COLS, GAM, ZET = g["imp"], g["ig"], g["iz"], g["COLS"], g["GAM"], g["ZET"]
f = lambda v: ("$-$%.2f" % -v) if v < -0.005 else "%.2f" % abs(v) if abs(v) < 0.005 else "%.2f" % v
c75 = COLS.index("JU0.75")
def block(idx):
    rows = [("Nominal", "", None)] + [(nm, r, p + r) for nm, p in (("Data-DR", "D"), ("Belief-DR", "B"), ("Coupled-DR", "C")) for r in ("0.1", "0.2", "0.3")]
    Q = {w: [0.0] * len(idx) if w is None else [imp(w, 1, c75)[:, i].mean() for i in idx] for _, _, w in rows}
    M = {w: [0.0] * len(idx) if w is None else [imp(w, 0, c75)[:, i].mean() for i in idx] for _, _, w in rows}
    best = [max(Q[w][k] for _, _, w in rows) for k in range(len(idx))]
    out = []; last = None
    for nm, r, w in rows:
        q = " & ".join(("\textbf{%s}" % f(v)) if abs(v - best[k]) < 1e-9 else f(v) for k, v in enumerate(Q[w]))
        lab = nm if nm != last else ""
        pre = "\addlinespace\n" if (nm != last and last is not None and nm != "Nominal") else ""
        out.append(pre + "%s & %s & %s\\\\" % (lab, r[1:] if False else r, q))
        if w is not None: out.append("& & " + " & ".join("(%s)" % f(v) for v in M[w]) + "\\\\")
        last = nm
    return "\n".join(out)
print("% --- tab:nig-value (a) gamma"); print(block([ig[x] for x in GAM]))
print("% --- tab:nig-value (b) zeta"); print(block([iz[z] for z in ZET]))
W = [("Belief only", "JK"), ("$\rho = 1$", "JU1.0"), ("$\rho = 0.75$", "JU0.75"), ("$\rho = 0.5$", "JU0.5"), ("$\rho = 0$", "JU0.0"), ("Data only", "JD")]
print("% --- tab:nig-world, columns B D C at r = 0.1 then 0.3: q95 (mean)")
for nm, c in W:
    k = COLS.index(c); q = [imp(p + r, 1, k).mean() for r in ("0.1", "0.3") for p in "BDC"]; m = [imp(p + r, 0, k).mean() for r in ("0.1", "0.3") for p in "BDC"]
    cells = []
    for j in range(6):
        blk = q[3 * (j // 3): 3 * (j // 3) + 3]; s = f(q[j]); s = "\textbf{%s}" % s if q[j] == max(blk) else s
        cells.append("%s & (%s)" % (s, f(m[j])))
    print("%s & %s\\\\" % (nm, " & ".join(cells)))
