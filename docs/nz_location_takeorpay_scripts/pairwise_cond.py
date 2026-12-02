# -*- coding: utf-8 -*-
# pairwise_cond.py (2026-12-03): cell-level q95 improvement over Nominal (as fig_pairwise_box.py) only on instances whose decision differs from Nominal's,
#   location (server rerun, instances with ZS_DONE) and zero-sum (main3), r = 0.2, rho = 0.75.  Why the zero-sum boxes are narrow (exact zeros).
import numpy as np, collections, csv, os
ROOT = "C:/Users/user/robust_bilevel_network_games/"; GEO = ROOT + "true_dro/factor_5/logs/locval/geo/zsfin/"; ZS = ROOT + "true_dro/factor_5/logs/zsi/main3/"
def par(x): pr = [p.split(":") for p in x.strip("{}").split(";") if p]; return [int(a) for a, _ in pr], [float(b) for _, b in pr]
def cells(f):
    rd = csv.reader(open(f, encoding="utf-8")); hd = next(rd); k = hd.index("JU0.75"); J = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rd: J[(r[1], r[2])][r[4]].append(float(r[k]))
    return J
def run(items):
    R = collections.defaultdict(list); inst = collections.Counter()
    for f, xs, cost in items:
        J = cells(f)
        for p in "BDC": inst[p] += xs[p] != xs["N"]
        for cl, d in J.items():
            qN = np.quantile(np.array(d[xs["N"]]) + cost(xs["N"]), .95)
            for p in "BDC": R[(p, xs[p] != xs["N"])].append(100 * (qN - np.quantile(np.array(d[xs[p]]) + cost(xs[p]), .95)) / abs(qN))
    return R, inst, len(items)
L = []
for g in range(1, 16):
    for s in range(1, 11):
        lg = GEO + "zs_g%d_s%d.log" % (g, s)
        if not os.path.exists(lg) or "ZS_DONE" not in open(lg, encoding="utf-8", errors="replace").read(): continue
        dec = {r["who"]: r for r in csv.DictReader(open(GEO + "dec_g%d_s%d.csv" % (g, s), encoding="utf-8")) if r["scen"] == "2"}
        q0, c = float(dec["N"]["q0"]), float(dec["N"]["c"])
        L.append((GEO + "eval_g%d_s%d.csv" % (g, s), {"N": dec["N"]["x"], "B": dec["B0.2e"]["x"], "D": dec["D0.2"]["x"], "C": dec["C0.2e"]["x"]}, (lambda q0, c: lambda x: q0 * len(par(x)[0]) + c * sum(par(x)[1]))(q0, c)))
Z = []
for net in ("abilene", "polska", "nobel_us", "grid5x5", "sioux_falls"):
    for s in (42, 1, 2, 3, 4, 5, 6, 7, 8, 9):
        sel = {r["model"]: r["x"] for r in csv.DictReader(open(ZS + "sel_%s_s%d.csv" % (net, s), encoding="utf-8"))}
        Z.append((ZS + "eval_%s_s%d.csv" % (net, s), {"N": sel["N"], "B": sel["B0.2"], "D": sel["D0.2"], "C": sel["C0.2"]}, lambda x: 0.0))
for nm, it in (("location", L), ("zero-sum", Z)):
    R, inst, n = run(it); print("%s (%d instances)" % (nm, n))
    for p in "BDC":
        a = np.array(R[(p, True)]); print("   %s: decision != N in %3d instances (%4.1f%%); on those cells q95 improvement mean %5.2f, q25 %5.2f, median %5.2f, q75 %5.2f, share>0 %4.1f%%, exact 0 %4.1f%%" % (p, inst[p], 100 * inst[p] / n, a.mean(), *np.quantile(a, [.25, .5, .75]), 100 * (a > 1e-9).mean(), 100 * (abs(a) <= 1e-9).mean()))
