# agg_zs2.py (2026-11-19 밤, ledger entry 3) = agg_zs.py + seed list as the second argument: python agg_zs2.py <tag> <seeds, comma-separated>.  JSON output agg_zs_<tag>_<n>.json.
# -*- coding: utf-8 -*-
# Zero-sum interdiction value analysis (ledger docs/zs_interdiction_config_log.md entry 1, prediction Z1): aggregation of zsi/<tag>/{sel,dec,eval}_<net>_s<seed>.csv.
#   Per instance: cell average (30 cells gamma x zeta, M = 100) of the mean and of the q95 of the leader's cost, model minus Nominal, % of Nominal's cost at q̂.
#   Columns (worlds): JK (truth q̂, belief p), JD (truth p, belief q̂), JU rho (truth p, belief rho p + (1 - rho) p2).  Lower cost is better: negative = better than Nominal.
#   SE clustered by network (5 clusters, so the per-network table is printed too).  Usage: python agg_zs.py [tag]   (default main).  Output: printed tables and agg_zs_<tag>.json.
import csv, collections, json, os, sys, numpy as np
TAG = sys.argv[1] if len(sys.argv) > 1 else "main"
B = "C:/Users/user/AppData/Local/Temp/claude/a31bffbb1639accd/0c3bef0c-6225-47f0-9ca2-86d66b8f1023/scratchpad/zsi/" + TAG + "/"
NETS = ("abilene", "polska", "nobel_us", "grid5x5", "sioux_falls"); SEEDS = tuple(int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "42,1,2,3,4").split(",")); RAD = ("0.1", "0.2", "0.3"); MOD = (("Belief-only", "B"), ("Data-DR", "D"), ("Coupled", "C"))
COLS = ["JK", "JD", "JU1.0", "JU0.75", "JU0.5", "JU0.25", "JU0.0"]; CN = ["belief only", "truth only", "rho 1", "rho 0.75", "rho 0.5", "rho 0.25", "rho 0"]; NC = len(COLS)
def se(v, g):
    v = np.asarray(v, float); g = np.asarray(g); m = v.mean(); G = np.unique(g)
    if len(G) < 2: return m, float("nan")
    e = np.array([(v[g == k] - m).sum() for k in G]); return m, np.sqrt((e ** 2).sum() * len(G) / (len(G) - 1)) / len(v)
T = collections.defaultdict(list); G = []; DECS = []; DMG = collections.defaultdict(list); LVL = []
for net in NETS:
    for s in SEEDS:
        f = B + "eval_%s_s%d.csv" % (net, s)
        if not os.path.exists(f) or not os.path.exists(B + "dec_%s_s%d.csv" % (net, s)): continue
        dec = {r["who"]: r for r in csv.DictReader(open(B + "dec_%s_s%d.csv" % (net, s), encoding="utf-8"))}
        rd = csv.reader(open(f, encoding="utf-8")); hd = next(rd); assert hd[5:] == COLS, hd
        J = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rd: J[(float(r[1]), float(r[2]))][r[4]].append([float(v) for v in r[5:]])
        cells = sorted(J)
        if len(cells) != 30 or any(len(J[c][dec["N"]["x"]]) != 100 for c in cells): print("incomplete, skipped:", net, s); continue
        L = float(dec["N"]["Vq"]) / 100; harsh = [i for i, c in enumerate(cells) if c[0] <= 0.3]; quiet = [i for i, c in enumerate(cells) if c[0] >= 3]
        def st(w):
            a = np.array([J[c][dec[w]["x"]] for c in cells]) / L                 # cells x M x cols
            mu = a.mean(1); q = np.quantile(a, .95, axis=1)                        # cells x cols
            return np.r_[mu.mean(0), q.mean(0), q[harsh].mean(0), q[quiet].mean(0)]
        n = st("N"); G.append(net); LVL.append(n); DECS.append({w: dec[w]["x"] for w in dec})
        for w in dec:
            v = st(w); T[w].append(v - n); vq = float(dec[w]["Vq"]) / L
            DMG[w].append(np.r_[v[NC:NC + 3] - vq, v[0:3] - vq, vq - 100.0])          # q95 damage (belief only, truth only, both at rho 1), mean damage, in-sample cost above Nominal
G = np.array(G); n = len(G); f = lambda v: "%+6.2f ± %.2f" % se(v, G)
print("config %s: %d instances (%s)" % (TAG, n, ", ".join("%s %d" % (k, (G == k).sum()) for k in NETS)))
if n == 0: sys.exit()
LVL = np.array(LVL); T = {w: np.array(v) for w, v in T.items()}; DMG = {w: np.array(v) for w, v in DMG.items()}
print("worlds: " + " | ".join(CN))
print("Nominal level (%% of its cost at q̂): mean " + " | ".join("%.1f" % LVL[:, k].mean() for k in range(NC)) + " ; q95 " + " | ".join("%.1f" % LVL[:, NC + k].mean() for k in range(NC)))
OUT = {}
print("\n== model minus Nominal, %% of Nominal's cost at q̂ (negative = better)")
for nm, p in MOD:
    for r in RAD:
        w = p + r
        if w not in T: continue
        OUT[w] = {"q95": [se(T[w][:, NC + k], G) for k in range(NC)], "mean": [se(T[w][:, k], G) for k in range(NC)]}
        print("%-12s %s  q95  " % (nm, r) + " | ".join(f(T[w][:, NC + k]) for k in range(NC)))
        print("%-12s %s  mean " % (nm, r) + " | ".join(f(T[w][:, k]) for k in range(NC)))
print("\n== paired Coupled - Data-DR (negative = Coupled better)")
for r in RAD:
    if "C" + r in T and "D" + r in T:
        d = T["C" + r] - T["D" + r]; print("   %s  q95  " % r + " | ".join(f(d[:, NC + k]) for k in range(NC))); print("   %s  mean " % r + " | ".join(f(d[:, k]) for k in range(NC)))
print("\n== q95 at rho 1, harsh cells (gamma <= 0.3) | quiet cells (gamma >= 3), model minus Nominal")
for nm, p in MOD:
    for r in RAD:
        w = p + r
        if w in T: print("   %-12s %s  %s | %s" % (nm, r, f(T[w][:, 2 * NC + 2]), f(T[w][:, 3 * NC + 2])))
print("\n== damage of each model's own decision above its cost at q̂, %% of Nominal's cost at q̂: q95 belief only | truth only | both (rho 1) || mean belief only | truth only | both || in-sample cost above Nominal")
for w in ["N"] + [p + r for _, p in MOD for r in RAD]:
    if w in DMG: print("   %-5s " % w + " | ".join(f(DMG[w][:, k]) for k in range(3)) + " || " + " | ".join(f(DMG[w][:, 3 + k]) for k in range(3)) + " || " + f(DMG[w][:, 6]))
if "N" in DMG: d = DMG["N"]; print("   Nominal: both - truth only %s, both - (belief only + truth only) %s" % (f(d[:, 2] - d[:, 1]), f(d[:, 2] - d[:, 0] - d[:, 1])))
print("\n== decisions")
for nm, p in MOD:
    for r in RAD:
        w = p + r
        if w not in T: continue
        line = "   %-12s %s  differs from Nominal %2d/%d" % (nm, r, sum(d[w] != d["N"] for d in DECS), n)
        if p != "D" and "D" + r in T: line += ", same as Data-DR %2d/%d" % (sum(d[w] == d["D" + r] for d in DECS), n)
        print(line)
print("\n== per network, radius 0.3: q95 at rho 1 (mean cost at rho 1) for Data-DR | Coupled, and Coupled q95 in the belief-only world")
for k in NETS:
    m = G == k
    if m.any() and "C0.3" in T: print("   %-12s n %d  D %+6.2f (%+5.2f) | C %+6.2f (%+5.2f) | C belief-only world %+6.2f" % (k, m.sum(), T["D0.3"][m, NC + 2].mean(), T["D0.3"][m, 2].mean(), T["C0.3"][m, NC + 2].mean(), T["C0.3"][m, 2].mean(), T["C0.3"][m, NC].mean()))
json.dump({w: {k: [[float(a), float(b)] for a, b in v] for k, v in d.items()} for w, d in OUT.items()}, open("agg_zs_%s_%s.json" % (TAG, "-".join(map(str, SEEDS))), "w"))
