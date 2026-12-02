# -*- coding: utf-8 -*-
# Zero-sum interdiction, ledger docs/zs_interdiction_config_log.md entry 4 (config delta): improvement over Nominal by coupling radius delta and world rho,
#   the zero-sum counterpart of the location table tab:loc-coupling.  Same measure as zs_imp.py: per instance and cell (gamma, zeta),
#   I = 100 (m_N - m) / |m_N| with m = mean or 95% quantile over the 100 draws, averaged over the 30 cells, then over the 50 instances (SE clustered by network).
#   delta = 0 (Cd0.0), r / 3 = 0.1 (C0.3, Coupled-DR), 2 r = 0.6 (Cd0.6, Product-DR), r = 0.3.
#   Also: reproduction check of C0.3, D0.3, B0.3 at rho 0.75 against the manuscript (tab:nig-world, main2), decision agreement, and prediction Z3.
import csv, collections, numpy as np, sys
B = "C:/Users/user/robust_bilevel_network_games/true_dro/factor_5/logs/zsi/%s/" % (sys.argv[1] if len(sys.argv) > 1 else "delta")   # config delta (entry 4) or main3 (entry 5)
NETS = ("abilene", "polska", "nobel_us", "grid5x5", "sioux_falls"); SEEDS = (42, 1, 2, 3, 4, 5, 6, 7, 8, 9)
COLS = ["JK", "JD", "JU1.0", "JU0.75", "JU0.0"]
WHO = ["N", "D0.3", "B0.3", "Cd0.0", "C0.3", "Cd0.6"]
DEL = [("Cd0.0", "delta = 0"), ("C0.3", "delta = r/3 (Coupled-DR)"), ("Cd0.6", "delta = 2r (Product-DR)")]
RHO = [("rho 0", "JU0.0"), ("rho 0.75", "JU0.75"), ("rho 1", "JU1.0")]
PAPER = {"C0.3": (2.94, -2.16), "D0.3": (1.67, -1.49), "B0.3": (0.69, 0.29)}       # tab:nig-world, rho 0.75, r 0.3 (q95, mean)
def se(v, g):
    v = np.asarray(v, float); g = np.asarray(g); m = v.mean(); G = np.unique(g)
    e = np.array([(v[g == k] - m).sum() for k in G]); return m, np.sqrt((e ** 2).sum() * len(G) / (len(G) - 1)) / len(v)
ST = collections.defaultdict(list); G = []; DEC = collections.defaultdict(list); miss = []
for net in NETS:
    for s in SEEDS:
        try:
            sel = {r["model"]: r for r in csv.DictReader(open(B + "sel_%s_s%d.csv" % (net, s), encoding="utf-8"))}
            dec = {r["who"]: r["x"] for r in csv.DictReader(open(B + "dec_%s_s%d.csv" % (net, s), encoding="utf-8"))}
            rd = csv.reader(open(B + "eval_%s_s%d.csv" % (net, s), encoding="utf-8")); hd = next(rd)
        except FileNotFoundError:
            miss.append("%s s%d" % (net, s)); continue
        ci = [hd.index(c) for c in COLS]                         # columns by name (main3 has rho 0.5 too)
        J = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rd: J[(float(r[1]), float(r[2]))][r[4]].append([float(r[i]) for i in ci])
        cells = sorted(J)
        if len(cells) != 30 or any(len(J[c][dec[w]]) != 100 for c in cells for w in WHO):
            miss.append("%s s%d (incomplete)" % (net, s)); continue
        G.append(net); A = {}
        for w in WHO:
            assert sel[w]["x"] == dec[w], (net, s, w); DEC[w].append(dec[w])
            A[w] = np.array([J[c][dec[w]] for c in cells])
        for w in WHO: ST[w].append(np.stack([A[w].mean(1), np.quantile(A[w], .95, axis=1), A["N"].mean(1), np.quantile(A["N"], .95, axis=1)]))
G = np.array(G); ST = {w: np.array(v) for w, v in ST.items()}
def imp(w, j, col): m, mN = ST[w][:, j, :, COLS.index(col)], ST[w][:, 2 + j, :, COLS.index(col)]; return 100 * (mN - m) / np.abs(mN)
print("instances %d (missing: %s)" % (len(G), ", ".join(miss) if miss else "none"))
print("\n== delta x rho, r = 0.3: improvement over Nominal (%), all 30 cells, 95% quantile | mean (SE)")
print("   %-9s" % "world" + "".join(" | %-36s" % lab for _, lab in DEL))
R = {}
for wn, col in RHO:
    row = []
    for w, _ in DEL:
        q, eq = se(imp(w, 1, col).mean(1), G); m, em = se(imp(w, 0, col).mean(1), G); R[(wn, w)] = (q, m); row.append("%6.2f (%.2f) | %6.2f (%.2f)" % (q, eq, m, em))
    print("   %-9s" % wn + "".join(" | %-36s" % r for r in row))
print("\n== world belief only (true q̂) and data only (belief q̂), same layout")
for wn, col in (("belief only", "JK"), ("data only", "JD")):
    print("   %-11s" % wn + "".join(" | %6.2f | %6.2f" % (se(imp(w, 1, col).mean(1), G)[0], se(imp(w, 0, col).mean(1), G)[0]) for w, _ in DEL))
print("\n== reproduction check, rho 0.75 (this run vs manuscript tab:nig-world)")
for w, (pq, pm) in PAPER.items():
    q = se(imp(w, 1, "JU0.75").mean(1), G)[0]; m = se(imp(w, 0, "JU0.75").mean(1), G)[0]
    print("   %-6s q95 %6.2f (paper %5.2f, diff %+.2f) | mean %6.2f (paper %5.2f, diff %+.2f)" % (w, q, pq, q - pq, m, pm, m - pm))
print("\n== decisions (of %d)" % len(G))
same = lambda a, b: sum(x == y for x, y in zip(DEC[a], DEC[b]))
for a, b in (("Cd0.0", "C0.3"), ("Cd0.6", "C0.3"), ("Cd0.0", "Cd0.6"), ("Cd0.0", "D0.3"), ("C0.3", "D0.3"), ("Cd0.6", "D0.3"), ("Cd0.0", "N"), ("C0.3", "N"), ("Cd0.6", "N")):
    print("   %-6s = %-6s %2d" % (a, b, same(a, b)))
print("\n== prediction Z3")
print("   a) Product = C0.3: %d / %d (>= 40 holds, < 35 rejects)" % (same("Cd0.6", "C0.3"), len(G)))
print("   b) delta 0 = C0.3: %d / %d (>= 35 holds, < 30 rejects)" % (same("Cd0.0", "C0.3"), len(G)))
for wn in ("rho 0.75", "rho 1"):
    v = [R[(wn, w)][0] for w, _ in DEL]; print("   c) %s q95 spread over delta %.2f (<= 0.5 holds, > 1.0 rejects)" % (wn, max(v) - min(v)))
v = [R[("rho 0", w)][0] for w, _ in DEL]; print("   d) rho 0 q95 by delta %s: delta 0 smallest %s, largest %s" % (" ".join("%.2f" % x for x in v), v[0] == min(v), v[0] == max(v)))
for wn, _ in RHO:
    v = [R[(wn, w)][1] for w, _ in DEL]; print("   e) %s mean by delta %s: nonincreasing %s, delta 0.6 - delta 0 = %+.2f (> +0.3 rejects)" % (wn, " ".join("%.2f" % x for x in v), v[0] >= v[1] >= v[2], v[2] - v[0]))
