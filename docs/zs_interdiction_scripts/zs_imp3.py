# -*- coding: utf-8 -*-
# Zero-sum interdiction value on the manuscript scale of Section 6.1 (location, agg_imp.py): improvement over Nominal's own out-of-sample metric,
#   I = 100 (m_N - m) / |m_N|, m = mean or 95% quantile of the leader's out-of-sample cost (CVaR_0.4 of the flow under the true distribution),
#   per instance and cell (gamma, zeta), > 0 = better than Nominal; averaged over cells and the 50 instances of config main2 (seeds 42, 1..9).
#   (A) world rho = 0.75 by gamma (zeta = 0) and by zeta (gamma = 10), all 30 cells, ratio of sums, mean TV(pi, q̂) per column, win/tie/lose of the q95 per cell.
#   (B) all worlds: belief only wrong (true q̂, belief pi), rho = 1, 0.75, 0.5, 0.25, 0, belief = q̂ (true pi).
#   (C) out-of-sample disappointment at rho = 0.75: P(cost > own in-sample value, sel 'value'); B and C values are lower bounds (point search).
#   (D) Nominal's damage: q95 / mean of its cost in each world minus its in-sample value V0, % of V0.
import csv, collections, numpy as np, sys
B = "C:/Users/user/robust_bilevel_network_games/true_dro/factor_5/logs/zsi/main3/"     # zs_imp3.py: config main3 (ledger entry 5, tie rule); zs_imp.py read main2
NETS = ("abilene", "polska", "nobel_us", "grid5x5", "sioux_falls"); SEEDS = (42, 1, 2, 3, 4, 5, 6, 7, 8, 9); RAD = ("0.1", "0.2", "0.3")
COLS = ["JK", "JD", "JU1.0", "JU0.75", "JU0.5", "JU0.0"]     # zs_imp3.py: rho 0.25 dropped (not in the manuscript), columns read by name
WORLDS = [("belief wrong, true = q̂", "JK"), ("rho 1", "JU1.0"), ("rho 0.75", "JU0.75"), ("rho 0.5", "JU0.5"), ("rho 0", "JU0.0"), ("belief = q̂", "JD")]
GAM = (10.0, 3.0, 1.0, 0.5, 0.3, 0.1); ZET = (0.0, 0.5, 1.0, 2.0, 5.0)
WHO = ["N"] + [p + r for r in RAD for p in "BDC"]; NM = {"B": "Belief-DR", "D": "Data-DR", "C": "Coupled-DR"}
def se(v, g):
    v = np.asarray(v, float); g = np.asarray(g); m = v.mean(); G = np.unique(g)
    e = np.array([(v[g == k] - m).sum() for k in G]); return m, np.sqrt((e ** 2).sum() * len(G) / (len(G) - 1)) / len(v)
ST = collections.defaultdict(list); G = []; TV = collections.defaultdict(list); DIS = collections.defaultdict(list); DMG = []
for net in NETS:
    for s in SEEDS:
        sel = {r["model"]: r for r in csv.DictReader(open(B + "sel_%s_s%d.csv" % (net, s), encoding="utf-8"))}
        dec = {r["who"]: r["x"] for r in csv.DictReader(open(B + "dec_%s_s%d.csv" % (net, s), encoding="utf-8"))}
        rd = csv.reader(open(B + "eval_%s_s%d.csv" % (net, s), encoding="utf-8")); hd = next(rd); ci = [hd.index(c) for c in COLS]
        J = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rd: J[(float(r[1]), float(r[2]))][r[4]].append([float(r[i]) for i in ci])
        cells = sorted(J); assert len(cells) == 30
        for r in csv.DictReader(open(B + "draw_%s_s%d.csv" % (net, s), encoding="utf-8")): TV[(float(r["gamma"]), float(r["zeta"]))].append(float(r["tv_p_q"]))
        G.append(net); A = {}
        for w in WHO:
            assert sel[w]["x"] == dec[w], (net, s, w)
            A[w] = np.array([J[c][dec[w]] for c in cells]); assert A[w].shape == (30, 100, len(COLS))
            DIS[w].append((A[w][:, :, COLS.index("JU0.75")] > float(sel[w]["value"]) + 1e-6).mean(1))
        for w in WHO: ST[w].append(np.stack([A[w].mean(1), np.quantile(A[w], .95, axis=1), A["N"].mean(1), np.quantile(A["N"], .95, axis=1)]))   # 4 x cells x cols
        V0 = float(sel["N"]["value"]); DMG.append(np.r_[100 * (np.quantile(A["N"], .95, axis=1).mean(0) - V0) / V0, 100 * (A["N"].mean(1).mean(0) - V0) / V0])
G = np.array(G); ST = {w: np.array(v) for w, v in ST.items()}; DIS = {w: 100 * np.array(v) for w, v in DIS.items()}; DMG = np.array(DMG)
ig = {g: cells.index((g, 0.0)) for g in GAM}; iz = {z: cells.index((10.0, z)) for z in ZET}
def imp(w, j, col): m, mN = ST[w][:, j, :, col], ST[w][:, 2 + j, :, col]; return 100 * (mN - m) / np.abs(mN)     # instances x cells
c75 = COLS.index("JU0.75")
print("instances %d; mean TV(pi, q̂) by gamma (zeta 0): %s; by zeta (gamma 10): %s" % (len(G), " ".join("%.2f" % np.mean(TV[(g, 0.0)]) for g in GAM), " ".join("%.2f" % np.mean(TV[(10.0, z)]) for z in ZET)))
for j, nm in ((1, "q95"), (0, "mean")):
    print("\n(A) improvement of the %s (%%), rho 0.75.  gamma %s (zeta 0) || zeta %s (gamma 10) || all 30 (SE) | ratio of sums | q95 better/tie/worse than Nominal, than Data-DR (%% of instance-cells)" % (nm, GAM, ZET))
    for w in WHO[1:]:
        I = imp(w, j, c75); a, e = se(I.mean(1), G); m, mN = ST[w][:, j, :, c75], ST[w][:, 2 + j, :, c75]; rs = 100 * (mN - m).sum() / np.abs(mN).sum()
        d = m - mN; dD = m - ST["D" + w[1:]][:, j, :, c75]
        print("   %-14s" % (NM[w[0]] + " " + w[1:]) + " ".join("%6.2f" % I[:, ig[g]].mean() for g in GAM) + " || " + " ".join("%6.2f" % I[:, iz[z]].mean() for z in ZET)
              + " || %6.2f (%.2f) | %6.2f | %2.0f/%2.0f/%2.0f, %2.0f/%2.0f/%2.0f" % (a, e, rs, 100 * (d < -1e-6).mean(), 100 * (abs(d) <= 1e-6).mean(), 100 * (d > 1e-6).mean(), 100 * (dD < -1e-6).mean(), 100 * (abs(dD) <= 1e-6).mean(), 100 * (dD > 1e-6).mean()))
for j, nm in ((1, "q95"), (0, "mean")):
    print("\n(B) improvement of the %s (%%) by world, all 30 cells (SE): " % nm + " | ".join(n for n, _ in WORLDS))
    for w in WHO[1:]:
        print("   %-14s" % (NM[w[0]] + " " + w[1:]) + " | ".join("%6.2f (%.2f)" % se(imp(w, j, COLS.index(c)).mean(1), G) for _, c in WORLDS))
print("\n(C) disappointment at rho 0.75 (%%): all 30 cells (SE) | by zeta at gamma 10 %s" % (ZET,))
for w in WHO: print("   %-14s %5.1f (%.1f) | " % ("Nominal" if w == "N" else NM[w[0]] + " " + w[1:], *se(DIS[w].mean(1), G)) + " ".join("%5.1f" % DIS[w][:, iz[z]].mean() for z in ZET))
print("\n(D) Nominal: (q95 | mean of its cost) minus its in-sample value, %% of that value, by world " + " | ".join(n for n, _ in WORLDS))
for j, nm in ((0, "q95"), (1, "mean")):
    print("   %-5s " % nm + " | ".join("%6.2f (%.2f)" % se(DMG[:, len(COLS) * j + COLS.index(c)], G) for _, c in WORLDS))
k = lambda c: COLS.index(c); X = DMG[:, k("JU1.0")] - DMG[:, k("JK")] - DMG[:, k("JD")]
print("   q95 interaction rho 1 - belief wrong - belief = q̂: %.2f (%.2f)" % se(X, G))
