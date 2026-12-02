# -*- coding: utf-8 -*-
# loc_fig_profile_cell.py (2026-12-03, ledger 4.40): performance profile (Dolan and More 2002) of the out-of-sample 95% quantile, location game,
#   server rerun (Julia 1.13 instances, true_dro/factor_5/logs/locval/geo), same definition as the zero-sum profile (zs_fig_profile_cell.py).
#   Problem = (instance, cell (gamma, zeta)), 100 draws per cell, world rho = 0.75 (col JU0.75), configuration scen 2 (q0 150, c 2.0) as in agg_imp3.py.
#   Cost of a draw = J (CVaR of B's loss under the true distribution) + store cost q0 |stores| + c sum(capacity) (as agg_imp3.py), negative = profit.
#   q95 = 95% quantile of the cost (the bad tail).  Costs are negative, so the ratio is taken on profit: ratio_m = (best profit tail) / (profit tail of m)
#     = min_m' q95_m' / q95_m >= 1 (needs q95 < 0, counted).  Models: N, B r e, D r, C r e (final decisions after the candidate restriction is removed).
#   Only instances whose zsfin log has ZS_DONE.  LP_R = radius (default 0.2), LP_TAU = right end of the tau axis.  Draft output in docs/figs/nz_location_takeorpay/.
import csv, collections, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
GEO = "C:/Users/user/robust_bilevel_network_games/true_dro/factor_5/logs/locval/geo/"; OUT = "C:/Users/user/robust_bilevel_network_games/docs/figs/nz_location_takeorpay/"
COL = "JU0.75"; LB = {"N": "Nominal", "B": "Belief-DR", "D": "Data-DR", "C": "Coupled-DR"}
RADS = ("0.1", "0.2", "0.3"); RFIG = os.environ.get("LP_R", "0.2"); TMAX = float(os.environ.get("LP_TAU", "1.10"))
def par(x): pr = [p.split(":") for p in x.strip("{}").split(";") if p]; return [int(a) for a, _ in pr], [float(b) for _, b in pr]
R = {r: collections.defaultdict(list) for r in RADS}; RG = collections.defaultdict(list); RZ = collections.defaultdict(list); NEG = collections.Counter(); INST = []
for g in range(1, 16):
    for s in range(1, 11):
        lg = GEO + "zsfin/zs_g%d_s%d.log" % (g, s)
        if not os.path.exists(lg) or "ZS_DONE" not in open(lg, encoding="utf-8", errors="replace").read(): continue
        dec = {r["who"]: r for r in csv.DictReader(open(GEO + "zsfin/dec_g%d_s%d.csv" % (g, s), encoding="utf-8")) if r["scen"] == "2"}
        q0, c = float(dec["N"]["q0"]), float(dec["N"]["c"]); cost = lambda x: q0 * len(par(x)[0]) + c * sum(par(x)[1])
        rd = csv.reader(open(GEO + "zsfin/eval_g%d_s%d.csv" % (g, s), encoding="utf-8")); hd = next(rd); k = hd.index(COL)
        J = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rd: J[(float(r[1]), float(r[2]))][r[4]].append(float(r[k]))
        assert len(J) == 30, (g, s); INST.append((g, s))
        for r in RADS:
            WHO = {"N": "N", "B": "B%se" % r, "D": "D%s" % r, "C": "C%se" % r}
            for cl in sorted(J):
                q = {}
                for p, w in WHO.items():
                    x = dec[w]["x"]; a = np.array(J[cl][x]) + cost(x); assert len(a) == 100, (g, s, w, cl); q[p] = np.quantile(a, .95)
                if max(q.values()) >= 0: NEG[r] += 1; continue
                m = min(q.values())
                for p in q:
                    R[r][p].append(m / q[p])
                    if r == RFIG: RG[(p, cl[0])].append(m / q[p]); RZ[(p, cl[1])].append(m / q[p])
print("instances with ZS_DONE: %d (geo %s)" % (len(INST), " ".join(str(g) for g in sorted({g for g, _ in INST}))))
for r in RADS:
    n = len(R[r]["N"]); print("\nr = %s: problems (instance x cell) %d, dropped (a q95 >= 0, no profit) %d" % (r, n, NEG[r]))
    for p in "NBDC":
        a = np.array(R[r][p]); print("   %-11s best (ratio 1) %5.1f%%, <= 1.01 %5.1f%%, <= 1.02 %5.1f%%, <= 1.05 %5.1f%%, <= 1.10 %5.1f%%, mean %.4f, max %.3f" % (LB[p], 100 * (a <= 1 + 1e-9).mean(), 100 * (a <= 1.01).mean(), 100 * (a <= 1.02).mean(), 100 * (a <= 1.05).mean(), 100 * (a <= 1.10).mean(), a.mean(), a.max()))
GAM = sorted({k for _, k in RG}); ZET = sorted({k for _, k in RZ})
print("\nr = %s, excess over the best (%%), mean by gamma %s:" % (RFIG, GAM))
for p in "NBDC": print("   %-11s " % LB[p] + " ".join("%5.2f" % (100 * (np.mean(RG[(p, g)]) - 1)) for g in GAM))
print("r = %s, excess over the best (%%), mean by zeta %s:" % (RFIG, ZET))
for p in "NBDC": print("   %-11s " % LB[p] + " ".join("%5.2f" % (100 * (np.mean(RZ[(p, z)]) - 1)) for z in ZET))
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": 0.6, "axes.unicode_minus": False, "xtick.direction": "in", "ytick.direction": "in"})
ST = {"N": dict(ls=":", lw=1.2), "B": dict(ls="-.", lw=1.0), "D": dict(ls="--", lw=1.0), "C": dict(ls="-", lw=1.4)}
fig, ax = plt.subplots(1, 1, figsize=(4.6, 2.8)); fig.subplots_adjust(left=0.13, right=0.97, top=0.96, bottom=0.16)
tau = np.linspace(1.0, TMAX, 801); lo = 1.0
for p in "NBDC":
    a = np.array(R[RFIG][p]); y = [(a <= t + 1e-12).mean() for t in tau]; lo = min(lo, y[0]); ax.plot(tau, y, color="k", label=LB[p], **ST[p])
ax.set_xlim(1.0, TMAX); ax.set_ylim(max(0.0, np.floor(lo * 10) / 10 - 0.05), 1.01); ax.set_xlabel(r"Performance ratio $\tau$"); ax.set_ylabel("Fraction of problems")
ax.legend(loc="lower right", frameon=True, edgecolor="k", fancybox=False, fontsize=8).get_frame().set_linewidth(0.5)
nm = "loc_profile_q95_r%s_draft" % RFIG.replace(".", ""); fig.savefig(OUT + nm + ".pdf"); fig.savefig(OUT + nm + ".png", dpi=200); plt.close(fig); print("written", OUT + nm)
