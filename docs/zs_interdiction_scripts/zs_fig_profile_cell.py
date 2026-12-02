# -*- coding: utf-8 -*-
# zs_fig_profile_cell.py (manuscript version): problem = (instance, cell (gamma, zeta)), as in the tables (100 draws per cell), 1,500 problems; output paper/figs/nig_profile_q95.pdf.
# Draft: performance profile (Dolan and More 2002) of the out-of-sample 95% quantile, zero-sum interdiction, config main3, r = 0.2, rho = 0.75.
#   Problem = (instance, gamma): the 95% quantile of the leader's out-of-sample cost over the 500 test pairs of that gamma (5 shift levels x 100 draws).
#   Ratio of model m = q95_m / min over the four models; the profile of m is the share of problems with ratio <= tau.  No model is the reference,
#   and networks of different scale mix.  Also a box plot of the ratio by gamma.  Output docs/figs/zs_interdiction/zs_profile_q95_draft.png, zs_ratio_box_draft.png.
import csv, collections, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
B = "C:/Users/user/robust_bilevel_network_games/true_dro/factor_5/logs/zsi/main3/"; OUT = "C:/Users/user/robust_bilevel_network_games/docs/figs/zs_interdiction/"
NETS = ("abilene", "polska", "nobel_us", "grid5x5", "sioux_falls"); SEEDS = (42, 1, 2, 3, 4, 5, 6, 7, 8, 9); GAM = (0.1, 0.3, 0.5, 1.0, 3.0, 10.0)
WHO = {"N": "N", "B": "B0.2", "D": "D0.2", "C": "C0.2"}; COL = "JU0.75"; LB = {"N": "Nominal", "B": "Belief-DR", "D": "Data-DR", "C": "Coupled-DR"}
R = collections.defaultdict(list); RG = collections.defaultdict(list)
for net in NETS:
    for s in SEEDS:
        sel = {r["model"]: r for r in csv.DictReader(open(B + "sel_%s_s%d.csv" % (net, s), encoding="utf-8"))}
        rd = csv.reader(open(B + "eval_%s_s%d.csv" % (net, s), encoding="utf-8")); hd = next(rd); c = hd.index(COL)
        J = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rd: J[(float(r[1]), float(r[2]))][r[4]].append(float(r[c]))
        assert len(J) == 30
        for cl in sorted(J):
            q = {p: np.quantile(J[cl][sel[w]["x"]], .95) for p, w in WHO.items()}; m = min(q.values()); assert all(len(J[cl][sel[w]["x"]]) == 100 for w in WHO.values())
            for p in q: R[p].append(q[p] / m); RG[(p, cl[0])].append(q[p] / m)
n = len(R["N"]); print("problems (instance x cell):", n)
for p in "NBDC":
    a = np.array(R[p]); print("   %-11s best (ratio 1) %4.1f%%, ratio <= 1.02 %4.1f%%, <= 1.05 %4.1f%%, <= 1.10 %4.1f%%, mean ratio %.4f, max %.3f" % (LB[p], 100 * (a <= 1 + 1e-9).mean(), 100 * (a <= 1.02).mean(), 100 * (a <= 1.05).mean(), 100 * (a <= 1.10).mean(), a.mean(), a.max()))
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": 0.6, "axes.unicode_minus": False, "xtick.direction": "in", "ytick.direction": "in"})
ST = {"N": dict(ls=":", lw=1.2), "B": dict(ls="-.", lw=1.0), "D": dict(ls="--", lw=1.0), "C": dict(ls="-", lw=1.4)}
fig, ax = plt.subplots(1, 1, figsize=(4.6, 2.8)); fig.subplots_adjust(left=0.13, right=0.97, top=0.96, bottom=0.16)
tau = np.linspace(1.0, 1.30, 601)
for p in "NBDC":
    a = np.array(R[p]); ax.plot(tau, [(a <= t + 1e-12).mean() for t in tau], color="k", label=LB[p], **ST[p])
ax.set_xlim(1.0, 1.30); ax.set_ylim(0.4, 1.01); ax.set_xlabel(r"Performance ratio $\tau$"); ax.set_ylabel("Fraction of problems")
ax.legend(loc="lower right", frameon=True, edgecolor="k", fancybox=False, fontsize=8).get_frame().set_linewidth(0.5)
fig.savefig("C:/Users/user/robust_bilevel_network_games/paper/figs/nig_profile_q95.pdf"); fig.savefig(OUT + "nig_profile_q95_check.png", dpi=200); plt.close(fig)
BX = {"N": dict(fc="w", hatch=""), "B": dict(fc="w", hatch="////"), "D": dict(fc="w", hatch="...."), "C": dict(fc="0.75", hatch="")}
fig, ax = plt.subplots(1, 1, figsize=(6.5, 2.7)); fig.subplots_adjust(left=0.085, right=0.84, top=0.97, bottom=0.16)
for k, g in enumerate(GAM):
    for jj, p in enumerate("NBDC"):
        a = 100 * (np.array(RG[(p, g)]) - 1); x0 = k * 1.6 + (jj - 1.5) * 0.34; wd = 0.27; qq = np.quantile(a, [.05, .25, .5, .75, .95])
        ax.plot([x0, x0], [qq[0], qq[1]], color="k", lw=0.6); ax.plot([x0, x0], [qq[3], qq[4]], color="k", lw=0.6)
        for y in (qq[0], qq[4]): ax.plot([x0 - wd * 0.3, x0 + wd * 0.3], [y, y], color="k", lw=0.6)
        ax.add_patch(plt.Rectangle((x0 - wd / 2, qq[1]), wd, max(qq[3] - qq[1], 0.05), facecolor=BX[p]["fc"], hatch=BX[p]["hatch"], edgecolor="k", lw=0.6))
        ax.plot([x0 - wd / 2, x0 + wd / 2], [qq[2], qq[2]], color="k", lw=1.2); ax.plot([x0], [a.mean()], marker="D", ms=3.0, mfc="k", mec="k", ls="none", zorder=5)
ax.set_xticks([k * 1.6 for k in range(len(GAM))]); ax.set_xticklabels([r"$\gamma = %g$" % g for g in GAM]); ax.set_xlim(-0.8, (len(GAM) - 1) * 1.6 + 0.8)
ax.set_ylabel("Excess over the best model (%)")
h = [plt.Rectangle((0, 0), 1, 1, facecolor=BX[p]["fc"], hatch=BX[p]["hatch"], edgecolor="k", lw=0.6) for p in "NBDC"]
fig.legend(h, [LB[p] for p in "NBDC"], loc="center right", bbox_to_anchor=(0.995, 0.55), frameon=True, edgecolor="k", fancybox=False, fontsize=8).get_frame().set_linewidth(0.5)
fig.savefig(OUT + "zs_ratio_box_cell_draft.png", dpi=200); plt.close(fig)
for p in "NBDC": print("   %-11s excess over best (%%) mean by gamma: " % LB[p] + " ".join("%5.2f" % (100 * (np.mean(RG[(p, g)]) - 1)) for g in GAM))
