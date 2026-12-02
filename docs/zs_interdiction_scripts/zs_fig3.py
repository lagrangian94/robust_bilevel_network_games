# -*- coding: utf-8 -*-
# Zero-sum interdiction box plots in the format of the location figures (agg_imp3.py: fig:loc-zeta, fig:loc-disappoint), config main3 (ledger entry 5).
#   Value: draw-level improvement 100 (mean_N - c) / |mean_N| (c = leader's out-of-sample cost of the draw, CVaR_0.4 of the max flow under the true distribution;
#     mean_N = Nominal's out-of-sample mean cost in the same instance and cell), r = 0.2, delta = r/3, rho = 0.75, pooled over gamma and the 50 instances, by zeta.
#   Disappointment: 100 (c - V) / |V|, V = the model's own in-sample optimal value (sel 'value'; lower bound for Belief-DR and Coupled-DR), > 0 = disappointed.
#   Whiskers 5-95%, box quartiles, line median, diamond mean.  Output paper/figs/nig_value_zeta.pdf, nig_disappoint_zeta.pdf (+ check png in docs/figs/zs_interdiction/).
import csv, collections, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
B = "C:/Users/user/robust_bilevel_network_games/true_dro/factor_5/logs/zsi/main3/"
OUT = "C:/Users/user/robust_bilevel_network_games/paper/figs/"; CHK = "C:/Users/user/robust_bilevel_network_games/docs/figs/zs_interdiction/"
NETS = ("abilene", "polska", "nobel_us", "grid5x5", "sioux_falls"); SEEDS = (42, 1, 2, 3, 4, 5, 6, 7, 8, 9); ZET = (0.0, 0.5, 1.0, 2.0, 5.0)
WHO = {"N": "N", "B": "B0.2", "D": "D0.2", "C": "C0.2"}; COL = "JU0.75"
BOX = collections.defaultdict(list); EXC = collections.defaultdict(list); n = 0
for net in NETS:
    for s in SEEDS:
        sel = {r["model"]: r for r in csv.DictReader(open(B + "sel_%s_s%d.csv" % (net, s), encoding="utf-8"))}
        dec = {r["who"]: r["x"] for r in csv.DictReader(open(B + "dec_%s_s%d.csv" % (net, s), encoding="utf-8"))}
        rd = csv.reader(open(B + "eval_%s_s%d.csv" % (net, s), encoding="utf-8")); hd = next(rd); c = hd.index(COL)
        J = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rd: J[(float(r[1]), float(r[2]))][r[4]].append(float(r[c]))
        cells = sorted(J); assert len(cells) == 30; n += 1
        for cl in cells:
            mN = np.mean(J[cl][dec["N"]]); assert len(J[cl][dec["N"]]) == 100
            for p, w in WHO.items():
                assert sel[w]["x"] == dec[w]; a = np.array(J[cl][dec[w]]); V = float(sel[w]["value"])
                BOX[(p, cl[1])].extend(100 * (mN - a) / abs(mN)); EXC[(p, cl[1])].extend(100 * (a - V) / abs(V))
print("instances", n)
for nm, D in (("improvement over Nominal's mean", BOX), ("excess over own in-sample value", EXC)):
    print("\n%s (%%), r = 0.2, rho 0.75: mean / q05 / q25 / median / q75 / q95 (share > 0) by zeta" % nm)
    for p in "NBDC":
        print("   %s " % p + " | ".join("%5.2f %6.2f %5.2f %5.2f %5.2f %5.2f (%4.1f%%)" % (np.mean(D[(p, z)]), *np.quantile(D[(p, z)], [.05, .25, .5, .75, .95]), 100 * (np.array(D[(p, z)]) > 1e-9).mean()) for z in ZET))
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": 0.6, "axes.unicode_minus": False, "xtick.direction": "in", "ytick.direction": "in"})
BX = {"N": dict(fc="w", hatch=""), "B": dict(fc="w", hatch="////"), "D": dict(fc="w", hatch="...."), "C": dict(fc="0.75", hatch="")}; LB = {"N": "Nominal", "B": "Belief-DR", "D": "Data-DR", "C": "Coupled-DR"}
h = [plt.Rectangle((0, 0), 1, 1, facecolor=BX[p]["fc"], hatch=BX[p]["hatch"], edgecolor="k", lw=0.6) for p in "NBDC"]
for D, yl, name in ((BOX, "Improvement over Nominal (%)", "nig_value_zeta"), (EXC, "Out-of-sample disappointment (%)", "nig_disappoint_zeta")):
    fig, ax = plt.subplots(1, 1, figsize=(6.5, 2.7)); fig.subplots_adjust(left=0.085, right=0.84, top=0.97, bottom=0.16)
    for k, z in enumerate(ZET):
        for jj, p in enumerate("NBDC"):
            a = np.array(D[(p, z)]); x0 = k * 1.6 + (jj - 1.5) * 0.34; wd = 0.27; q = np.quantile(a, [.05, .25, .5, .75, .95])
            ax.plot([x0, x0], [q[0], q[1]], color="k", lw=0.6); ax.plot([x0, x0], [q[3], q[4]], color="k", lw=0.6)
            for y in (q[0], q[4]): ax.plot([x0 - wd * 0.3, x0 + wd * 0.3], [y, y], color="k", lw=0.6)
            ax.add_patch(plt.Rectangle((x0 - wd / 2, q[1]), wd, q[3] - q[1], facecolor=BX[p]["fc"], hatch=BX[p]["hatch"], edgecolor="k", lw=0.6))
            ax.plot([x0 - wd / 2, x0 + wd / 2], [q[2], q[2]], color="k", lw=1.2); ax.plot([x0], [a.mean()], marker="D", ms=3.0, mfc="k", mec="k", ls="none", zorder=5)
    ax.axhline(0, color="0.5", lw=0.5, ls=":")
    ax.set_xticks([k * 1.6 for k in range(5)]); ax.set_xticklabels([r"$\zeta = %g$" % z for z in ZET]); ax.set_xlim(-0.8, 7.2); ax.set_ylabel(yl)
    fig.legend(h, [LB[p] for p in "NBDC"], loc="center right", bbox_to_anchor=(0.995, 0.55), frameon=True, edgecolor="k", fancybox=False, fontsize=8).get_frame().set_linewidth(0.5)
    fig.savefig(OUT + name + ".pdf"); fig.savefig(CHK + name + "_check.png", dpi=200); plt.close(fig); print("written", name)
