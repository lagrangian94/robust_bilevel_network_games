# -*- coding: utf-8 -*-
# Draft (paired version, zs_fig_sadana2.py): y = 100 (q95_N - q95_m) / q95_N on the same 500 test pairs (> 0 = model better than Nominal), Nominal = 0 line.
# Draft: zero-sum out-of-sample tail figure in the style of Sadana and Delage (IJOC 2023) Figure 3, config main3 (ledger entry 5).
#   One point per instance: for model m and Dirichlet concentration gamma, the 95th percentile of the leader's out-of-sample cost over the
#   500 test pairs of that gamma (5 shift levels x 100 draws, world rho = 0.75), divided by Nominal's in-sample optimal value V0 of the instance
#   (a constant shared by all models, so each model keeps its own level).  Boxes over instances, models side by side, gamma on the x-axis
#   (Sadana's kappa).  Instances: those where Coupled-DR (r = 0.2) differs from Nominal (Sadana: VRS >= 1%); also an all-instance version.
#   Whiskers 5-95%, box quartiles, line median, diamond mean.  Output docs/figs/zs_interdiction/zs_sadana_q95_{sub,all}_draft.png.
import csv, collections, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
B = "C:/Users/user/robust_bilevel_network_games/true_dro/factor_5/logs/zsi/main3/"; OUT = "C:/Users/user/robust_bilevel_network_games/docs/figs/zs_interdiction/"
NETS = ("abilene", "polska", "nobel_us", "grid5x5", "sioux_falls"); SEEDS = (42, 1, 2, 3, 4, 5, 6, 7, 8, 9); GAM = (0.1, 0.3, 0.5, 1.0, 3.0, 10.0)
WHO = {"N": "N", "B": "B0.2", "D": "D0.2", "C": "C0.2"}; COL = "JU0.75"
P = collections.defaultdict(dict); DIFF = {}
for net in NETS:
    for s in SEEDS:
        sel = {r["model"]: r for r in csv.DictReader(open(B + "sel_%s_s%d.csv" % (net, s), encoding="utf-8"))}
        rd = csv.reader(open(B + "eval_%s_s%d.csv" % (net, s), encoding="utf-8")); hd = next(rd); c = hd.index(COL)
        J = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rd: J[float(r[1])][r[4]].append(float(r[c]))
        V0 = float(sel["N"]["value"]); key = (net, s); DIFF[key] = sel["C0.2"]["x"] != sel["N"]["x"]
        for g in GAM:
            for p, w in WHO.items():
                a = np.array(J[g][sel[w]["x"]]); assert len(a) == 500, (key, g, w, len(a)); P[key][(p, g)] = np.quantile(a, .95)
for key in P:
    for g in GAM:
        qN = P[key][("N", g)]
        for p in "BDC": P[key][(p, g)] = 100 * (qN - P[key][(p, g)]) / qN
sub = [k for k in P if DIFF[k]]; print("instances %d, Coupled-DR (r 0.2) differs from Nominal in %d" % (len(P), len(sub)))
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": 0.6, "axes.unicode_minus": False, "xtick.direction": "in", "ytick.direction": "in"})
BX = {"N": dict(fc="w", hatch=""), "B": dict(fc="w", hatch="////"), "D": dict(fc="w", hatch="...."), "C": dict(fc="0.75", hatch="")}; LB = {"N": "Nominal", "B": "Belief-DR", "D": "Data-DR", "C": "Coupled-DR"}
h = [plt.Rectangle((0, 0), 1, 1, facecolor=BX[p]["fc"], hatch=BX[p]["hatch"], edgecolor="k", lw=0.6) for p in "BDC"]
for keys, tag in ((sub, "sub"), (list(P), "all")):
    print("\n%s (%d instances): improvement of the 95th percentile over Nominal on the same test pairs (%%): median (mean) [better/equal/worse instances] by gamma" % (tag, len(keys)))
    for p in "BDC": print("   %-11s" % LB[p] + " ".join("%5.1f (%5.1f) [%d/%d/%d]" % (np.median([P[k][(p, g)] for k in keys]), np.mean([P[k][(p, g)] for k in keys]), sum(P[k][(p, g)] > 1e-9 for k in keys), sum(abs(P[k][(p, g)]) <= 1e-9 for k in keys), sum(P[k][(p, g)] < -1e-9 for k in keys)) for g in GAM))
    fig, ax = plt.subplots(1, 1, figsize=(6.5, 2.7)); fig.subplots_adjust(left=0.085, right=0.84, top=0.97, bottom=0.16)
    for k, g in enumerate(GAM):
        for jj, p in enumerate("BDC"):
            a = np.array([P[kk][(p, g)] for kk in keys]); x0 = k * 1.6 + (jj - 1.0) * 0.4; wd = 0.27; q = np.quantile(a, [.05, .25, .5, .75, .95])
            ax.plot([x0, x0], [q[0], q[1]], color="k", lw=0.6); ax.plot([x0, x0], [q[3], q[4]], color="k", lw=0.6)
            for y in (q[0], q[4]): ax.plot([x0 - wd * 0.3, x0 + wd * 0.3], [y, y], color="k", lw=0.6)
            ax.add_patch(plt.Rectangle((x0 - wd / 2, q[1]), wd, q[3] - q[1], facecolor=BX[p]["fc"], hatch=BX[p]["hatch"], edgecolor="k", lw=0.6))
            ax.plot([x0 - wd / 2, x0 + wd / 2], [q[2], q[2]], color="k", lw=1.2); ax.plot([x0], [a.mean()], marker="D", ms=3.0, mfc="k", mec="k", ls="none", zorder=5)
    ax.axhline(0, color="0.3", lw=0.7, ls="--")
    ax.set_xticks([k * 1.6 for k in range(len(GAM))]); ax.set_xticklabels([r"$\gamma = %g$" % g for g in GAM]); ax.set_xlim(-0.8, (len(GAM) - 1) * 1.6 + 0.8)
    ax.set_ylabel("Improvement of the 95% quantile (%)")
    fig.legend(h, [LB[p] for p in "BDC"], loc="center right", bbox_to_anchor=(0.995, 0.55), frameon=True, edgecolor="k", fancybox=False, fontsize=8).get_frame().set_linewidth(0.5)
    fig.savefig(OUT + "zs_sadana_paired_%s_draft.png" % tag, dpi=200); plt.close(fig)
