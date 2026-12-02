# -*- coding: utf-8 -*-
# fig_pairwise_box.py (2026-12-03, draft): PAIRWISE improvement over Nominal, location and zero-sum, r = 0.2, delta = r/3, rho = 0.75, by zeta.
#   draw level: for each test pair (instance, cell (gamma, zeta), draw m), I = 100 (c_N - c_model) / |c_N|, both costs on the SAME draw (same truth and belief),
#     instead of the manuscript's 100 (mean_N - c) / |mean_N| (Nominal's cell mean as the reference).
#   q95 level: one point per (instance, cell), I = 100 (q95_N - q95_model) / |q95_N| (the table metric).
#   Nominal is identically 0, so only B, D, C are drawn.  Pooled over instances and gamma.  Whiskers 5-95%, box quartiles, line median, diamond mean.
#   Location: true_dro/factor_5/logs/locval/geo/zsfin (server rerun, instances with ZS_DONE), scen 2, cost = J + store cost (agg_imp3.py).
#   Zero-sum: true_dro/factor_5/logs/zsi/main3 (cost = J, CVaR of the max flow).
#   Output docs/figs/{nz_location_takeorpay/loc,zs_interdiction/nig}_pairwise_{box,q95_box}_draft.{png,pdf}.
import csv, collections, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = "C:/Users/user/robust_bilevel_network_games/"
GEO = ROOT + "true_dro/factor_5/logs/locval/geo/zsfin/"; ZS = ROOT + "true_dro/factor_5/logs/zsi/main3/"
ZET = (0.0, 0.5, 1.0, 2.0, 5.0); COL = "JU0.75"; LB = {"B": "Belief-DR", "D": "Data-DR", "C": "Coupled-DR"}
def par(x): pr = [p.split(":") for p in x.strip("{}").split(";") if p]; return [int(a) for a, _ in pr], [float(b) for _, b in pr]
def read_eval(f):
    rd = csv.reader(open(f, encoding="utf-8")); hd = next(rd); k = hd.index(COL); J = collections.defaultdict(dict)
    for r in rd: J[(float(r[1]), float(r[2]))][(r[4], int(r[3]))] = float(r[k])
    assert len(J) == 30, f; return J
def pool(J, xs, cost, DR, QL):
    for cl, d in J.items():
        cN = np.array([d[(xs["N"], m)] for m in range(1, 101)]) + cost(xs["N"]); qN = np.quantile(cN, .95)
        for p in "BDC":
            c = np.array([d[(xs[p], m)] for m in range(1, 101)]) + cost(xs[p])
            DR[(p, cl[1])].extend(100 * (cN - c) / np.abs(cN)); QL[(p, cl[1])].append(100 * (qN - np.quantile(c, .95)) / abs(qN))
SETS = {}
DR, QL, n = collections.defaultdict(list), collections.defaultdict(list), 0
for g in range(1, 16):
    for s in range(1, 11):
        lg = GEO + "zs_g%d_s%d.log" % (g, s)
        if not os.path.exists(lg) or "ZS_DONE" not in open(lg, encoding="utf-8", errors="replace").read(): continue
        dec = {r["who"]: r for r in csv.DictReader(open(GEO + "dec_g%d_s%d.csv" % (g, s), encoding="utf-8")) if r["scen"] == "2"}
        q0, c = float(dec["N"]["q0"]), float(dec["N"]["c"])
        xs = {"N": dec["N"]["x"], "B": dec["B0.2e"]["x"], "D": dec["D0.2"]["x"], "C": dec["C0.2e"]["x"]}
        pool(read_eval(GEO + "eval_g%d_s%d.csv" % (g, s)), xs, lambda x: q0 * len(par(x)[0]) + c * sum(par(x)[1]), DR, QL); n += 1
SETS["location"] = (DR, QL, n, ROOT + "docs/figs/nz_location_takeorpay/loc")
DR, QL, n = collections.defaultdict(list), collections.defaultdict(list), 0
for net in ("abilene", "polska", "nobel_us", "grid5x5", "sioux_falls"):
    for s in (42, 1, 2, 3, 4, 5, 6, 7, 8, 9):
        sel = {r["model"]: r["x"] for r in csv.DictReader(open(ZS + "sel_%s_s%d.csv" % (net, s), encoding="utf-8"))}
        xs = {"N": sel["N"], "B": sel["B0.2"], "D": sel["D0.2"], "C": sel["C0.2"]}
        pool(read_eval(ZS + "eval_%s_s%d.csv" % (net, s)), xs, lambda x: 0.0, DR, QL); n += 1
SETS["zero-sum"] = (DR, QL, n, ROOT + "docs/figs/zs_interdiction/nig")
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": 0.6, "axes.unicode_minus": False, "xtick.direction": "in", "ytick.direction": "in"})
BX = {"B": dict(fc="w", hatch="////"), "D": dict(fc="w", hatch="...."), "C": dict(fc="0.75", hatch="")}
h = [plt.Rectangle((0, 0), 1, 1, facecolor=BX[p]["fc"], hatch=BX[p]["hatch"], edgecolor="k", lw=0.6) for p in "BDC"]
for game, (DR, QL, n, pre) in SETS.items():
    for lev, P, out, yl in (("same draw", DR, pre + "_pairwise_box_draft", "Improvement over Nominal (%)"),
                            ("cell q95, one point per instance x cell", QL, pre + "_pairwise_q95_box_draft", "Improvement of the 95% quantile (%)")):
        print("\n%s: %d instances, pairwise improvement over Nominal (%%), %s, r = 0.2, rho 0.75" % (game, n, lev))
        print("   by zeta: mean / q05 / q25 / median / q75 / q95  (share > 0 / = 0 / < 0)")
        for p in "BDC":
            print("   %-10s " % LB[p] + " | ".join("%5.2f %6.2f %5.2f %5.2f %5.2f %5.2f (%2.0f/%2.0f/%2.0f)" % (np.mean(P[(p, z)]), *np.quantile(P[(p, z)], [.05, .25, .5, .75, .95]),
                  100 * (np.array(P[(p, z)]) > 1e-9).mean(), 100 * (np.abs(P[(p, z)]) <= 1e-9).mean(), 100 * (np.array(P[(p, z)]) < -1e-9).mean()) for z in ZET))
        fig, ax = plt.subplots(1, 1, figsize=(6.5, 2.7)); fig.subplots_adjust(left=0.085, right=0.84, top=0.97, bottom=0.16)
        for k, z in enumerate(ZET):
            for jj, p in enumerate("BDC"):
                a = np.array(P[(p, z)]); x0 = k * 1.6 + (jj - 1) * 0.4; wd = 0.32; q = np.quantile(a, [.05, .25, .5, .75, .95])
                ax.plot([x0, x0], [q[0], q[1]], color="k", lw=0.6); ax.plot([x0, x0], [q[3], q[4]], color="k", lw=0.6)
                for y in (q[0], q[4]): ax.plot([x0 - wd * 0.3, x0 + wd * 0.3], [y, y], color="k", lw=0.6)
                ax.add_patch(plt.Rectangle((x0 - wd / 2, q[1]), wd, max(q[3] - q[1], 1e-3), facecolor=BX[p]["fc"], hatch=BX[p]["hatch"], edgecolor="k", lw=0.6))
                ax.plot([x0 - wd / 2, x0 + wd / 2], [q[2], q[2]], color="k", lw=1.2); ax.plot([x0], [a.mean()], marker="D", ms=3.0, mfc="k", mec="k", ls="none", zorder=5)
        ax.axhline(0, color="0.5", lw=0.5, ls=":")
        ax.set_xticks([k * 1.6 for k in range(5)]); ax.set_xticklabels([r"$\zeta = %g$" % z for z in ZET]); ax.set_xlim(-0.8, 7.2); ax.set_ylabel(yl)
        fig.legend(h, [LB[p] for p in "BDC"], loc="center right", bbox_to_anchor=(0.995, 0.55), frameon=True, edgecolor="k", fancybox=False, fontsize=8).get_frame().set_linewidth(0.5)
        fig.savefig(out + ".png", dpi=200); fig.savefig(out + ".pdf"); plt.close(fig); print("   written", out)
