# Zero-sum interdiction, main2 (50 instances, seeds 42,1..9): q95 of each model minus Nominal by world, radius 0.1 and 0.3. Black-and-white draft.
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = json.load(open("agg_zs_main2_42-1-2-3-4-5-6-7-8-9.json", encoding="utf-8"))
order = [0, 2, 3, 4, 5, 6, 1]; lab = ["belief\nonly", "rho=1", "0.75", "0.5", "0.25", "0", "truth\nonly"]
sty = {"B": ("Belief-DR", "o", ":"), "D": ("Data-DR", "s", "--"), "C": ("Coupled-DR", "^", "-")}
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for a, r in zip(ax, ("0.1", "0.3")):
    for p, (nm, mk, ls) in sty.items():
        q = O[p + r]["q95"]; y = [q[k][0] for k in order]; e = [q[k][1] for k in order]
        a.errorbar(range(7), y, yerr=e, marker=mk, ls=ls, color="k", mfc="white" if p == "B" else "k", capsize=2, lw=1, ms=5, label=nm)
    a.axhline(0, color="0.6", lw=0.8); a.set_xticks(range(7)); a.set_xticklabels(lab, fontsize=8); a.set_title("radius %s" % r, fontsize=10)
ax[0].set_ylabel("q95 minus Nominal (% of Nominal cost at q-hat)", fontsize=8); ax[0].legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig("zs_main2_50_q95_by_world.png", dpi=150); fig.savefig("zs_main2_50_q95_by_world.pdf")
