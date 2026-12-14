# tab:world network interdiction rows: zs_imp3.py data loading with WHO + Cd0.0, Cd0.6 (Product), r = 0.3, q95 and mean by world
src = open("C:/Users/user/robust_bilevel_network_games/docs/zs_interdiction_scripts/zs_imp3.py", encoding="utf-8").read()
src = src.replace('WHO = ["N"] + [p + r for r in RAD for p in "BDC"]', 'WHO = ["N"] + [p + r for r in RAD for p in "BDC"] + ["Cd0.0", "Cd0.6"]')
src = src.split("ig = {g: cells.index")[0]
exec(src)
def imp(w, j, col): m, mN = ST[w][:, j, :, col], ST[w][:, 2 + j, :, col]; return 100 * (mN - m) / np.abs(mN)
print("instances", len(G))
print("world        " + "".join("%22s" % w for w in ("Belief-DR 0.3", "Data-DR 0.3", "Coupled-DR 0.3", "Product (Cd0.6)", "delta 0 (Cd0.0)")))
for wn, c in WORLDS:
    print("%-12s " % wn[:12] + "".join("%11.2f /%8.2f" % (imp(w, 1, COLS.index(c)).mean(), imp(w, 0, COLS.index(c)).mean()) for w in ("B0.3", "D0.3", "C0.3", "Cd0.6", "Cd0.0")))
