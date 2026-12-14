# tab:world location rows: imp over Nominal by world, r = 0.3, from agg_lv.py data loading (no figures written)
src = open("C:/Users/user/robust_bilevel_network_games/docs/nz_location_takeorpay_scripts/agg_lv.py", encoding="utf-8").read()
src = src.split("# ---------------------------------------------------------------- Table loc-value")[0]
exec(src)
print("\nworld      " + "".join("%22s" % w for w in ("Belief-DR 0.3", "Data-DR 0.3", "Coupled-DR 0.3", "Product")))
for wn in ("rho 1", "rho 0.75", "rho 0"):
    print("%-10s " % wn + "".join("%11.2f /%8.2f" % (imp(wn, w).mean(), imp(wn, w, j=0).mean()) for w in ("B0.3", "D0.3", "C0.3", "Cd0.6")))
