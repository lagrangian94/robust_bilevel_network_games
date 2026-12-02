# -*- coding: utf-8 -*-
# Zero-sum interdiction, ledger docs/zs_interdiction_config_log.md entry 1, prediction Z1 h): config valid (no box, delta 0.1) of the enumeration script against the exact Benders logs
#   true_dro/factor_5/logs/value_eps0p{1,2,3}/S_10/<net>_menu[_datadr|_nominal|_product][_s<seed>].log  (RESULT ... status Z0 LB UB x).
#   Pairs: N <-> nominal (eps 0.3 folder), D0.1 <-> datadr eps 0.1, D0.3 <-> datadr eps 0.3, C r <-> menu eps r (delta 0.1), and C r <-> product eps r (r 0.1, 0.3; product = no coupling).
#   Per pair: same decision?  our value relative to the exact LB and UB (%).  If the decisions differ: our value of the exact decision (V0 / VD exact; LB_C a lower bound for C) minus ours (%).
import csv, re, os, collections
import sys
TAG = sys.argv[1] if len(sys.argv) > 1 else "valid2"
SP = "C:/Users/user/AppData/Local/Temp/claude/a31bffbb1639accd/0c3bef0c-6225-47f0-9ca2-86d66b8f1023/scratchpad/zsi/" + TAG + "/"
LG = "C:/Users/user/robust_bilevel_network_games/true_dro/factor_5/logs/"
NETS = ("abilene", "polska", "nobel_us", "grid5x5", "sioux_falls"); SEEDS = (42, 1, 2, 3, 4)
PAIRS = [("N", "0p3", "_nominal", None), ("D0.1", "0p1", "_datadr", "VD0.1"), ("D0.3", "0p3", "_datadr", "VD0.3"),
         ("C0.1", "0p1", "", "LB_C0.1"), ("C0.2", "0p2", "", "LB_C0.2"), ("C0.3", "0p3", "", "LB_C0.3"), ("C0.1", "0p1", "_product", "LB_C0.1"), ("C0.3", "0p3", "_product", "LB_C0.3")]
def exact(net, s, e, suf):
    f = LG + "value_eps%s/S_10/%s_menu%s%s.log" % (e, net, suf, "" if s == 42 else "_s%d" % s)
    if not os.path.exists(f): return None
    L = [l for l in open(f, encoding="utf-8", errors="replace") if l.startswith("RESULT")]
    if not L: return None
    d = dict(kv.split("=", 1) for kv in L[-1].split()[1:] if "=" in kv)
    return {"x": d["x"], "LB": float(d["LB"]), "UB": float(d["UB"]), "st": d["status"], "t": float(d["time"])}
norm = lambda x: ";".join(str(v) for v in sorted(int(t) for t in x.split(";")))
R = collections.defaultdict(list)
for net in NETS:
    for s in SEEDS:
        fs = SP + "sel_%s_s%d.csv" % (net, s)
        if not os.path.exists(fs): print("missing", fs); continue
        sel = {r["model"]: r for r in csv.DictReader(open(fs, encoding="utf-8"))}
        vn = {norm(r["x"]): r for r in csv.DictReader(open(SP + "vn_%s_s%d.csv" % (net, s), encoding="utf-8"))}
        for (m, e, suf, col) in PAIRS:
            ex = exact(net, s, e, suf)
            if ex is None or m not in sel: continue
            ox = norm(sel[m]["x"]); v = float(sel[m]["value"]); gap = (ex["UB"] - ex["LB"]) / ex["LB"] * 100
            same = ox == norm(ex["x"]); oe = None
            if not same:
                r = vn[norm(ex["x"])]; oe = float(r["V0" if col is None else col])
            R[(m, suf)].append(dict(net=net, s=s, same=same, v=v, LB=ex["LB"], UB=ex["UB"], gap=gap, st=ex["st"], ox=ox, ex=norm(ex["x"]), oe=oe,
                                    dLB=(v - ex["LB"]) / ex["LB"] * 100, dUB=(v - ex["UB"]) / ex["UB"] * 100))
print("pair                 n  same x   exact gap>0.5%   ours-LB %% (median, min, max)   ours-UB %% (max)   inside [LB-1e-4, UB+1e-4]")
for (m, e, suf, col) in PAIRS:
    L = R[(m, suf)]
    if not L: continue
    dl = sorted(r["dLB"] for r in L); ins = sum(r["LB"] * (1 - 1e-6) - 1e-4 <= r["v"] <= r["UB"] * (1 + 1e-6) + 1e-4 for r in L)
    print("%-6s vs %-9s %3d  %2d/%-3d  %2d               %+7.3f %+7.3f %+7.3f          %+7.3f           %d/%d" % (
        m, (suf or "_menu")[1:], len(L), sum(r["same"] for r in L), len(L), sum(r["gap"] > 0.5 for r in L), dl[len(dl) // 2], dl[0], dl[-1], max(r["dUB"] for r in L), ins, len(L)))
print("\ndecisions that differ (ours | exact; our value; exact LB, UB, status; our value of the exact decision minus ours, %; for C a lower bound of that value)")
for (m, e, suf, col) in PAIRS:
    for r in R[(m, suf)]:
        if not r["same"]:
            print("  %-5s %-8s %-12s s%-3d ours %-7s %.6f | exact %-7s LB %.6f UB %.6f %-8s gap %.2f%% | ours at exact x %+.3f%%" % (
                m, (suf or "_menu")[1:], r["net"], r["s"], r["ox"], r["v"], r["ex"], r["LB"], r["UB"], r["st"], r["gap"], (r["oe"] - r["v"]) / r["v"] * 100))
