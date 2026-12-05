# -*- coding: utf-8 -*-
# agg_lv.py (2026-12-03, ledger 4.40): manuscript location value exhibits from the server rerun (Julia 1.13 instances, 150 runs), one script for
#   Table loc-value (agg_h.py panels A and B), the text numbers of Section "Value of Hedging Belief Ambiguity" (agg_imp3.py: averages, ratio of sums,
#   win/tie/lose, disappointment, figure data), Table loc-coupling (agg_y.py (B)), Table loc-mech (agg_mech.py part 1a / part 2, mk_mechf decisions).
#   Input true_dro/factor_5/logs/locval/geo: zsfin (main grid gamma 0.1-10 x zeta 0-5, seeds 9595), zsfin_h (zeta 0, gamma 30 / 100, seeds 9696),
#   mechfin, dw (enumeration csv, cpe / cpy logs).  The rerun evaluates the final decisions directly (labels N, D0.r, B0.re, C0.re, Cd0.0e, Cd0.6e),
#   so the old re-evaluation folders (zss3f / zss3g) and the tie rule of agg_imp2 are not needed; the DEEP lines only give the in-sample values.
#   Scale: 100 (m_N - m) / |m_N|, m = q95 or mean of the out-of-sample cost (store cost + CVaR of B's loss under the true distribution), per instance and cell.
#   Draft figures (fig:loc-zeta, fig:loc-disappoint in the old format) to docs/figs/nz_location_takeorpay/*_new_draft.png; nothing is written to paper/.
import csv, collections, re, json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
GEO = "C:/Users/user/robust_bilevel_network_games/true_dro/factor_5/logs/locval/geo/"; FIG = "C:/Users/user/robust_bilevel_network_games/docs/figs/nz_location_takeorpay/"
ZET = (0.0, 0.5, 1.0, 2.0, 5.0); GA = (10.0, 3.0, 1.0, 0.5, 0.3, 0.1); GH = (100.0, 30.0); RAD = ("0.1", "0.2", "0.3")
WORLDS = (("rho 0.75", "JU0.75"), ("rho 1", "JU1.0"), ("rho 0", "JU0.0"))
MOD = ["N"] + ["D" + r for r in RAD] + ["B" + r for r in RAD] + ["C" + r for r in RAD] + ["Cd0.0", "Cd0.6"]
NM = {"N": "Nominal", "D": "Data-DR", "B": "Belief-DR", "C": "Coupled-DR"}
def lab(w): return w if w == "N" or w[0] == "D" else w + "e"
def nm(w): return "Nominal" if w == "N" else ("delta 0" if w == "Cd0.0" else "Product" if w == "Cd0.6" else NM[w[0]] + " " + w[1:])
def par(x): pr = [p.split(":") for p in x.strip("{}").split(";") if p]; return [int(a) for a, _ in pr], [float(b) for _, b in pr]
def rows(f): return list(csv.DictReader(open(f, encoding="utf-8")))
def se(v, g):
    v = np.asarray(v, float); g = np.asarray(g); m = v.mean(); G = np.unique(g)
    e = np.array([(v[g == k] - m).sum() for k in G]); return m, np.sqrt((e ** 2).sum() * len(G) / (len(G) - 1)) / len(v)
def load(folder, g, s, ncell):
    "dec (scen 2), store cost, J[col][(gamma, zeta)][x] = array over draws m = 1..100, TV[(gamma, zeta)] = list of tv_p_q"
    O = GEO + folder + "/"; dec = {r["who"]: r for r in rows(O + "dec_g%d_s%d.csv" % (g, s)) if r["scen"] == "2"}
    q0, c = float(dec["N"]["q0"]), float(dec["N"]["c"]); cost = lambda x: q0 * len(par(x)[0]) + c * sum(par(x)[1])
    rd = csv.reader(open(O + "eval_g%d_s%d.csv" % (g, s), encoding="utf-8")); hd = next(rd); assert hd[:5] == ["seed", "gamma", "zeta", "m", "x"], hd
    T = collections.defaultdict(dict)
    for r in rd:
        for k in range(5, len(hd)): T[(hd[k], float(r[1]), float(r[2]), r[4])][int(r[3])] = float(r[k])
    J = collections.defaultdict(lambda: collections.defaultdict(dict))
    for (col, ga, z, x), d in T.items(): assert sorted(d) == list(range(1, 101)), (folder, g, s); J[col][(ga, z)][x] = np.array([d[m] for m in range(1, 101)])
    assert all(len(J[col]) == ncell for col in J), (folder, g, s)
    TV = collections.defaultdict(list)
    for r in rows(O + "draw_g%d_s%d.csv" % (g, s)): TV[(float(r["gamma"]), float(r["zeta"]))].append(float(r["tv_p_q"]))
    return dec, cost, J, TV
RD = re.compile(r"^DEEP (\S+) g\d+ seed \d+: (\d+) deep points, old stored (\S+) recomputed (\S+) deep (\S+), new found (\S+) deep (\S+), holds (-?\d), final=(\S+), (\d+) s")
RS = re.compile(r"^SELE (\S+) g\d+ seed \d+: old=(\S+) new=(\S+) changed")
def deep(g, s):
    "{label: (final decision, in-sample value without store cost or None (B kept its old decision: V0 + adv), old decision)} from the cpe / cpy logs"
    F = {}
    for lg in ("cpe", "cpy"):
        sel = {}
        for l in open(GEO + "dw/%s_dwps3_g%d_s%d.log" % (lg, g, s), encoding="utf-8", errors="replace"):
            m = RS.match(l)
            if m: sel[m.group(1)] = (m.group(2), m.group(3))
            m = RD.match(l)
            if m:
                w = m.group(1); old, new = sel[w]; fin = m.group(9); assert fin in (old, new), (g, s, l)
                vnew = float(m.group(7)) if m.group(7) != "NaN" else float(m.group(6))
                if w[0] == "B": V = None if fin == old else vnew
                else: V = float(m.group(5)) if fin == old else vnew
                F[w] = (fin, V, old)
    return F
# ---------------------------------------------------------------- read all runs
ST = {(wn, w): [] for wn, _ in WORLDS for w in MOD}; H = {w: [] for w in MOD}; DIS = {w: [] for w in MOD[:10]}
BOX = {(w, z): [] for w in ("N", "B0.2", "D0.2", "C0.2") for z in ZET}; EXC = {(w, z): [] for w in ("N", "B0.2", "D0.2", "C0.2") for z in ZET}
TV, TVH = collections.defaultdict(list), collections.defaultdict(list); G = []; NCHG = collections.Counter(); NDIFF = collections.Counter()
for g in range(1, 16):
    for s in range(1, 11):
        dec, cost, J, tv = load("zsfin", g, s, 30); cells = sorted(J["JU0.75"]); G.append(g)
        dh, costh, JH, tvh = load("zsfin_h", g, s, 2)
        for k, v in tv.items(): TV[k] += v
        for k, v in tvh.items(): TVH[k[0]] += v
        F = deep(g, s); en = {r["x"]: r for r in rows(GEO + "dw/dw_dwps3_g%d_s%d.csv" % (g, s))}; bx = {r["x"]: r for r in rows(GEO + "dw/dwx_dwps3_B0.3_g%d_s%d.csv" % (g, s))}
        X = {}
        for w in MOD:
            x = dec[lab(w)]["x"]; assert dh[lab(w)]["x"] == x, (g, s, w); X[w] = x
            if w[0] in "BC" and not w.startswith("Cd"):
                fin, V, old = F[w]; assert fin == x, (g, s, w, fin, x); NCHG[w] += fin != old
            NDIFF[w] += x != X["N"]
        for wn, col in WORLDS:
            for w in MOD:
                a = np.array([J[col][cl][X[w]] for cl in cells]) + cost(X[w]); assert a.shape == (30, 100); ST[(wn, w)].append(np.c_[a.mean(1), np.quantile(a, .95, axis=1)])
        for w in MOD:
            a = np.array([JH["JU0.75"][(ga, 0.0)][X[w]] for ga in GH]) + cost(X[w]); H[w].append(np.c_[a.mean(1), np.quantile(a, .95, axis=1)])
        mN = np.array([J["JU0.75"][cl][X["N"]] + cost(X["N"]) for cl in cells]).mean(1)
        for w in MOD[:10]:      # disappointment: in-sample value V (store cost cancels)
            x = X[w]
            if w == "N": V = float(en[x]["V0"])
            elif w[0] == "D": V = float(en[x]["VD" + w[1:]])
            elif w[0] == "B":
                V = F[w][1]
                if V is None: V = float(en[x]["V0"]) + float(en[x]["adv" + w[1:]] if w[1:] != "0.3" else bx[x]["adv0.3"])
            else: V = F[w][1]
            assert np.isfinite(V), (g, s, w)
            Jw = np.array([J["JU0.75"][cl][x] for cl in cells]); DIS[w].append((Jw > V + 1e-6).mean(1))
            if w in ("N", "B0.2", "D0.2", "C0.2"):
                for i, cl in enumerate(cells):
                    BOX[(w, cl[1])].extend(100 * (mN[i] - (Jw[i] + cost(x))) / abs(mN[i])); EXC[(w, cl[1])].extend(100 * (Jw[i] - V) / abs(V + cost(x)))
G = np.array(G); ST = {k: np.array(v) for k, v in ST.items()}; H = {k: np.array(v) for k, v in H.items()}; DIS = {k: np.array(v) for k, v in DIS.items()}
print("runs %d; final decision differs from the candidate-restricted one: %s" % (len(G), dict(NCHG)))
print("decision differs from Nominal (runs): " + ", ".join("%s %d" % (w, NDIFF[w]) for w in MOD[1:]))
assert (ST[("rho 0.75", "N")][:, :, 1] < 0).all()
def imp(wn, w, idx=None, j=1):
    A, B = ST[(wn, "N")][:, :, j], ST[(wn, w)][:, :, j]; I = 100 * (A - B) / np.abs(A); return I if idx is None else I[:, idx]
RES = {}
# ---------------------------------------------------------------- Table loc-value
def hi(w, k, j): A, B = H["N"][:, k, j], H[w][:, k, j]; return 100 * (A - B) / np.abs(A)
print("\nTABLE loc-value PANEL A (zeta = 0, rho 0.75): q95 / (mean) improvement over Nominal (%)")
print("   %-14s" % "gamma" + "".join("%17g" % ga for ga in GH + GA))
tvA = [np.mean(TVH[ga]) for ga in GH] + [np.mean(TV[(ga, 0.0)]) for ga in GA]; print("   %-14s" % "TV distance" + "".join("%17.2f" % v for v in tvA)); RES["tvA"] = tvA
for w in MOD[1:10]:
    q = [hi(w, k, 1).mean() for k in range(2)] + [imp("rho 0.75", w, cells.index((ga, 0.0))).mean() for ga in GA]
    m = [hi(w, k, 0).mean() for k in range(2)] + [imp("rho 0.75", w, cells.index((ga, 0.0)), 0).mean() for ga in GA]
    RES[("A", w)] = (q, m); print("   %-14s" % nm(w) + "".join("%17s" % ("%6.2f (%6.2f)" % (a, b)) for a, b in zip(q, m)))
print("\nTABLE loc-value PANEL B (gamma = 10, rho 0.75): q95 / (mean) improvement over Nominal (%)")
print("   %-14s" % "zeta" + "".join("%17g" % z for z in ZET))
tvB = [np.mean(TV[(10.0, z)]) for z in ZET]; print("   %-14s" % "TV distance" + "".join("%17.2f" % v for v in tvB)); RES["tvB"] = tvB
for w in MOD[1:10]:
    q = [imp("rho 0.75", w, cells.index((10.0, z))).mean() for z in ZET]; m = [imp("rho 0.75", w, cells.index((10.0, z)), 0).mean() for z in ZET]
    RES[("B", w)] = (q, m); print("   %-14s" % nm(w) + "".join("%17s" % ("%6.2f (%6.2f)" % (a, b)) for a, b in zip(q, m)))
for pn in "AB":
    n = len(RES[(pn, "D0.1")][0]); best = [max(MOD[1:10], key=lambda w: RES[(pn, w)][0][k]) for k in range(n)]
    print("   panel %s best q95 per column (Nominal 0 if all negative): " % pn + " ".join(b if RES[(pn, b)][0][k] > 0 else "N" for k, b in enumerate(best)))
# ---------------------------------------------------------------- text numbers
print("\nALL 30 cells (gamma <= 10), rho 0.75: q95 / mean improvement (%), clustered SE of q95, ratio of sums of q95, win/tie/lose of q95 vs Nominal")
for w in MOD[1:]:
    Iq, Im = imp("rho 0.75", w), imp("rho 0.75", w, j=0); a, e = se(Iq.mean(1), G)
    A, B = ST[("rho 0.75", "N")][:, :, 1], ST[("rho 0.75", w)][:, :, 1]; rs = 100 * (A - B).sum() / np.abs(A).sum(); d = B - A
    RES[("all", w)] = (float(Iq.mean()), float(Im.mean()), float(rs))
    print("   %-16s %6.2f (%.2f) / %6.2f   ratio of sums %6.2f   %2.0f/%2.0f/%2.0f" % (nm(w), a, e, Im.mean(), rs, 100 * (d < -1e-6).mean(), 100 * (abs(d) <= 1e-6).mean(), 100 * (d > 1e-6).mean()))
d = ST[("rho 0.75", "C0.2")][:, :, 1] - ST[("rho 0.75", "D0.2")][:, :, 1]
print("   q95 Coupled-DR 0.2 vs Data-DR 0.2 over instance x cell: better %.0f%%, tie %.0f%%, worse %.0f%%" % (100 * (d < -1e-6).mean(), 100 * (abs(d) <= 1e-6).mean(), 100 * (d > 1e-6).mean()))
print("\nby gamma (averaged over zeta), rho 0.75, q95 improvement (%):  " + " ".join("%6s" % ("g=%g" % ga) for ga in GA))
for w in MOD[1:10]: print("   %-16s " % nm(w) + " ".join("%6.2f" % imp("rho 0.75", w, [i for i, cl in enumerate(cells) if cl[0] == ga]).mean() for ga in GA))
print("\nDISAPPOINTMENT P(out-of-sample CVaR > own in-sample value), rho 0.75 (%) by zeta and all (SE)")
for w in MOD[:10]:
    D = 100 * DIS[w]; a, e = se(D.mean(1), G); RES[("dis", w)] = float(a)
    print("   %-16s " % nm(w) + " ".join("%6.1f" % D[:, [i for i, cl in enumerate(cells) if cl[1] == z]].mean() for z in ZET) + "    %5.1f (%.1f)" % (a, e))
print("   share bounded (excess <= 0) at r = 0.2 and upper quartile of the excess by zeta:")
for w in ("N", "B0.2", "D0.2", "C0.2"):
    print("   %-6s bounded %4.1f%%  q75 " % (w, 100 * np.mean([(np.array(EXC[(w, z)]) <= 1e-9).mean() for z in ZET])) + " ".join("%6.2f" % np.quantile(EXC[(w, z)], .75) for z in ZET))
# ---------------------------------------------------------------- Table loc-coupling
print("\nTABLE loc-coupling (r = 0.3, 30 cells): q95 / mean improvement over Nominal (%)")
print("   %-10s %16s %16s %16s" % ("world", "delta 0", "delta r/3", "Product (2r)"))
for wn, _ in (("rho 0", 0), ("rho 0.75", 0), ("rho 1", 0)):
    v = [(imp(wn, w).mean(), imp(wn, w, j=0).mean()) for w in ("Cd0.0", "C0.3", "Cd0.6")]; RES[("coup", wn)] = v
    print("   %-10s " % wn + " ".join("%16s" % ("%6.2f / %6.2f" % t) for t in v))
# ---------------------------------------------------------------- Table loc-mech (agg_mech.py part 1a slack, part 2 worst-10 damages)
BETA = 0.4; S = 10; q = np.full(S, 0.1)
def cvar(Z, p):
    o = np.argsort(-Z); cp = p / (1 - BETA); rest = 1.0; v = 0.0
    for k in o:
        m = min(cp[k], rest); v += m * Z[k]; rest -= m
        if rest <= 1e-12: break
    return v
WM = ["N"] + [p + r for r in RAD for p in "DBC"]; MR = {w: [] for w in WM}
for g in range(1, 16):
    for s in range(1, 11):
        dm = {r["who"]: r for r in rows(GEO + "mechfin/dec_g%d_s%d.csv" % (g, s)) if r["scen"] == "2"}; dz = {r["who"]: r for r in rows(GEO + "zsfin/dec_g%d_s%d.csv" % (g, s)) if r["scen"] == "2"}
        q0, c = float(dm["N"]["q0"]), float(dm["N"]["c"]); M = {}
        for r in rows(GEO + "mechfin/mech_g%d_s%d.csv" % (g, s)):
            M.setdefault(r["x"], {})[(r["bel"], int(r["i"]), int(r["j"]))] = (float(r["hB"]), np.array([float(r["Z%d" % k]) for k in range(1, S + 1)]), float(r["cap"]), int(r["nsite"]))
        hB0, Z0, cap0, ns0 = M[dm["N"]["x"]][("q", 0, 0)]; L = abs(cvar(Z0, q) + q0 * ns0 + c * cap0); k = 100 / L
        for w in WM:
            x = dm[lab(w)]["x"]; assert x == dz[lab(w)]["x"], (g, s, w); m = M[x]; hq, Zq, cap, ns = m[("q", 0, 0)]; base = cvar(Zq, q)
            dD, dB, dT, dh = [], [], [], []
            for i in range(1, S + 1):
                for j in range(1, S + 1):
                    if i == j: continue
                    a = q.copy(); a[j - 1] += a[i - 1]; a[i - 1] = 0.0; h, Z = m[("pair", i, j)][:2]
                    dD.append(cvar(Zq, a) - base); dB.append(cvar(Z, q) - base); dT.append(cvar(Z, a) - base); dh.append(h - hq)
            dD, dB, dT, dh = map(np.array, (dD, dB, dT, dh)); ob = np.argsort(-dB)[:10]
            MR[w].append((cap - hq, -dh[ob].mean(), k * np.sort(dD)[-10:].mean(), k * dB[ob].mean(), k * np.sort(dT)[-10:].mean()))
print("\nTABLE loc-mech (150 runs): capacity beyond commitments | decrease of commitments (belief worst 10) | worst-10 damage in %% of Nominal's in-sample cost: true dist. / belief / both")
for w in WM:
    a = np.array(MR[w]).mean(0); RES[("mech", w)] = [float(v) for v in a]
    print("   %-16s %5.0f  %5.1f  | %5.2f  %5.2f  %5.2f" % ((nm(w),) + tuple(a)))
json.dump({str(k): v for k, v in RES.items()}, open(GEO + "../agg_lv_res.json", "w"), indent=0, default=float)
# ---------------------------------------------------------------- draft figures in the old manuscript format (r = 0.2)
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": 0.6, "axes.unicode_minus": False, "xtick.direction": "in", "ytick.direction": "in"})
BX = {"N": dict(fc="w", hatch=""), "B": dict(fc="w", hatch="////"), "D": dict(fc="w", hatch="...."), "C": dict(fc="0.75", hatch="")}; LB = {"N": "Nominal", "B": "Belief-DR", "D": "Data-DR", "C": "Coupled-DR"}
h = [plt.Rectangle((0, 0), 1, 1, facecolor=BX[p]["fc"], hatch=BX[p]["hatch"], edgecolor="k", lw=0.6) for p in "NBDC"]
for D, yl, name in ((BOX, "Improvement over Nominal (%)", "loc_value_zeta_new_draft"), (EXC, "Out-of-sample disappointment (%)", "loc_disappoint_zeta_new_draft")):
    fig, ax = plt.subplots(1, 1, figsize=(6.5, 2.7)); fig.subplots_adjust(left=0.085, right=0.84, top=0.97, bottom=0.16)
    for kz, z in enumerate(ZET):
        for jj, p in enumerate("NBDC"):
            w = "N" if p == "N" else p + "0.2"; a = np.array(D[(w, z)]); x0 = kz * 1.6 + (jj - 1.5) * 0.34; wd = 0.27; qq = np.quantile(a, [.05, .25, .5, .75, .95])
            ax.plot([x0, x0], [qq[0], qq[1]], color="k", lw=0.6); ax.plot([x0, x0], [qq[3], qq[4]], color="k", lw=0.6)
            for y in (qq[0], qq[4]): ax.plot([x0 - wd * 0.3, x0 + wd * 0.3], [y, y], color="k", lw=0.6)
            ax.add_patch(plt.Rectangle((x0 - wd / 2, qq[1]), wd, qq[3] - qq[1], facecolor=BX[p]["fc"], hatch=BX[p]["hatch"], edgecolor="k", lw=0.6))
            ax.plot([x0 - wd / 2, x0 + wd / 2], [qq[2], qq[2]], color="k", lw=1.2); ax.plot([x0], [a.mean()], marker="D", ms=3.0, mfc="k", mec="k", ls="none", zorder=5)
    ax.axhline(0, color="0.5", lw=0.5, ls=":"); ax.set_xticks([kz * 1.6 for kz in range(5)]); ax.set_xticklabels([r"$\zeta = %g$" % z for z in ZET]); ax.set_xlim(-0.8, 7.2); ax.set_ylabel(yl)
    fig.legend(h, [LB[p] for p in "NBDC"], loc="center right", bbox_to_anchor=(0.995, 0.55), frameon=True, edgecolor="k", fancybox=False, fontsize=8).get_frame().set_linewidth(0.5)
    fig.savefig(FIG + name + ".png", dpi=200); fig.savefig(FIG + name + ".pdf"); plt.close(fig)
print("\ndraft figures written (docs/figs/nz_location_takeorpay/*_new_draft)")
