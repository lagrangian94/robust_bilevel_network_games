# -*- coding: utf-8 -*-
# tex_loc_value_rerun.py (2026-12-05, user "둘 다 해"): Section 6.1 "Value of Hedging Belief Ambiguity" of the non-zero-sum manuscript with the numbers of the
#   server rerun (Julia 1.13 instances, agg_lv.py, docs/nz_location_value_rerun_2026-12-03.md).  Tables loc-value (a)(b), loc-coupling, loc-mech are regenerated
#   from true_dro/factor_5/logs/locval/agg_lv_res.json; the text numbers and the four sentences whose condition changed are replaced (each old string must
#   occur exactly once).  CRLF kept.
import io, json, re
P = "C:/Users/user/robust_bilevel_network_games/paper/joc-non_zero_sum/INFORMS-IJOC-Template.tex"
R = {k: v for k, v in json.load(open("C:/Users/user/robust_bilevel_network_games/true_dro/factor_5/logs/locval/agg_lv_res.json")).items()}
raw = io.open(P, encoding="utf-8", newline="").read(); assert "\r\n" in raw; s = raw.replace("\r\n", "\n")
def f(v, bold=False, paren=False, math=False):
    t = "%.2f" % v
    if t == "-0.00": t = "0.00"
    if math: return "$\\mathbf{%s}$" % t if bold else "$%s$" % t
    t = t.replace("-", "$-$"); t = "\\textbf{%s}" % t if bold else t
    return "(%s)" % t if paren else t
MODS = [p + r for p in "DBC" for r in ("0.1", "0.2", "0.3")]; NAME = {"D": "Data-DR", "B": "Belief-DR", "C": "Coupled-DR"}
def panel(key, n):
    Q = {w: R[str((key, w))][0] for w in MODS}; M = {w: R[str((key, w))][1] for w in MODS}
    best = []
    for k in range(n):
        w = max(MODS, key=lambda w: Q[w][k]); best.append(w if Q[w][k] > 0 else "N")
    out = ["Nominal & & " + " & ".join(f(0.0, bold=(best[k] == "N")) for k in range(n)) + "\\\\ \\addlinespace"]
    for p in "DBC":
        for i, r in enumerate(("0.1", "0.2", "0.3")):
            w = p + r; head = (NAME[p] + " & " + r) if i == 0 else (" & " + r)
            out.append(head + " & " + " & ".join(f(Q[w][k], bold=(best[k] == w)) for k in range(n)) + "\\\\")
            out.append("& & " + " & ".join(f(M[w][k], paren=True) for k in range(n)) + "\\\\" + (" \\addlinespace" if i == 2 and p != "C" else ""))
    return "\n".join(out) + "\n"
def swap_block(s, label, start_pat, new):
    a = s.index(label); b = s.index(start_pat, a); c = s.index("\\bottomrule", b); return s[:b] + new + s[c:]
s = swap_block(s, "\\label{tab:loc-value-a}", "Nominal & &", panel("A", 8))
s = swap_block(s, "\\label{tab:loc-value-b}", "Nominal & &", panel("B", 5))
tvB = " & ".join("%.2f" % v for v in R["tvB"]); old = "TV distance & & 0.12 & 0.23 & 0.34 & 0.45 & 0.52\\\\ \\midrule"; assert s.count(old) == 1; s = s.replace(old, "TV distance & & " + tvB + "\\\\ \\midrule")
assert "TV distance & & " + " & ".join("%.2f" % v for v in R["tvA"]) + "\\\\ \\midrule" in s
# coupling table
rows = []
for wn, lab in (("rho 0", "0"), ("rho 0.75", "0.75"), ("rho 1", "1")):
    v = R[str(("coup", wn))]; b = max(range(3), key=lambda k: v[k][0])
    rows.append("$\\rho = %s$ & " % lab + " & ".join(f(v[k][0], bold=(k == b), math=True) + " & " + f(v[k][1], math=True) for k in range(3)) + "\\\\")
a = s.index("\\label{tab:loc-coupling}"); b = s.index("\\midrule\n", a) + len("\\midrule\n"); c = s.index("\\bottomrule", b); s = s[:b] + "\n".join(rows) + "\n" + s[c:]
# mechanism table
def mrow(w, r, bold):
    v = R[str(("mech", w))]; nm = "Nominal" if w == "N" else NAME[w[0]]
    return "%s & %s & %.0f & %.1f & " % (nm, r, v[0], v[1]) + " & ".join(f(v[k], bold=bold[k - 2]) for k in (2, 3, 4)) + "\\\\"
mr = [mrow("N", "", [False] * 3), "\\addlinespace"]
for r in ("0.1", "0.2", "0.3"):
    ws = [p + r for p in "DBC"]; bw = [min(ws, key=lambda w: R[str(("mech", w))][k]) for k in (2, 3, 4)]
    mr += [mrow(w, r, [bw[j] == w for j in range(3)]) for w in ws] + (["\\addlinespace"] if r != "0.3" else [])
a = s.index("\\label{tab:loc-mech}"); b = s.index("\\midrule\n", a) + len("\\midrule\n"); c = s.index("\\bottomrule", b); s = s[:b] + "\n".join(mr) + "\n" + s[c:]
# text
T = [
("""When the true distribution is close to $\\hat q$, every robust model is worse
than Nominal also in the 95\\% quantile, and the loss grows with the radius.
At a TV distance of 0.04, Coupled-DR loses 1.0\\%, 2.9\\% and 4.7\\% at
$r = 0.1$, 0.2 and 0.3. As the distance grows, the improvement becomes
positive and the best radius increases, from $r = 0.1$ at distances up to
0.23 to $r = 0.2$ at about 0.35 and $r = 0.3$ at 0.45 and above. The loss in
the mean grows with the radius and changes little with the distance. It is
0.9\\% to 1.6\\%, 2.9\\% to 3.8\\% and 4.6\\% to 5.7\\% for Coupled-DR at
$r = 0.1$, 0.2 and 0.3. Wherever a robust model improves on Nominal,
Coupled-DR attains the largest improvement of the 95\\% quantile. Belief-DR
loses at most 1.8\\% in the mean and improves the 95\\% quantile by at most
3.1\\%. A shift of the center leads to the same conclusions. At equal TV
distance, the two subtables have the same best radius, and the improvements of
the 95\\% quantile differ by at most 1.2\\%, for example 5.34\\% and 4.60\\% for
Coupled-DR at $r = 0.2$ and a distance of about 0.35.""",
"""When the true distribution is close to $\\hat q$, the robust models are worse
than Nominal also in the 95\\% quantile, and the loss grows with the radius.
At a TV distance of 0.04, Coupled-DR loses 0.4\\%, 2.5\\% and 4.7\\% at
$r = 0.1$, 0.2 and 0.3. At 0.07, only Belief-DR and Coupled-DR with
$r = 0.1$ improve on Nominal, by 0.20\\% and 0.18\\%. As the distance grows,
the improvement becomes positive and the best radius increases, from
$r = 0.1$ at distances up to 0.22 to $r = 0.2$ at about 0.35 and $r = 0.3$
at 0.45 and above. The loss in the mean grows with the radius and changes
little with the distance. It is 0.5\\% to 1.3\\%, 2.4\\% to 3.5\\% and 4.2\\%
to 5.7\\% for Coupled-DR at $r = 0.1$, 0.2 and 0.3. From a distance of 0.12
on, Coupled-DR attains the largest improvement of the 95\\% quantile.
Belief-DR loses at most 2.0\\% in the mean and improves the 95\\% quantile by
at most 2.7\\%, and with $r = 0.1$ it also lowers the mean cost at distances
of 0.34 and above. A shift of the center leads to the same conclusions. At
equal TV distance, the two subtables have the same best radius, and the
improvements of the 95\\% quantile differ by at most 1.4\\%, for example
4.35\\% and 3.61\\% for Coupled-DR at $r = 0.2$ and a distance of about
0.35."""),
("""Coupled-DR improves the 95\\% quantile by 4.9\\%, 7.9\\% and 8.6\\% at
$r = 0.1$, 0.2 and 0.3. This is at least twice the improvement of Data-DR
and more than four times that of Belief-DR. Its mean cost is 1.1\\% to 5.0\\%
higher than that of Nominal, which exceeds the loss of Data-DR by at most
1.6\\%. The ratio of the sums over instances and pairs, which gives less
weight to pairs with a small 95\\% quantile of Nominal, yields 6.1\\%, 2.5\\%
and 1.5\\% for Coupled-DR, Data-DR and Belief-DR at $r = 0.2$.""",
"""Coupled-DR improves the 95\\% quantile by 3.5\\%, 5.8\\% and 6.8\\% at
$r = 0.1$, 0.2 and 0.3. At each radius, this is 1.5 to 3.0 times the
improvement of Data-DR and 2.8 to 3.9 times that of Belief-DR. Its mean cost
is 0.7\\% to 4.4\\% higher than that of Nominal, which exceeds the loss of
Data-DR by at most 1.3\\%. The ratio of the sums over instances and pairs,
which gives less weight to pairs with a small 95\\% quantile of Nominal,
yields 4.7\\%, 1.7\\% and 1.0\\% for Coupled-DR, Data-DR and Belief-DR at
$r = 0.2$."""),
("$r = 0.2$, the improvement of the 95\\% quantile of Coupled-DR is within\n0.7\\% of its largest value",
 "$r = 0.2$, the improvement of the 95\\% quantile of Coupled-DR is within\n1.0\\% of its largest value"),
("that of Nominal in 56\\% and worse in 14\\%, and better than that of Data-DR\nin 43\\% and worse in 17\\%.",
 "that of Nominal in 55\\% and worse in 20\\%, and better than that of Data-DR\nin 43\\% and worse in 23\\%."),
("model~\\citep{mohajerin2018data}. Nominal is disappointed in 51\\% of the test\npairs. Data-DR and Belief-DR reduce the disappointment to 29\\% to 39\\%, and\nCoupled-DR to 25\\%, 14\\% and 9\\% at $r = 0.1$, 0.2 and 0.3.",
 "model~\\citep{mohajerin2018data}. Nominal is disappointed in 52\\% of the test\npairs. Data-DR and Belief-DR reduce the disappointment to 28\\% to 40\\%, and\nCoupled-DR to 25\\%, 13\\% and 8\\% at $r = 0.1$, 0.2 and 0.3."),
("""Nominal by 3.4\\% to 8.6\\%, and the loss in the mean grows with $\\delta$, by
1.4\\% to 1.6\\% from $\\delta = 0$ to Product-DR. At $\\rho = 0.75$ and
$\\rho = 1$, the improvement varies by at most 0.3\\% across $\\delta$. At
$\\rho = 0$, where the belief is unrelated to the true distribution, it
increases with $\\delta$. The value of hedging against the follower's belief
is thus not sensitive to the choice of $\\delta$, and when the belief follows
the true distribution, $\\delta = r/3$ attains an improvement of the 95\\%
quantile at least as large as that of Product-DR at a loss in the mean that
is 0.5\\% smaller.""",
"""Nominal by 3.6\\% to 7.1\\%, and the loss in the mean grows with $\\delta$, by
2.3\\% from $\\delta = 0$ to Product-DR. At $\\rho = 0.75$ and $\\rho = 1$,
$\\delta = r/3$ attains the largest improvement, and the improvement varies
by at most 0.8\\% across $\\delta$. At $\\rho = 0$, where the belief is
unrelated to the true distribution, it increases with $\\delta$. The value of
hedging against the follower's belief thus changes by less than 1\\% with
$\\delta$, and when the belief follows the true distribution, $\\delta = r/3$
attains a larger improvement of the 95\\% quantile than Product-DR at a loss
in the mean that is 1.1\\% smaller."""),
("smallest at every radius, 7.90\\%, 6.21\\% and 5.31\\% against 11.05\\% for\nNominal.",
 "smallest at every radius, 7.58\\%, 5.62\\% and 4.76\\% against 10.42\\% for\nNominal."),
]
for old, new in T:
    assert s.count(old) == 1, old[:80]; s = s.replace(old, new)
io.open(P, "w", encoding="utf-8", newline="").write(s.replace("\n", "\r\n")); print("section 6.1 value numbers replaced")
