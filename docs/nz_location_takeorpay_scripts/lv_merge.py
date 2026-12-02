# -*- coding: utf-8 -*-
# lv_merge.py (2026-12-02, ledger 4.40): per-instance version of mk_selx.py, mk_seld.py, mk_sele.py, mk_selg.py for the server rerun (lv_run.sh).
#   python3 lv_merge.py <stage> <g> <s> <dw dir>
#   x: sel_dwps3x = sel_dwps3c + selx rows of B0.3, C0.2, C0.3            (mk_selx.py)
#   d: sel_dwps3d = sel_dwps3x + selx rows of Cd0.0, Cd0.6                 (mk_seld.py without Cd0.3)
#   e: sel_dwps3e = sel_dwps3d + C0.1e, C0.2e, C0.3e (cost table 1 keeps the old choice of C, C0.2, C0.3; table 2 from sele)   (mk_sele.py without C0.5)
#   g: sel_dwps3g = sel_dwps3e + B0.1e, B0.2e, B0.3e, Cd0.0e, Cd0.6e (same rule)                                                (mk_selg.py)
import sys
st, g, s, O = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].rstrip("/") + "/"
rd = lambda f: open(O + f, encoding="utf-8").read().splitlines()
def add_selx(base, labs, out):
    lines = rd(base % (g, s)); add = []
    for lab in labs:
        r = rd("selx_dwps3_%s_g%d_s%d.csv" % (lab, g, s))[1:]; assert len(r) == 2 and all(x.split(",")[3] == lab for x in r), (lab, r); add += r
    open(O + out % (g, s), "w", encoding="utf-8", newline="\n").write("\n".join(lines + add) + "\n")
def add_sele(base, olds, out):
    lines = rd(base % (g, s)); rows = [l.split(",") for l in lines[1:]]; add = []; ch = []
    for lab, old in olds.items():
        o = {r[0]: r for r in rows if r[3] == old}; assert set(o) == {"1", "2"}, (lab, old)
        e = rd("sele_dwps3_%s_g%d_s%d.csv" % (lab, g, s))[1:]; assert len(e) == 1, lab
        f = e[0].split(","); assert f[0] == "2" and f[3] == lab + "e" and f[1:3] == o["2"][1:3], (lab, f)
        add += [",".join(o["1"][:3] + [lab + "e", o["1"][4]]), e[0]]
        f[4] != o["2"][4] and ch.append(lab)
    open(O + out % (g, s), "w", encoding="utf-8", newline="\n").write("\n".join(lines + add) + "\n")
    return ch
if st == "x": add_selx("sel_dwps3c_g%d_s%d.csv", ("B0.3", "C0.2", "C0.3"), "sel_dwps3x_g%d_s%d.csv")
elif st == "d": add_selx("sel_dwps3x_g%d_s%d.csv", ("Cd0.0", "Cd0.6"), "sel_dwps3d_g%d_s%d.csv")
elif st == "e": print("MERGE e changed:", add_sele("sel_dwps3d_g%d_s%d.csv", {"C0.1": "C", "C0.2": "C0.2", "C0.3": "C0.3"}, "sel_dwps3e_g%d_s%d.csv"))
elif st == "g": print("MERGE g changed:", add_sele("sel_dwps3e_g%d_s%d.csv", {l: l for l in ("B0.1", "B0.2", "B0.3", "Cd0.0", "Cd0.6")}, "sel_dwps3g_g%d_s%d.csv"))
else: sys.exit("stage must be x, d, e or g")
print("MERGE %s g%d s%d done" % (st, g, s))
