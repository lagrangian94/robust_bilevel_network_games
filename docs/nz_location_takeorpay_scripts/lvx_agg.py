# -*- coding: utf-8 -*-
# lvx_agg.py (2026-12-19, 사용자 "r 0.2 지금 평가"): 원고 그림 fig:value (입지, r 0.2) 와 본문 숫자를 정확 결정으로 다시 모은다.
#   가치 실험 결정 (국소 탐색, dec csv 의 B0.2e·C0.2e) 과 정확 재풀이 결정 (output/loc_value_exact/exact_r0.2.csv, lvx_prep.py) 을 나란히.
#   평가값은 결정 x 별로 저장되어 있어 (평가 표본은 결정과 무관) 기존 geo/zsfin·zsfin_h 에서 찾고, 없는 x 만 lvx_eval.sh 가 새로 평가한 geo/zsfin_x·zsfin_hx 에서 찾는다.
#   새 평가와 함께 다시 평가한 N 과 기존 값의 차이 (재평가 잡음) 를 적는다. 척도는 agg_lv.py 와 같음: 100 (m_N − m) / |m_N|, m = 95% 분위 또는 평균 (점포비 + CVaR).
#   in-sample 값이 필요한 disappointment 는 다시 계산하지 않는다.
import csv, collections, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
P = "C:/Users/user/robust_bilevel_network_games/"; GEO = P + "true_dro/factor_5/logs/locval/geo/"
GA = (10.0, 3.0, 1.0, 0.5, 0.3, 0.1); GH = (100.0, 30.0); WORLDS = (("rho 0.75", "JU0.75"), ("rho 1", "JU1.0"), ("rho 0", "JU0.0"))
def par(x): pr = [p.split(":") for p in x.strip("{}").split(";") if p]; return [int(a) for a, _ in pr], [float(b) for _, b in pr]
def rows(f): return list(csv.DictReader(open(f, encoding="utf-8")))
def load(folder, g, s, ncell):
    O = GEO + folder + "/"; dec = {r["who"]: r for r in rows(O + "dec_g%d_s%d.csv" % (g, s)) if r["scen"] == "2"}
    rd = csv.reader(open(O + "eval_g%d_s%d.csv" % (g, s), encoding="utf-8")); hd = next(rd); assert hd[:5] == ["seed", "gamma", "zeta", "m", "x"], hd
    T = collections.defaultdict(dict)
    for r in rd:
        for k in range(5, len(hd)): T[(hd[k], float(r[1]), float(r[2]), r[4])][int(r[3])] = float(r[k])
    J = collections.defaultdict(lambda: collections.defaultdict(dict))
    for (col, ga, z, x), d in T.items(): assert sorted(d) == list(range(1, 101)), (folder, g, s); J[col][(ga, z)][x] = np.array([d[m] for m in range(1, 101)])
    assert all(len(J[col]) == ncell for col in J), (folder, g, s)
    TV = collections.defaultdict(list)
    for r in rows(O + "draw_g%d_s%d.csv" % (g, s)): TV[(float(r["gamma"]), float(r["zeta"]))].append(float(r["tv_p_q"]))
    return dec, J, TV
EX = collections.defaultdict(dict)
for r in rows(P + "output/loc_value_exact/exact_r0.2.csv"): EX[(int(r["g"]), int(r["s"]))][r["model"]] = r["x"]
MOD = ("N", "D0.2", "B0.2", "B0.2x", "C0.2", "C0.2x"); LAB = {"N": "N", "D0.2": "D0.2", "B0.2": "B0.2e", "C0.2": "C0.2e"}
ST = {(wn, w): [] for wn, _ in WORLDS for w in MOD}; H = {w: [] for w in MOD}; TV, TVH = collections.defaultdict(list), collections.defaultdict(list)
nnew, nchk, maxdev, NOISE = 0, 0, 0.0, []
for g in range(1, 16):
    for s in range(1, 11):
        dec, J, tv = load("zsfin", g, s, 30); dh, JH, tvh = load("zsfin_h", g, s, 2); cells = sorted(J["JU0.75"])
        q0, c = float(dec["N"]["q0"]), float(dec["N"]["c"]); cost = lambda x: q0 * len(par(x)[0]) + c * sum(par(x)[1])
        for k, v in tv.items(): TV[k] += v
        for k, v in tvh.items(): TVH[k[0]] += v
        X = {w: dec[LAB[w]]["x"] for w in LAB}; X["B0.2x"] = EX[(g, s)]["B0.2"]; X["C0.2x"] = EX[(g, s)]["C0.2"]
        if os.path.exists(GEO + "zsfin_x/eval_g%d_s%d.csv" % (g, s)):
            _, J2, _ = load("zsfin_x", g, s, 30); _, JH2, _ = load("zsfin_hx", g, s, 2); nnew += 1
            for col in J:
                for cl in cells: maxdev = max(maxdev, abs(J2[col][cl][X["N"]] - J[col][cl][X["N"]]).max()); nchk += 1
                for cl in JH[col]: maxdev = max(maxdev, abs(JH2[col][cl][X["N"]] - JH[col][cl][X["N"]]).max())
            a0 = np.array([J["JU0.75"][cl][X["N"]] for cl in cells]) + cost(X["N"]); a1 = np.array([J2["JU0.75"][cl][X["N"]] for cl in cells]) + cost(X["N"])
            q0_, q1_ = np.quantile(a0, .95, axis=1), np.quantile(a1, .95, axis=1); NOISE.append(100 * (q0_ - q1_) / np.abs(q0_))
            for col in J2:
                for cl in cells: J[col][cl].update({x: v for x, v in J2[col][cl].items() if x not in J[col][cl]})
                for cl in JH2[col]: JH[col][cl].update({x: v for x, v in JH2[col][cl].items() if x not in JH[col][cl]})
        for wn, col in WORLDS:
            for w in MOD:
                a = np.array([J[col][cl][X[w]] for cl in cells]) + cost(X[w]); ST[(wn, w)].append(np.c_[a.mean(1), np.quantile(a, .95, axis=1)])
        for w in MOD:
            a = np.array([JH["JU0.75"][(ga, 0.0)][X[w]] for ga in GH]) + cost(X[w]); H[w].append(np.c_[a.mean(1), np.quantile(a, .95, axis=1)])
ST = {k: np.array(v) for k, v in ST.items()}; H = {k: np.array(v) for k, v in H.items()}
NOISE = np.array(NOISE)
# 같은 x 를 다시 평가해도 값의 약 0.2% 가 달라진다 (12-19 확인: 26 인스턴스 54 만 값 중 1,040 개가 1e-3 넘게, 최대 250). 그 크기를 N 의 95% 분위 개선 (%) 으로 적어 둔다.
print("새 평가 인스턴스 %d, N 다시 평가 %d 칸, 값 최대 차이 %.1f. N 의 95%% 분위 (ρ 0.75) 기존 대비 차이 (%%): 평균 %.3f, 절댓값 최대 %.3f, 0.01%% 넘는 칸 %.1f%%"
      % (nnew, nchk, maxdev, NOISE.mean(), np.abs(NOISE).max(), 100 * (np.abs(NOISE) > 0.01).mean()))
def imp(wn, w, j=1): A, B = ST[(wn, "N")][:, :, j], ST[(wn, w)][:, :, j]; return 100 * (A - B) / np.abs(A)
def himp(w, j=1): A, B = H["N"][:, :, j], H[w][:, :, j]; return 100 * (A - B) / np.abs(A)
cells = sorted({k for k in TV}); iz0 = {ga: cells.index((ga, 0.0)) for ga in GA}
print("\n그림 fig:value 의 입지 점 (r 0.2, ρ 0.75, ζ 0): 95% 분위 / 평균 개선 (%), 150 인스턴스 평균")
print("   %-10s" % "α0" + "".join("%15g" % a for a in GH + GA))
print("   %-10s" % "TV" + "".join("%15.3f" % np.mean(TVH[a]) for a in GH) + "".join("%15.3f" % np.mean(TV[(a, 0.0)]) for a in GA))
for w in MOD[1:]:
    q = [himp(w)[:, k].mean() for k in range(2)] + [imp("rho 0.75", w)[:, iz0[a]].mean() for a in GA]
    m = [himp(w, 0)[:, k].mean() for k in range(2)] + [imp("rho 0.75", w, 0)[:, iz0[a]].mean() for a in GA]
    print("   %-10s" % w + "".join("%8.2f/%6.2f" % (a, b) for a, b in zip(q, m)))
print("\n30 칸 (α0 ≤ 10, ζ 다섯) 평균 95% 분위 / 평균 개선 (%) 과 Nominal 대비 이김/같음/짐 (95% 분위, 인스턴스 × 칸)")
for wn, _ in WORLDS:
    for w in MOD[1:]:
        d = ST[(wn, w)][:, :, 1] - ST[(wn, "N")][:, :, 1]
        print("   %-9s %-7s %6.2f / %6.2f   %3.0f/%3.0f/%3.0f" % (wn, w, imp(wn, w).mean(), imp(wn, w, 0).mean(), 100 * (d < -1e-6).mean(), 100 * (abs(d) <= 1e-6).mean(), 100 * (d > 1e-6).mean()))
for a, b in (("C0.2", "D0.2"), ("C0.2x", "D0.2"), ("C0.2x", "C0.2"), ("B0.2x", "B0.2")):
    d = ST[("rho 0.75", a)][:, :, 1] - ST[("rho 0.75", b)][:, :, 1]
    print("   ρ 0.75 95%% 분위 %s vs %s: 나음 %.0f%%, 같음 %.0f%%,나쁨 %.0f%%" % (a, b, 100 * (d < -1e-6).mean(), 100 * (abs(d) <= 1e-6).mean(), 100 * (d > 1e-6).mean()))
