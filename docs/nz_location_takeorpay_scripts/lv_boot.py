# -*- coding: utf-8 -*-
# lv_boot.py (2026-12-19, 원고 experiment_todo_2026-12-19.md 의 A2, 사용자 "나머지 실험도 돌려봐"): 입지 가치 결과의 신뢰구간.
#   instance 단위 paired bootstrap: 인스턴스 150 개를 복원 추출 (B = 10,000) 해 두 모형의 개선 (%) 차이 평균의 95% 백분위 구간.
#   개선은 agg_lv.py 와 같음: 칸마다 100 (m_N - m) / |m_N|, m = 95% 분위 또는 평균 (점포비 + CVaR). 한 인스턴스의 값은 칸 평균.
#   대상: (1) tab:world 입지 (r 0.3, 세계 ρ 1·0.75·0, 30 칸), (2) 보충자료 tab:loc-coupling (r 0.3, γ 0·r/3·2r), (3) fig:value 입지 점 (r 0.2, ρ 0.75, ζ 0).
#   결정: 기본은 가치 실험 서버 판 (국소 탐색). --exact 면 r 0.2 의 B·C 를 정확 재풀이 결정으로 (lvx_agg.py 와 같은 방식, geo/zsfin_x·zsfin_hx).
import csv, collections, os, sys, numpy as np
GEO = "C:/Users/user/robust_bilevel_network_games/true_dro/factor_5/logs/locval/geo/"; EXD = "C:/Users/user/robust_bilevel_network_games/output/loc_value_exact/"
EXACT = "--exact" in sys.argv; RNG = np.random.default_rng(20261219); NB = 10000
GA = (10.0, 3.0, 1.0, 0.5, 0.3, 0.1); GH = (100.0, 30.0); COLS = ("JU1.0", "JU0.75", "JU0.0")
MODS = ("N", "D0.2", "B0.2e", "C0.2e", "D0.3", "B0.3e", "C0.3e", "Cd0.0e", "Cd0.6e")
def par(x): pr = [p.split(":") for p in x.strip("{}").split(";") if p]; return [int(a) for a, _ in pr], [float(b) for _, b in pr]
def rows(f): return list(csv.DictReader(open(f, encoding="utf-8")))
def evals(f, cols):
    rd = csv.reader(open(f, encoding="utf-8")); hd = next(rd); V = collections.defaultdict(list)
    for r in rd:
        for c in cols: V[(c, float(r[1]), float(r[2]), r[4])].append(float(r[hd.index(c)]))
    return V
EX = collections.defaultdict(dict)
if EXACT:
    for r in rows(EXD + "exact_r0.2.csv"): EX[(int(r["g"]), int(r["s"]))][r["model"] + "e"] = r["x"]
Q = collections.defaultdict(list)    # (kind, col, model) -> per instance array [cells, 2] (mean, q95)
for g in range(1, 16):
    for s in range(1, 11):
        dec = {r["who"]: r for r in rows(GEO + "zsfin/dec_g%d_s%d.csv" % (g, s)) if r["scen"] == "2"}
        q0, c = float(dec["N"]["q0"]), float(dec["N"]["c"]); cost = lambda x: q0 * len(par(x)[0]) + c * sum(par(x)[1])
        V = evals(GEO + "zsfin/eval_g%d_s%d.csv" % (g, s), COLS); VH = evals(GEO + "zsfin_h/eval_g%d_s%d.csv" % (g, s), ("JU0.75",))
        if EXACT and os.path.exists(GEO + "zsfin_x/eval_g%d_s%d.csv" % (g, s)):
            for k, v in evals(GEO + "zsfin_x/eval_g%d_s%d.csv" % (g, s), COLS).items(): V.setdefault(k, v)
            for k, v in evals(GEO + "zsfin_hx/eval_g%d_s%d.csv" % (g, s), ("JU0.75",)).items(): VH.setdefault(k, v)
        cells = sorted({(k[1], k[2]) for k in V if k[0] == "JU0.75"}); assert len(cells) == 30
        X = {w: EX[(g, s)].get(w, dec[w]["x"]) for w in MODS}
        for col in COLS:
            for w in MODS:
                a = np.array([V[(col,) + cl + (X[w],)] for cl in cells]) + cost(X[w]); assert a.shape == (30, 100)
                Q[("all", col, w)].append(np.c_[a.mean(1), np.quantile(a, .95, axis=1)])
        for w in MODS:     # fig:value 의 점: α0 100·30 (zsfin_h) + α0 ≤ 10 의 ζ 0
            a = np.array([VH[("JU0.75", ga, 0.0, X[w])] for ga in GH] + [V[("JU0.75", ga, 0.0, X[w])] for ga in GA]) + cost(X[w])
            Q[("fig", "JU0.75", w)].append(np.c_[a.mean(1), np.quantile(a, .95, axis=1)])
Q = {k: np.array(v) for k, v in Q.items()}
def imp(kind, col, w, j): A, B = Q[(kind, col, "N")][:, :, j], Q[(kind, col, w)][:, :, j]; return 100 * (A - B) / np.abs(A)   # [instance, cell]
def boot(d):
    "d: 인스턴스별 값 (길이 150). 평균과 paired bootstrap 95% 구간"
    idx = RNG.integers(0, len(d), size=(NB, len(d))); m = d[idx].mean(1); return d.mean(), np.quantile(m, .025), np.quantile(m, .975)
def fmt(t): return "%6.2f [%6.2f, %6.2f]" % t
print("결정: %s. 인스턴스 150, B = %d, 95%% 백분위 구간\n" % ("r 0.2 의 B·C 는 정확 재풀이" if EXACT else "가치 실험 (국소 탐색)", NB))
print("(1) tab:world 입지 (r 0.3, 30 칸 평균): 95% 분위 개선 (%) 차이 / 평균 개선 차이")
for col in COLS:
    for a, b in (("C0.3e", "Cd0.6e"), ("C0.3e", "D0.3"), ("C0.3e", "B0.3e")):
        print("   %-7s %-6s - %-7s  q95 %s   평균 %s" % (col, a, b, fmt(boot((imp("all", col, a, 1) - imp("all", col, b, 1)).mean(1))), fmt(boot((imp("all", col, a, 0) - imp("all", col, b, 0)).mean(1)))))
print("\n(2) tab:loc-coupling (r 0.3, γ 0 = Cd0.0e, r/3 = C0.3e, 2r = Cd0.6e): 각 모형의 Nominal 대비 개선과 쌍별 차이")
for col in COLS:
    for w in ("Cd0.0e", "C0.3e", "Cd0.6e"):
        print("   %-7s %-7s q95 %s   평균 %s" % (col, w, fmt(boot(imp("all", col, w, 1).mean(1))), fmt(boot(imp("all", col, w, 0).mean(1)))))
    for a, b in (("C0.3e", "Cd0.0e"), ("C0.3e", "Cd0.6e")):
        print("   %-7s %-6s - %-7s  q95 %s   평균 %s" % (col, a, b, fmt(boot((imp("all", col, a, 1) - imp("all", col, b, 1)).mean(1))), fmt(boot((imp("all", col, a, 0) - imp("all", col, b, 0)).mean(1)))))
print("\n(3) fig:value 입지 (r 0.2, ρ 0.75, ζ 0): 95% 분위 개선 (%) 과 구간, α0 = 100, 30, 10, 3, 1, 0.5, 0.3, 0.1")
for w in ("D0.2", "B0.2e", "C0.2e"):
    I = imp("fig", "JU0.75", w, 1); print("   %-6s " % w + "  ".join(fmt(boot(I[:, k])) for k in range(I.shape[1])))
I = imp("fig", "JU0.75", "C0.2e", 1) - imp("fig", "JU0.75", "D0.2", 1); print("   C - D  " + "  ".join(fmt(boot(I[:, k])) for k in range(I.shape[1])))
