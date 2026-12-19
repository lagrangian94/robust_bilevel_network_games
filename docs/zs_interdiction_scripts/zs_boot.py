# -*- coding: utf-8 -*-
# zs_boot.py (2026-12-19, 원고 experiment_todo_2026-12-19.md 의 A2 네트워크 쪽, 사용자 "나머지 실험도 돌려봐"): zero-sum 망 차단 가치 결과의 신뢰구간.
#   자료·척도는 zs_imp3.py (설정 main3, 50 인스턴스, 30 칸 × 100 쌍) 와 같음: I = 100 (m_N − m) / |m_N|, m = 95% 분위 또는 평균.
#   instance 단위 paired bootstrap (50 개 복원 추출, B = 10,000) 95% 백분위 구간.
#   (1) tab:world 네트워크 블록 (r 0.3): 모형별 개선과 Coupled − Data, Coupled − Belief, Coupled − Product (Cd0.6) 차이, 세계 여섯.
#   (2) fig:value 네트워크 점 (r 0.2, ρ 0.75, ζ 0, γ 10~0.1): 모형별 개선과 Coupled − Data.
import csv, collections, numpy as np
B = "C:/Users/user/robust_bilevel_network_games/true_dro/factor_5/logs/zsi/main3/"
NETS = ("abilene", "polska", "nobel_us", "grid5x5", "sioux_falls"); SEEDS = (42, 1, 2, 3, 4, 5, 6, 7, 8, 9)
COLS = ["JK", "JU1.0", "JU0.75", "JU0.5", "JU0.0", "JD"]; WN = ["belief only", "rho 1", "rho 0.75", "rho 0.5", "rho 0", "data only"]
GAM = (10.0, 3.0, 1.0, 0.5, 0.3, 0.1); WHO = ("N", "B0.2", "D0.2", "C0.2", "B0.3", "D0.3", "C0.3", "Cd0.6")
RNG = np.random.default_rng(20261219); NB = 10000
ST = collections.defaultdict(list)
for net in NETS:
    for s in SEEDS:
        dec = {r["who"]: r["x"] for r in csv.DictReader(open(B + "dec_%s_s%d.csv" % (net, s), encoding="utf-8"))}
        rd = csv.reader(open(B + "eval_%s_s%d.csv" % (net, s), encoding="utf-8")); hd = next(rd); ci = [hd.index(c) for c in COLS]
        J = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rd: J[(float(r[1]), float(r[2]))][r[4]].append([float(r[i]) for i in ci])
        cells = sorted(J); assert len(cells) == 30
        for w in WHO:
            a = np.array([J[c][dec[w]] for c in cells]); assert a.shape == (30, 100, len(COLS))
            ST[w].append(np.stack([a.mean(1), np.quantile(a, .95, axis=1)]))     # 2 x cells x cols
ST = {w: np.array(v) for w, v in ST.items()}; assert len(ST["N"]) == 50
def imp(w, j, col): m, mN = ST[w][:, j, :, col], ST["N"][:, j, :, col]; return 100 * (mN - m) / np.abs(mN)
def boot(d): idx = RNG.integers(0, len(d), size=(NB, len(d))); m = d[idx].mean(1); return d.mean(), np.quantile(m, .025), np.quantile(m, .975)
def fmt(t): return "%6.2f [%6.2f, %6.2f]" % t
print("main3, 인스턴스 50, B = %d, 95%% 백분위 구간. 결정이 같은 칸 수: Cd0.6 = C0.3 %d/50\n" % (NB, sum(1 for i in range(50) if np.allclose(ST["Cd0.6"][i], ST["C0.3"][i]))))
print("(1) tab:world 네트워크 (r 0.3, 30 칸 평균): 95% 분위 개선 / 평균 개선")
for k, col in enumerate(COLS):
    for w in ("B0.3", "D0.3", "C0.3", "Cd0.6"):
        print("   %-12s %-6s q95 %s   평균 %s" % (WN[k], w, fmt(boot(imp(w, 1, k).mean(1))), fmt(boot(imp(w, 0, k).mean(1)))))
    for a, b in (("C0.3", "D0.3"), ("C0.3", "B0.3"), ("C0.3", "Cd0.6")):
        print("   %-12s %s - %-5s q95 %s   평균 %s" % (WN[k], a, b, fmt(boot((imp(a, 1, k) - imp(b, 1, k)).mean(1))), fmt(boot((imp(a, 0, k) - imp(b, 0, k)).mean(1)))))
c75 = COLS.index("JU0.75"); ig = [cells.index((g, 0.0)) for g in GAM]
print("\n(2) fig:value 네트워크 (r 0.2, ρ 0.75, ζ 0): 95%% 분위 개선, γ = %s" % (GAM,))
for w in ("D0.2", "B0.2", "C0.2"):
    I = imp(w, 1, c75); print("   %-5s " % w + "  ".join(fmt(boot(I[:, i])) for i in ig))
I = imp("C0.2", 1, c75) - imp("D0.2", 1, c75); print("   C - D " + "  ".join(fmt(boot(I[:, i])) for i in ig))
