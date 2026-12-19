# -*- coding: utf-8 -*-
# agg_world_r03.py (2026-12-19, 원고 experiment_todo_2026-12-19.md 의 E2, 사용자 "나머지 실험도 돌려봐"): 원고 tab:world 의 입지 칸 (r 0.3, 세계 ρ 1·0.75·0,
#   30 칸 평균 95% 분위 개선 %) 을 기존 평가 geo/zsfin 에서 모은다. 새 실행 없음 (가치 실험 평가가 세계 U 의 ρ 1·0.75·0.5·0 을 모든 결정에 대해 이미 냄).
#   결정은 가치 실험 서버 판 (국소 탐색, dec csv). Coupled·Product 칸이 원고 값 (7.07·6.83·4.08, 6.25·6.18·4.11) 과 같은지로 집계 방식을 확인한다.
#   평균 개선과 Nominal 대비 이김/같음/짐도 함께 낸다.
import csv, collections, numpy as np
GEO = "C:/Users/user/robust_bilevel_network_games/true_dro/factor_5/logs/locval/geo/"
def par(x): pr = [p.split(":") for p in x.strip("{}").split(";") if p]; return [int(a) for a, _ in pr], [float(b) for _, b in pr]
COLS = ("JU1.0", "JU0.75", "JU0.5", "JU0.0"); MOD = (("Belief-DR", "B0.3e"), ("Data-DR", "D0.3"), ("Coupled-DR", "C0.3e"), ("Product-DR", "Cd0.6e"), ("gamma 0", "Cd0.0e"))
ST = collections.defaultdict(list)
for g in range(1, 16):
    for s in range(1, 11):
        dec = {r["who"]: r for r in csv.DictReader(open(GEO + "zsfin/dec_g%d_s%d.csv" % (g, s), encoding="utf-8")) if r["scen"] == "2"}
        q0, c = float(dec["N"]["q0"]), float(dec["N"]["c"]); cost = lambda x: q0 * len(par(x)[0]) + c * sum(par(x)[1])
        rd = csv.reader(open(GEO + "zsfin/eval_g%d_s%d.csv" % (g, s), encoding="utf-8")); hd = next(rd)
        V = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rd:
            for col in COLS: V[col][((float(r[1]), float(r[2])), r[4])].append(float(r[hd.index(col)]))
        cells = sorted({k[0] for k in V["JU0.75"]}); assert len(cells) == 30
        for col in COLS:
            for w in ("N",) + tuple(m for _, m in MOD):
                x = dec[w]["x"]; a = np.array([V[col][(cl, x)] for cl in cells]) + cost(x); assert a.shape == (30, 100)
                ST[(col, w)].append(np.c_[a.mean(1), np.quantile(a, .95, axis=1)])
ST = {k: np.array(v) for k, v in ST.items()}
def imp(col, w, j): A, B = ST[(col, "N")][:, :, j], ST[(col, w)][:, :, j]; return 100 * (A - B) / np.abs(A)
print("r 0.3, 150 인스턴스 × 30 칸, Nominal 대비 개선 (%): 95% 분위 / 평균, 95% 분위 이김/같음/짐")
print("   %-8s" % "world" + "".join("%26s" % n for n, _ in MOD))
for col in COLS:
    out = []
    for _, w in MOD:
        d = ST[(col, w)][:, :, 1] - ST[(col, "N")][:, :, 1]
        out.append("%6.2f /%6.2f %3.0f/%2.0f/%2.0f" % (imp(col, w, 1).mean(), imp(col, w, 0).mean(), 100 * (d < -1e-6).mean(), 100 * (abs(d) <= 1e-6).mean(), 100 * (d > 1e-6).mean()))
    print("   %-8s" % col + "".join("%26s" % o for o in out))
