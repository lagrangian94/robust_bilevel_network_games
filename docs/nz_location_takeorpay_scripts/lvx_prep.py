# -*- coding: utf-8 -*-
# lvx_prep.py (2026-12-19, 사용자 "r 0.2 지금 평가"): 입지 가치 실험의 r 0.2 Coupled-DR·Belief-DR 결정을 정확 재풀이 결정 (ccgbp.jl, output/loc_value_exact) 으로
#   바꿔 평가하기 위한 입력. 정확 판 로그의 x 는 노드 번호라 가치 실험 라벨은 거점 번호 − 2 (A 점포 두 곳이 앞에 있음).
#   1) 정확 결정 표 output/loc_value_exact/exact_r0.2.csv (g, s, model, status, x, LB, UB, 가치 실험 결정, 같은지)
#   2) 정확 결정이 기존 평가 (geo/zsfin, geo/zsfin_h 의 eval csv, 결정 x 별) 에 이미 있으면 다시 평가할 필요 없음. 없는 인스턴스만
#      평가 입력 geo/dw/sel_lvx02_g<g>_s<s>.csv 를 만든다 (있으면 멈춤. 12-19 처음 판이 기존 sel_dwps3x 26 개를 덮어써 서버 원본으로 되돌렸음): N 은 sel_dwps3g 의 두 점포비 시나리오 그대로 (zsW 가 N 을 요구, 기존 값과 맞대는 확인용),
#      C0.2x·B0.2x 는 점포비 시나리오 2 (q0 150, c 2, 정확 판과 같은 점포비) 의 정확 결정.
import csv, re, os, sys
P = "C:/Users/user/robust_bilevel_network_games/"; X = P + "output/loc_value_exact/"; GEO = P + "true_dro/factor_5/logs/locval/geo/"
def result(t):
    for f in (X + t, X + "srv/" + t):
        if os.path.exists(f):
            L = [l for l in open(f, encoding="utf-8", errors="replace") if l.startswith("RESULT")]
            if L: return L[-1]
    sys.exit("RESULT 없음: " + t)
def relabel(x): return "{" + ";".join("%d:%s" % (int(a) - 2, b) for a, b in (p.split(":") for p in x.split(";"))) + "}"
def evx(folder, g, s):
    return {r[4] for r in csv.reader(open(GEO + folder + "/eval_g%d_s%d.csv" % (g, s), encoding="utf-8"))}
rows, need = [], []
for s in range(1, 11):
    for g in range(1, 16):
        have = evx("zsfin", g, s) & evx("zsfin_h", g, s); new = {}
        for m, M in (("coupled", "C"), ("belief", "B")):
            L = result("loc_g%d_s%d_r0.2_%s_abb.log" % (g, s, m))
            st = re.search(r"status=(\w+)", L).group(1); x = relabel(re.search(r"x=\{([^}]*)\}", L).group(1))
            lb, ub = re.search(r"LB=(\S+) UB=(\S+)", L).groups()
            loc = list(csv.reader(open(GEO + "dw/sele_dwps3_%s0.2_g%d_s%d.csv" % (M, g, s), encoding="utf-8")))[-1][4]
            rows.append([g, s, M + "0.2", st, x, lb, ub, loc, int(x == loc), int(x in have)])
            if x not in have: new[M + "0.2x"] = x
        if new:
            need.append((g, s))
            N = [r for r in csv.reader(open(GEO + "dw/sel_dwps3g_g%d_s%d.csv" % (g, s), encoding="utf-8")) if r[3] == "N"]
            assert len(N) == 2, (g, s, N)
            fo = GEO + "dw/sel_lvx02_g%d_s%d.csv" % (g, s)
            os.path.exists(fo) and sys.exit("이미 있음 (덮어쓰지 않음): " + fo)
            with open(fo, "w", encoding="utf-8", newline="") as io:
                w = csv.writer(io); w.writerow(["scen", "q0", "c", "model", "x"]); w.writerows(N)
                for k, x in sorted(new.items()): w.writerow(["2", "150.0", "2.0", k, x])
with open(X + "exact_r0.2.csv", "w", encoding="utf-8", newline="") as io:
    w = csv.writer(io); w.writerow(["g", "s", "model", "status", "x", "LB", "UB", "x_local", "same", "evaluated"]); w.writerows(rows)
for M in ("C0.2", "B0.2"):
    R = [r for r in rows if r[2] == M]
    print("%s: 같은 결정 %d, 다른 결정 %d (그중 기존 평가에 이미 있는 x %d), Optimal %d" % (M, sum(r[8] for r in R), sum(1 - r[8] for r in R),
          sum(1 for r in R if not r[8] and r[9]), sum(r[3] == "Optimal" for r in R)))
print("새로 평가할 인스턴스 %d 개: %s" % (len(need), " ".join("%d_%d" % gs for gs in need)))
