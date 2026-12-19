# -*- coding: utf-8 -*-
# lvk_agg.py (2026-12-19, 원고 experiment_todo_2026-12-19.md 의 E1 "누가 진짜 분포를 더 잘 아는가"): zsK.jl 평가 (geo/zsk) 를 모은다.
#   칸 = (α₀, belief). belief 는 "hat" (p̃ = p̂), n_F (π 에서 뽑은 n_F 개 표본의 경험분포), "true" (p̃ = π). κ = n_F / (10 α₀), hat 은 κ = 0, true 는 κ = ∞.
#   칸마다 test pair 100 개의 비용 (점포비 + CVaR_π) 의 95% 분위·평균 → Nominal 대비 개선 (%) = 100 (m_N − m) / |m_N|.
#   (1) α₀ × belief 표 (모형별 95% 분위 개선), (2) κ 구간별 (log10 κ 를 0.5 단위로 반올림) 모형 평균과 쌍 차이의 instance 단위 paired bootstrap 95% 구간,
#   (3) 초안 그림 docs/figs/nz_location_takeorpay/e1_kappa_draft.png (가로 log10 κ, 세로 95% 분위 개선, 모형마다 선).
#   결정은 r 0.3 가치 실험 서버 판 (국소 탐색). B·C 는 정확 재풀이가 끝나면 바뀐 x 만 다시 평가해 바꿀 수 있다.
import csv, collections, math, sys, numpy as np
GEO = "C:/Users/user/robust_bilevel_network_games/true_dro/factor_5/logs/locval/geo/zsk/"; FIG = "C:/Users/user/robust_bilevel_network_games/docs/figs/nz_location_takeorpay/"
MODS = (("Data-DR", "D0.3"), ("Belief-DR", "B0.3e"), ("Coupled-DR", "C0.3e"), ("Product-DR", "Cd0.6e"), ("gamma 0", "Cd0.0e"))
RNG = np.random.default_rng(20261219); NB = 10000
def par(x): pr = [p.split(":") for p in x.strip("{}").split(";") if p]; return [int(a) for a, _ in pr], [float(b) for _, b in pr]
ST = collections.defaultdict(list); A0, BEL = None, None
for g in range(1, 16):
    for s in range(1, 11):
        dec = {r["who"]: r["x"] for r in csv.DictReader(open(GEO + "dec_g%d_s%d.csv" % (g, s), encoding="utf-8")) if r["scen"] == "2"}
        cost = lambda x: 150.0 * len(par(x)[0]) + 2.0 * sum(par(x)[1])
        V = collections.defaultdict(dict)
        for r in csv.DictReader(open(GEO + "keval_g%d_s%d.csv" % (g, s), encoding="utf-8")): V[(float(r["a0"]), r["bel"], r["x"])][int(r["m"])] = float(r["J"])
        if A0 is None:
            A0 = sorted({k[0] for k in V}); BEL = ["hat"] + sorted({k[1] for k in V} - {"hat", "true"}, key=int) + ["true"]
        for w in ("N",) + tuple(m for _, m in MODS):
            x = dec[w]; a = np.array([[V[(a0, b, x)][m] for m in range(1, 101)] for a0 in A0 for b in BEL]) + cost(x)
            ST[w].append(np.c_[a.mean(1), np.quantile(a, .95, axis=1)])
ST = {k: np.array(v) for k, v in ST.items()}; NI = len(ST["N"]); assert NI == 150, NI
cells = [(a0, b) for a0 in A0 for b in BEL]
def kappa(a0, b): return 0.0 if b == "hat" else math.inf if b == "true" else int(b) / (10 * a0)
def imp(w, j=1): A, B = ST["N"][:, :, j], ST[w][:, :, j]; return 100 * (A - B) / np.abs(A)
def boot(d): idx = RNG.integers(0, len(d), size=(NB, len(d))); m = d[idx].mean(1); return d.mean(), np.quantile(m, .025), np.quantile(m, .975)
print("(1) 95%% 분위 개선 (%%), 150 인스턴스 평균. 행 α₀, 열 belief (κ = n_F / 10α₀)")
for name, w in MODS:
    print("  %s" % name); print("    %-6s" % "α₀" + "".join("%8s" % b for b in BEL))
    I = imp(w)
    for i, a0 in enumerate(A0): print("    %-6g" % a0 + "".join("%8.2f" % I[:, cells.index((a0, b))].mean() for b in BEL))
def kbin(k): return -math.inf if k == 0 else math.inf if k == math.inf else round(2 * math.log10(k)) / 2
BINS = sorted({kbin(kappa(*c)) for c in cells})
def lab(bn): return "p̃=p̂" if bn == -math.inf else "p̃=π" if bn == math.inf else "%+.1f" % bn
print("\n(2) κ 구간별 (log10 κ 를 0.5 단위로). 칸 수, 모형별 95%% 분위 개선 평균 / 평균 개선 평균")
print("    %-8s %4s" % ("log10κ", "칸") + "".join("%20s" % n for n, _ in MODS))
for bn in BINS:
    ix = [i for i, c in enumerate(cells) if kbin(kappa(*c)) == bn]
    print("    %-8s %4d" % (lab(bn), len(ix)) + "".join("%11.2f /%6.2f" % (imp(w)[:, ix].mean(), imp(w, 0)[:, ix].mean()) for _, w in MODS))
print("\n    쌍 차이 (95% 분위 / 평균, instance 단위 paired bootstrap 95% 구간)")
for a, b in (("C0.3e", "Cd0.6e"), ("C0.3e", "D0.3"), ("C0.3e", "B0.3e"), ("C0.3e", "Cd0.0e")):
    print("    Coupled − %s" % dict((m, n) for n, m in MODS)[b])
    for bn in BINS:
        ix = [i for i, c in enumerate(cells) if kbin(kappa(*c)) == bn]
        dq = (imp(a)[:, ix] - imp(b)[:, ix]).mean(1); dm = (imp(a, 0)[:, ix] - imp(b, 0)[:, ix]).mean(1)
        print("      %-8s q95 %6.2f [%6.2f, %6.2f]   평균 %6.2f [%6.2f, %6.2f]" % ((lab(bn),) + boot(dq) + boot(dm)))
if "--fig" in sys.argv:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fin = [bn for bn in BINS if math.isfinite(bn)]; xs = [fin[0] - 0.75] + fin + [fin[-1] + 0.75]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    # 색: dataviz 기본 범주 팔레트 1~5 번을 고정 순서로, 표지 모양을 함께 (색만으로 구분하지 않음)
    for (name, w), mk, col in zip(MODS, ("s", "^", "o", "D", "v"), ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")):
        ys = [imp(w)[:, [i for i, c in enumerate(cells) if kbin(kappa(*c)) == bn]].mean() for bn in BINS]
        # 양 끝 (p̃ = p̂, p̃ = π) 은 κ 축 위의 점이 아니므로 선으로 잇지 않고 표지만 찍는다
        ax.plot(xs[1:-1], ys[1:-1], marker=mk, ms=5, lw=1.5, color=col, label=name.replace("gamma 0", "$\\gamma=0$"))
        ax.plot([xs[0], xs[-1]], [ys[0], ys[-1]], ls="none", marker=mk, ms=5, color=col)
    ax.axhline(0, color="#999999", lw=0.8); ax.axvline(0, color="#bbbbbb", lw=0.6, ls=":")
    for xv in (xs[0] + 0.375, xs[-1] - 0.375): ax.axvline(xv, color="#dddddd", lw=0.6)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.tick_params(colors="#666666"); ax.grid(axis="y", color="#eeeeee", lw=0.6)
    ax.set_xticks(xs); ax.set_xticklabels(["$\\tilde p=\\hat p$"] + ["%g" % v for v in fin] + ["$\\tilde p=\\pi$"], fontsize=8)
    ax.set_xlabel("$\\log_{10}\\kappa$ (follower sample size / leader sample size)"); ax.set_ylabel("Improvement of 95% quantile (%)")
    ax.legend(fontsize=8, frameon=False, ncol=3); fig.tight_layout(); fig.savefig(FIG + "e1_kappa_draft.png", dpi=200); print("\n그림 " + FIG + "e1_kappa_draft.png")
