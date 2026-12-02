# 상자 파일럿 (2026-11-08): 저장소 nz_omega.jl·nz_exact_eval.jl 의 사본에 시나리오별 상자를 넣는다. 저장소는 안 고침. 패턴이 안 맞으면 멈춤.
#   상자는 nd.meta[:box] = (al, au, dl, du) (진짜 a·belief d 의 시나리오별 하한·상한). 없으면 원본과 같음.
import os
REPO = "C:/Users/user/robust_bilevel_network_games/docs/nz_location_takeorpay_scripts/recover/snap_0fa4808"
OUT = os.path.dirname(os.path.abspath(__file__))
def patch(src, dst, R, head):
    t = open(os.path.join(REPO, src), encoding="utf-8").read()
    for a, b in R:
        assert t.count(a) == 1, f"{src}: 패턴 {t.count(a)} 번: {a[:70]}"
        t = t.replace(a, b)
    open(os.path.join(OUT, dst), "w", encoding="utf-8", newline="\n").write(head + t)
    print("ok", src, "->", dst)
H = "# 상자 파일럿 사본 (scratchpad, 2026-11-08): 저장소 nonzero_sum/{} 에 시나리오별 상자 nd.meta[:box] 만 더함 (mk_box_copies.py).\n"
patch("nz_omega.jl", "nz_omega_box.jl", [
    ("    rmax = amax ./ (1 - β)\n",
     "    if haskey(nd.meta, :box)       # 상자 사본: TV 범위와 시나리오별 상자의 교집합 (a·d 범위 → rmax·ζ·cpl·RLT bound-factor 가 따라옴)\n"
     "        bx = nd.meta[:box]\n"
     "        amin = max.(amin, bx.al); amax = min.(amax, bx.au); dmin = max.(dmin, bx.dl); dmax = min.(dmax, bx.du)\n"
     "        all(amin .<= q .+ 1e-12) && all(q .<= amax .+ 1e-12) && all(dmin .<= q .+ 1e-12) && all(q .<= dmax .+ 1e-12) || error(\"상자가 q̂ 를 담지 않음\")\n"
     "    end\n"
     "    rmax = amax ./ (1 - β)\n"),
    ("    ta = ratio(sum(abs.(a .- q)), nd.eps_hat); td = ratio(sum(abs.(d .- q)), nd.eps_tilde)\n",
     "    ta = ratio(sum(abs.(a .- q)), nd.eps_hat); td = ratio(sum(abs.(d .- q)), nd.eps_tilde)\n"
     "    if haskey(nd.meta, :box)       # 상자 사본: q̂ 쪽 축소 비율에 상자 비율도 (상자는 볼록이고 q̂ 를 담음)\n"
     "        bx = nd.meta[:box]\n"
     "        bratio(y, lo, hi) = minimum([y[s] > hi[s] ? (hi[s] - q[s]) / (y[s] - q[s]) : y[s] < lo[s] ? (q[s] - lo[s]) / (q[s] - y[s]) : 1.0 for s in eachindex(y)])\n"
     "        ta = min(ta, bratio(a, bx.al, bx.au)); td = min(td, bratio(d, bx.dl, bx.du))\n"
     "    end\n"),
], H.format("nz_omega.jl"))
patch("nz_exact_eval.jl", "nz_exact_eval_box.jl", [
    ("    if nz_coupled(nd)\n",
     "    if haskey(nd.meta, :box)       # 상자 사본\n"
     "        bx = nd.meta[:box]\n"
     "        @constraint(M, [s = 1:S], bx.al[s] <= a[s] <= bx.au[s]); @constraint(M, [s = 1:S], bx.dl[s] <= d[s] <= bx.du[s])\n"
     "    end\n"
     "    if nz_coupled(nd)\n"),
], H.format("nz_exact_eval.jl"))
