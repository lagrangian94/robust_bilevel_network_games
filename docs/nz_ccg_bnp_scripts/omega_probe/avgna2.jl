# (머리 두 줄은 ws_zs.jl 에서 가져옴)
root = "C:/Users/user/robust_bilevel_network_games"
using JuMP, Gurobi, Printf, LinearAlgebra, Random, Statistics
import MathOptInterface as MOI
include(joinpath(root, "nonzero_sum", "loc_tkp.jl")); include(joinpath(root, "nonzero_sum", "nz_omega.jl"))
include(joinpath(root, "nonzero_sum", "nz_benders.jl"))
envf(k, d) = get(ENV, k, d)
NET = "grid5x5"; ZSEED = 42; ZGAMMA = 3; ZEPS = 0.3; ZBETA = 0.4; ZDELTA = 0.1
include(joinpath(root, "docs", "nz_ccg_bnp_scripts", "omega_probe", "zs_inst_part.jl"))
const GENV = Gurobi.Env()
lbv(v) = has_lower_bound(v) ? lower_bound(v) : 0.0
function mc!(m, z, a, b)
    aL, aU, bL, bU = lbv(a), upper_bound(a), lbv(b), upper_bound(b)
    @constraint(m, z >= aL * b + bL * a - aL * bL); @constraint(m, z >= aU * b + bU * a - aU * bU)
    @constraint(m, z <= aU * b + bL * a - aU * bL); @constraint(m, z <= aL * b + bU * a - aL * bU)
end
# 2026-12-16 (사용자 "확인 계산 먼저"): 평균 비예측성 LP 가 Gurobi 루트를 재현하는지, Sioux 의 남은 간격이 어느 복사본에서 오는지.
#   세 LP (ζW = h·ϖ 곱은 셋 모두 McCormick 네 행, mode = :relax 의 WD·Wcap 행 그대로):
#     A = ζL·ζF McCormick 네 행 + 항등식 Σ_s ζ_s = h          (ws_rlt.jl 과 같음)
#     B = ζL·ζF perspective 두 행 (0 ≤ ζ_s ≤ hᵁ ν_s) + 항등식     (A 에서 McCormick 의 h 쪽 두 행을 뺌)
#     C = B + 시나리오별 예산 행 W ζ_s ≤ w ν_s                     (= 복사본 h_s ∈ H, 평균 비예측성 LP)
#   퍼짐: 열린 좌표마다 Σ_s |ζ_is − h_i ν_s| / hᵁ_i (= Σ_s ν_s |h_is − h_i| / hᵁ_i), 리더 (ν = r) 와 팔로워 (p̃ = d) 따로. 평균·최대.
lbv(v) = has_lower_bound(v) ? lower_bound(v) : 0.0
function mc!(m, z, a, b)
    aL, aU, bL, bU = lbv(a), upper_bound(a), lbv(b), upper_bound(b)
    @constraint(m, z >= aL * b + bL * a - aL * bL); @constraint(m, z >= aU * b + bU * a - aU * bU)
    @constraint(m, z <= aU * b + bL * a - aU * bL); @constraint(m, z <= aL * b + bU * a - aL * bU)
end
function relax_line(tag, kind, nd, xb)
    hUp, _ = nz_presolve_hU(nd, xb); ndg = nz_with_hU(nd, hUp)
    grbo() = (o = Gurobi.Optimizer(GENV); MOI.set(o, MOI.RawOptimizerAttribute("Threads"), 1); o)
    O = build_nz_omega(ndg; optimizer=grbo, mode=:relax); m = O.model; v = O.v
    α, r, d, ϖ, ζL, ζF, ζW, Hr = v[:α], v[:r], v[:d], v[:ϖ], v[:ζL], v[:ζF], v[:ζW], v[:Hr]
    nh, S, nW = nz_nh(ndg), ndg.S, size(ndg.W, 1)
    all(lbv(α[i]) == 0.0 for i in 1:nh) || error("α 하한이 0 이 아님 (perspective 식은 l = 0 가정)")
    for i in 1:nh, s in 1:S
        if kind == :A
            mc!(m, ζL[i, s], α[i], r[s]); mc!(m, ζF[i, s], α[i], d[s])
        else
            @constraint(m, ζL[i, s] <= ndg.hU[i] * r[s]); @constraint(m, ζF[i, s] <= ndg.hU[i] * d[s])
        end
    end
    for i in 1:nh; @constraint(m, sum(ζL[i, s] for s in 1:S) == α[i]); @constraint(m, sum(ζF[i, s] for s in 1:S) == α[i]); end
    if kind == :C
        for l in 1:nW, s in 1:S
            @constraint(m, sum(ndg.W[l, i] * ζL[i, s] for i in 1:nh if ndg.W[l, i] != 0) <= ndg.wvec[l] * r[s])
            @constraint(m, sum(ndg.W[l, i] * ζF[i, s] for i in 1:nh if ndg.W[l, i] != 0) <= ndg.wvec[l] * d[s])
        end
    end
    for (jj, k) in enumerate(Hr), s in 1:S; mc!(m, ζW[jj, s], α[ndg.hrow[k]], ϖ[k, s]); end
    nz_set_objective!(O, ndg, xb); optimize!(m)
    termination_status(m) == MOI.OPTIMAL || error("$tag $kind: LP 상태 $(termination_status(m))")
    op = findall(hUp .> 0); rv = value.(r); dv = value.(d); av = value.(α)
    dL = [sum(abs(value(ζL[i, s]) - av[i] * rv[s]) for s in 1:S) / hUp[i] for i in op]
    dF = [sum(abs(value(ζF[i, s]) - av[i] * dv[s]) for s in 1:S) / hUp[i] for i in op]
    return rv, dv, objective_value(m)
    @printf("%-20s %s  상한 %12.4f | 퍼짐 리더 평균 %.3f 최대 %.3f | 팔로워 평균 %.3f 최대 %.3f  (열린 %d, W 행 %d)\n",
            tag, kind, objective_value(m), mean(dL), maximum(dL), mean(dF), maximum(dF), length(op), nW); flush(stdout)
end
zx(nd, idx) = (z = zeros(nd.nx); z[idx] .= 1.0; z)
cases = Any[]
for (net, sd, xs) in (("grid5x5", 42, [25, 28, 33]), ("sioux_falls", 3, [51, 52, 73]))
    global NET = net; global ZSEED = sd
    nd, _ = zs_instance(10, 1e4); push!(cases, ("zs $(net) s$(sd)", nd, zx(nd, xs)))
end
for (g, pairs) in ((10, ((4, 200.0), (13, 300.0))), (6, ((6, 300.0), (10, 200.0), (15, 300.0))))
    nd = make_loc_tkp(; g=g, S=10, seed=1, eps_hat=0.2, eps_tilde=0.2, delta=0.2 / 3, beta=0.4, lambdaU=1e4, NB=3)
    K = nd.meta[:K]; nA = nd.meta[:nA]; tiers = nd.meta[:tiers]
    xb = zeros(nd.nx); for (i, b) in pairs; xb[(i - nA - 1) * K + findfirst(==(b), tiers)] = 1.0; end
    push!(cases, ("loc g$(g) 원래", nd, xb)); push!(cases, ("loc g$(g) θ=0", nz_with_bounds(nd; thetaU=0.0), xb))
end
# 2026-12-16 추가: 완화 해 (A·C) 의 belief (r̂, d̂) 를 고정하고 ζL = h r̂, ζF = h d̂ 를 정확히 걸어 비예측성만 되돌린 LP.
#   ζW (= h·ϖ) 는 그대로 McCormick. θ = 0 (zero-sum, 입지 θ=0) 이면 ζW 가 목적에 없어 이 값은 그 belief 에서의 정확한 값이고 V 이하다.
#   따라서 "완화 상한 − 이 값" 이 그 belief 에서 비예측성 완화가 만든 몫이다.
function na_value(nd, xb, rv, dv)
    hUp, _ = nz_presolve_hU(nd, xb); ndg = nz_with_hU(nd, hUp)
    grbo() = (o = Gurobi.Optimizer(GENV); MOI.set(o, MOI.RawOptimizerAttribute("Threads"), 1); o)
    O = build_nz_omega(ndg; optimizer=grbo, mode=:relax); m = O.model; v = O.v
    α, r, d, ϖ, ζL, ζF, ζW, Hr = v[:α], v[:r], v[:d], v[:ϖ], v[:ζL], v[:ζF], v[:ζW], v[:Hr]
    nh, S = nz_nh(ndg), ndg.S
    for s in 1:S
        fix(r[s], clamp(rv[s], lbv(r[s]), upper_bound(r[s])); force=true); fix(d[s], clamp(dv[s], lbv(d[s]), upper_bound(d[s])); force=true)
    end
    for i in 1:nh, s in 1:S
        @constraint(m, ζL[i, s] == α[i] * fix_value(r[s])); @constraint(m, ζF[i, s] == α[i] * fix_value(d[s]))
    end
    for (jj, k) in enumerate(Hr), s in 1:S; mc!(m, ζW[jj, s], α[ndg.hrow[k]], ϖ[k, s]); end
    nz_set_objective!(O, ndg, xb); optimize!(m)
    st = termination_status(m)
    return st == MOI.OPTIMAL ? objective_value(m) : (println("  NA LP 상태 $st"); NaN)
end
for (tag, nd, xb) in cases, kind in (:A, :C)
    rv, dv, ub = relax_line(tag, kind, nd, xb)
    na = na_value(nd, xb, rv, dv)
    @printf("    → %s 의 belief 고정 + 비예측성: %12.4f  (완화 상한과의 차 %.4f)\n", kind, na, ub - na); flush(stdout)
end
println("AVGNA2 DONE")
