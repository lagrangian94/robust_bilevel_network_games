# 2026-12-16: 입지 Ω 루트 간격의 원천 확인. θ = 0 으로도 루트 간격이 그대로라 (theta_lab.log), 남는 곱 α·r (ζL)·α·d (ζF) 의
#   McCormick 이 "시나리오마다 다른 약정" (wait-and-see) 을 허용하는지 본다. Ω (mode = :relax) 에 세 곱의 McCormick 행만 붙인 LP 를 풀고,
#   열린 좌표 i 마다 실효 약정 ζF[i,s]/d_s, ζL[i,s]/r_s 의 시나리오 간 범위를 찍는다. 같은 LP 에 α 를 공통으로 강제하는 대신
#   "ζF[i,s] = ᾱ_i d_s" 를 붙일 수는 없으므로 (곱), 범위만 본다. 저장소 코드는 바꾸지 않음.
root = "C:/Users/user/robust_bilevel_network_games"
using JuMP, Gurobi, Printf, LinearAlgebra, Random, Statistics
import MathOptInterface as MOI
include(joinpath(root, "nonzero_sum", "loc_tkp.jl")); include(joinpath(root, "nonzero_sum", "nz_omega.jl"))
include(joinpath(root, "nonzero_sum", "nz_benders.jl"))
const GENV = Gurobi.Env()
lbv(v) = has_lower_bound(v) ? lower_bound(v) : 0.0
ubv(v) = upper_bound(v)
function mc!(m, z, a, b)       # z = a·b 의 McCormick 네 행
    aL, aU, bL, bU = lbv(a), ubv(a), lbv(b), ubv(b)
    @constraint(m, z >= aL * b + bL * a - aL * bL); @constraint(m, z >= aU * b + bU * a - aU * bU)
    @constraint(m, z <= aU * b + bL * a - aU * bL); @constraint(m, z <= aL * b + bU * a - aL * bU)
end
function ws_line(tag, nd, xb)
    hUp, _ = nz_presolve_hU(nd, xb); ndg = nz_with_hU(nd, hUp)
    grbo() = (o = Gurobi.Optimizer(GENV); MOI.set(o, MOI.RawOptimizerAttribute("Threads"), 1); o)
    O = build_nz_omega(ndg; optimizer=grbo, mode=:relax); m = O.model; v = O.v
    α, r, d, ϖ, ζL, ζF, ζW, Hr = v[:α], v[:r], v[:d], v[:ϖ], v[:ζL], v[:ζF], v[:ζW], v[:Hr]
    nh, S = nz_nh(ndg), ndg.S
    for i in 1:nh, s in 1:S; mc!(m, ζL[i, s], α[i], r[s]); mc!(m, ζF[i, s], α[i], d[s]); end
    for (jj, k) in enumerate(Hr), s in 1:S
        has_upper_bound(ϖ[k, s]) || error("ϖ[$k,$s] 상한 없음")
        mc!(m, ζW[jj, s], α[ndg.hrow[k]], ϖ[k, s])
    end
    nz_set_objective!(O, ndg, xb); optimize!(m)
    termination_status(m) == MOI.OPTIMAL || error("$tag: LP 상태 $(termination_status(m))")
    @printf("%-14s McCormick LP 상한 %12.4f\n", tag, objective_value(m))
    for i in findall(hUp .> 0)
        ai = value(α[i]); dv = value.(d); rv = value.(r)
        eF = [value(ζF[i, s]) / dv[s] for s in 1:S if dv[s] > 1e-6]
        eL = [value(ζL[i, s]) / rv[s] for s in 1:S if rv[s] > 1e-6]
        @printf("    α[%2d] = %7.2f (상한 %5.0f) | 실효 약정 ζF/d: %7.2f ~ %7.2f (%d 시나리오) | ζL/r: %7.2f ~ %7.2f (%d)\n",
                i, ai, hUp[i], minimum(eF), maximum(eF), length(eF), minimum(eL), maximum(eL), length(eL))
    end
    flush(stdout)
end
for (g, pairs) in ((10, ((4, 200.0), (13, 300.0))), (6, ((6, 300.0), (10, 200.0), (15, 300.0))))
    nd = make_loc_tkp(; g=g, S=10, seed=1, eps_hat=0.2, eps_tilde=0.2, delta=0.2 / 3, beta=0.4, lambdaU=1e4, NB=3)
    K = nd.meta[:K]; nA = nd.meta[:nA]; tiers = nd.meta[:tiers]
    xb = zeros(nd.nx); for (i, b) in pairs; xb[(i - nA - 1) * K + findfirst(==(b), tiers)] = 1.0; end
    ws_line("loc g$(g) 원래", nd, xb)
    ws_line("loc g$(g) θ=0", nz_with_bounds(nd; thetaU=0.0), xb)
end
println("WS LAB DONE")
