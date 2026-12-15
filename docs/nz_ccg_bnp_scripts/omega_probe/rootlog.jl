# 2026-12-16: ws_lab.jl 의 McCormick LP 를 zero-sum 두 점 (omega_probe 와 같은 점) 에. 실효 용량 ζL/r 이 α 에서 얼마나 떨어지나 요약.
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
function ws_sum_unused(tag, nd, xb)
    hUp, _ = nz_presolve_hU(nd, xb); ndg = nz_with_hU(nd, hUp)
    grbo() = (o = Gurobi.Optimizer(GENV); MOI.set(o, MOI.RawOptimizerAttribute("Threads"), 1); o)
    O = build_nz_omega(ndg; optimizer=grbo, mode=:relax); m = O.model; v = O.v
    α, r, d, ϖ, ζL, ζF, ζW, Hr = v[:α], v[:r], v[:d], v[:ϖ], v[:ζL], v[:ζF], v[:ζW], v[:Hr]
    nh, S = nz_nh(ndg), ndg.S
    for i in 1:nh, s in 1:S; mc!(m, ζL[i, s], α[i], r[s]); mc!(m, ζF[i, s], α[i], d[s]); end
    for (jj, k) in enumerate(Hr), s in 1:S; mc!(m, ζW[jj, s], α[ndg.hrow[k]], ϖ[k, s]); end
    nz_set_objective!(O, ndg, xb); optimize!(m)
    termination_status(m) == MOI.OPTIMAL || error("$tag: LP 상태 $(termination_status(m))")
    rv = value.(r); dv = value.(d); dev = Float64[]
    for i in findall(hUp .> 0), s in 1:S
        rv[s] > 1e-6 && push!(dev, abs(value(ζL[i, s]) / rv[s] - value(α[i])) / hUp[i])
    end
    @printf("%-22s McCormick LP 상한 %10.4f | 리더 복사본 실효 용량 |ζL/r − α| / hᵁ: 중앙 %.3f  90%% %.3f  최대 %.3f (%d 칸)\n",
            tag, objective_value(m), median(dev), quantile(dev, 0.9), maximum(dev), length(dev)); flush(stdout)
end
include(joinpath(root, "nonzero_sum", "nz_gurobi_rlt.jl")); include(joinpath(root, "docs", "nz_ccg_bnp_scripts", "grb_oracle_cfg.jl"))
function rootlog(tag, nd, xb)
    hUp, _ = nz_presolve_hU(nd, xb); ndg = nz_with_hU(nd, hUp)
    O, _ = grb_build_omega(ndg, xb, Dict{String,String}(); genv=GENV, threads=1, disp=1); m = O.model
    set_optimizer_attribute(m, "NodeLimit", 1); set_time_limit_sec(m, 120.0); set_optimizer_attribute(m, "MIPGap", 1e-4)
    println("=== $tag"); flush(stdout); optimize!(m)
    @printf("=== %s 끝: 값 %.4f 상한 %.4f\n", tag, has_values(m) ? objective_value(m) : NaN, objective_bound(m)); flush(stdout)
end
zx(nd, idx) = (z = zeros(nd.nx); z[idx] .= 1.0; z)
for (net, sd, xs) in (("grid5x5", 42, [25, 28, 33]), ("sioux_falls", 3, [51, 52, 73]))
    global NET = net; global ZSEED = sd
    nd, _ = zs_instance(10, 1e4); rootlog("zs $(net) s$(sd)", nd, zx(nd, xs))
end
for (g, pairs) in ((10, ((4, 200.0), (13, 300.0))), (6, ((6, 300.0), (10, 200.0), (15, 300.0))))
    nd = make_loc_tkp(; g=g, S=10, seed=1, eps_hat=0.2, eps_tilde=0.2, delta=0.2 / 3, beta=0.4, lambdaU=1e4, NB=3)
    K = nd.meta[:K]; nA = nd.meta[:nA]; tiers = nd.meta[:tiers]
    xb = zeros(nd.nx); for (i, b) in pairs; xb[(i - nA - 1) * K + findfirst(==(b), tiers)] = 1.0; end
    rootlog("loc g$(g) s1", nd, xb)
end
println("ROOTLOG DONE")
