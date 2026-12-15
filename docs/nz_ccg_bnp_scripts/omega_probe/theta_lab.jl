# 2026-12-16 (사용자 "입지선정에선 안 풀리고 그보다 큰 문제에서 잘 풀린다는 건 h 의 차원 문제가 아닌 것 같거든"):
#   입지 Ω 가 Gurobi 에 어려운 까닭이 비제로섬 recourse 결합 (θ > 0 이고 ℓ ≠ c) 인지 본다.
#   omega_probe/probe_omega.jl 과 같은 점·설정 (지리 10·6, S 10, r 0.2, λᵁ 1e4, 1 스레드) 에 세 변형:
#     원래   : θ = θᵁ (0.667), ℓ 그대로
#     θ=0    : 리더 블록의 강쌍대 벌점 끔 (zero-sum 과 같은 꼴, piLU 도 θ 비례라 0)
#     ℓ=c    : θ 그대로, 리더 비용을 follower 목적과 같게 (리더·follower 목적 충돌만 없앰)
#   변형은 문제를 바꾸므로 값은 비교하지 않고, 루트·60 s 간격만 본다. 저장소 코드는 바꾸지 않음.
root = "C:/Users/user/robust_bilevel_network_games"
using JuMP, Gurobi, Printf, LinearAlgebra, Random, Statistics
import MathOptInterface as MOI
include(joinpath(root, "nonzero_sum", "loc_tkp.jl")); include(joinpath(root, "nonzero_sum", "nz_omega.jl"))
include(joinpath(root, "nonzero_sum", "nz_benders.jl"))
include(joinpath(root, "nonzero_sum", "nz_gurobi_rlt.jl")); include(joinpath(root, "docs", "nz_ccg_bnp_scripts", "grb_oracle_cfg.jl"))
const GENV = Gurobi.Env()
with_ell(nd, ell) = NZData(nd.name, nd.A, nd.c, ell, nd.u, nd.hrow, nd.hcoef, nd.xrow, nd.g,
                           nd.W, nd.wvec, nd.c0, nd.hU, nd.nx, nd.x_allowed, nd.gamma, nd.qx,
                           nd.S, nd.q_hat, nd.eps_hat, nd.eps_tilde, nd.beta,
                           nd.thetaU, nd.piLU, nd.piFU, nd.lambdaU, nd.varpiU, nd.meta)
function solve_line(tag, nd, xb; nodelimit=nothing, tl=60.0)
    hUp, _ = nz_presolve_hU(nd, xb); ndg = nz_with_hU(nd, hUp)
    O, _ = grb_build_omega(ndg, xb, Dict{String,String}(); genv=GENV, threads=1); m = O.model
    set_time_limit_sec(m, tl); set_optimizer_attribute(m, "MIPGap", 1e-4)
    nodelimit === nothing || set_optimizer_attribute(m, "NodeLimit", nodelimit)
    t = @elapsed optimize!(m)
    v = has_values(m) ? objective_value(m) : NaN; b = objective_bound(m)
    @printf("  %-26s %-8s %6.1fs  노드 %8d  값 %12.4f  상한 %12.4f  간격 %.3f%%  (%s)\n", tag, nodelimit === nothing ? "TL $(Int(tl))s" : "루트", t,
            round(Int, MOI.get(m, MOI.NodeCount())), v, b, 100 * abs(b - v) / max(1e-9, abs(v)), raw_status(m)); flush(stdout)
end
cases = Any[]
for (g, pairs) in ((10, ((4, 200.0), (13, 300.0))), (6, ((6, 300.0), (10, 200.0), (15, 300.0))))
    nd = make_loc_tkp(; g=g, S=10, seed=1, eps_hat=0.2, eps_tilde=0.2, delta=0.2 / 3, beta=0.4, lambdaU=1e4, NB=3)
    K = nd.meta[:K]; nA = nd.meta[:nA]; tiers = nd.meta[:tiers]
    xb = zeros(nd.nx); for (i, b) in pairs; xb[(i - nA - 1) * K + findfirst(==(b), tiers)] = 1.0; end
    @printf("지리 %d: θᵁ %.4f, ℓ ≠ c 성분 %d / %d\n", g, nd.thetaU, count(nd.ell .!= nd.c), length(nd.c)); flush(stdout)
    push!(cases, ("loc g$(g) 원래", nd, xb))
    push!(cases, ("loc g$(g) θ=0", nz_with_bounds(nd; thetaU=0.0), xb))
    push!(cases, ("loc g$(g) ℓ=c", with_ell(nd, copy(nd.c)), xb))
end
for (tag, nd, xb) in cases
    solve_line(tag, nd, xb; nodelimit=1, tl=120.0)
    solve_line(tag, nd, xb; tl=60.0)
end
println("THETA LAB DONE")
