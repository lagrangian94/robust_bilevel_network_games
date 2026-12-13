# 입지 δ(λᵁ) = L·D/λᵁ, L = max(v, (p/f)v), D = (점포 수)·약정 한도. follower 최적 기대 비용 (x = 0, q̂) 대비 크기.
root = "C:/Users/user/robust_bilevel_network_games"
include(joinpath(root, "nonzero_sum", "loc_tkp_L.jl"))
using JuMP, Gurobi, Printf, Statistics
const ENVG = Gurobi.Env()
function fcost(nd, x)
    m, n = size(nd.A); S = nd.S; nh = length(nd.c0)
    mdl = Model(() -> Gurobi.Optimizer(ENVG)); set_silent(mdl)
    @variable(mdl, 0 <= h[i=1:nh] <= nd.hU[i]); @variable(mdl, y[1:n, 1:S] >= 0)
    @constraint(mdl, nd.W * h .<= nd.wvec)
    for s in 1:S
        r = [nd.u[k, s] + (nd.hrow[k] > 0 ? nd.hcoef[k] * h[nd.hrow[k]] : 0.0) + nz_gx(nd, k, s, x) for k in 1:m]
        @constraint(mdl, nd.A * y[:, s] .<= r)
    end
    @objective(mdl, Max, nd.c0' * h + sum(nd.q_hat[s] * nd.c' * y[:, s] for s in 1:S)); optimize!(mdl)
    termination_status(mdl) == MOI.OPTIMAL || error("follower LP 실패")
    return -objective_value(mdl)
end
for (lab, mk) in (("L4", s -> make_loc_tkp_L(; L=4, S=10, seed=s, eps_hat=0.2, eps_tilde=0.2, delta=0.2/3)),
                  ("L3", s -> make_loc_tkp_L(; L=3, S=10, seed=s, eps_hat=0.2, eps_tilde=0.2, delta=0.2/3)))
    rel = Float64[]; δs = Float64[]
    for s in 1:10
        nd = mk(s); M = nd.meta
        v = 5.0; pf = M[:vsm]; Lc = max(v, pf * v); D = sum(nd.hU)
        δ = Lc * D / nd.lambdaU
        push!(δs, δ); push!(rel, δ / fcost(nd, zeros(nd.nx)) * 100)
    end
    @printf("%s: L %.3f, D %.0f, λᵁ %.0e, δ(λᵁ) %.3f, follower 기대 비용 대비 %.3f~%.3f %%\n", lab, max(5.0, 5.0 * 0.4 / 0.3), 1500.0, 1e4, δs[1], minimum(rel), maximum(rel))
end
