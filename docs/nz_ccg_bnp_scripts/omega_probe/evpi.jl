# 2026-12-16 (확인 계산): 팔로워 EVPI (명목 q̂, 팔로워 목적). RP = 공통 α 의 팔로워 2SLP, WS = Σ_s q̂_s × 시나리오별 LP. 앞부분은 ws_zs.jl 의 인스턴스 준비를 가져옴.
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
# 2026-12-16 (사용자 "남는 간격은 팔로워 약정의 EVPI 에 해당 ... 네 점에서 EVPI 를 한 번 계산해 간격과 맞는지"):
#   follower 2 단계 LP  max c0ᵀα + Σ_s d_s cᵀy_s,  Wα ≤ w, 0 ≤ α ≤ hᵁ (닫힌 거점 0), A y_s − hcoef α ≤ u_s + g_s x̄.
#   RP = 위 문제 (α 공통), WS = Σ_s d_s max_{α_s, y_s} (c0ᵀα_s + cᵀy_s), EVPI = WS − RP. d 는 명목 q̂.
function fol_lp(nd, xb, ss, w)          # ss 시나리오들에 공통 α, 가중치 w
    mdl = Model(() -> (o = Gurobi.Optimizer(GENV); MOI.set(o, MOI.RawOptimizerAttribute("Threads"), 1); o)); set_silent(mdl)
    nh, ny, m = nz_nh(nd), nz_ny(nd), nz_m(nd)
    @variable(mdl, 0 <= α[i=1:nh] <= nd.hU[i]); @variable(mdl, y[1:ny, ss] >= 0)
    @constraint(mdl, nd.W * α .<= nd.wvec)
    for s in ss, k in 1:m
        @constraint(mdl, sum(nd.A[k, j] * y[j, s] for j in 1:ny if nd.A[k, j] != 0)
                         - (nd.hrow[k] > 0 ? nd.hcoef[k] * α[nd.hrow[k]] : 0.0) <= nd.u[k, s] + nz_gx(nd, k, s, xb))
    end
    @objective(mdl, Max, dot(nd.c0, α) + sum(w[s] * dot(nd.c, y[:, s]) for s in ss)); optimize!(mdl)
    termination_status(mdl) == MOI.OPTIMAL || error("follower LP 상태 $(termination_status(mdl))")
    return objective_value(mdl), value.(α)
end
function evpi_line(tag, nd, xb)
    hUp, _ = nz_presolve_hU(nd, xb); ndg = nz_with_hU(nd, hUp); S = ndg.S; d = ndg.q_hat
    RP, αRP = fol_lp(ndg, xb, 1:S, d)
    ws = [fol_lp(ndg, xb, [s], Dict(s => 1.0)) for s in 1:S]
    WS = sum(d[s] * ws[s][1] for s in 1:S)
    op = findall(hUp .> 0)
    spread = maximum(maximum(abs(ws[s][2][i] - αRP[i]) for s in 1:S) / hUp[i] for i in op)
    @printf("%-22s RP %12.4f  WS %12.4f  EVPI %10.4f (RP 의 %.2f%%) | 시나리오별 최적 α 가 RP 의 α 에서 떨어진 최대 정도 / hᵁ %.3f\n",
            tag, RP, WS, WS - RP, 100 * (WS - RP) / max(1e-9, abs(RP)), spread); flush(stdout)
end
zx(nd, idx) = (z = zeros(nd.nx); z[idx] .= 1.0; z)
for (net, sd, xs) in (("grid5x5", 42, [25, 28, 33]), ("sioux_falls", 3, [51, 52, 73]))
    global NET = net; global ZSEED = sd
    nd, _ = zs_instance(10, 1e4); evpi_line("zs $(net) s$(sd)", nd, zx(nd, xs))
end
for (g, pairs) in ((10, ((4, 200.0), (13, 300.0))), (6, ((6, 300.0), (10, 200.0), (15, 300.0))))
    nd = make_loc_tkp(; g=g, S=10, seed=1, eps_hat=0.2, eps_tilde=0.2, delta=0.2 / 3, beta=0.4, lambdaU=1e4, NB=3)
    K = nd.meta[:K]; nA = nd.meta[:nA]; tiers = nd.meta[:tiers]
    xb = zeros(nd.nx); for (i, b) in pairs; xb[(i - nA - 1) * K + findfirst(==(b), tiers)] = 1.0; end
    evpi_line("loc g$(g) s1", nd, xb)
end
println("EVPI DONE")
