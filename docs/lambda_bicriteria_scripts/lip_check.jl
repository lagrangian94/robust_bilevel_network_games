# 입지 φ 의 h 에 대한 1-노름 Lipschitz 상계 L = v(1 + p/f) 를 유한 차분으로 검산 (L4·L3 시드 1~3).
root = "C:/Users/user/robust_bilevel_network_games"
include(joinpath(root, "nonzero_sum", "loc_tkp_L.jl"))
using JuMP, Gurobi, Random, Printf
const ENVG = Gurobi.Env()
function phi(nd, x, h, s)
    r = nz_rhs(nd, x, h, s); A = nd.A; m, n = size(A)
    mdl = Model(() -> Gurobi.Optimizer(ENVG)); set_silent(mdl)
    set_optimizer_attribute(mdl, "FeasibilityTol", 1e-9); set_optimizer_attribute(mdl, "OptimalityTol", 1e-9)
    @variable(mdl, y[1:n] >= 0); @constraint(mdl, A * y .<= r)
    @objective(mdl, Max, nd.c' * y); optimize!(mdl)
    termination_status(mdl) == MOI.OPTIMAL || return NaN
    Q = objective_value(mdl)
    @constraint(mdl, nd.c' * y >= Q - 1e-7 * (1 + abs(Q)))
    @objective(mdl, Max, nd.ell' * y); optimize!(mdl)
    termination_status(mdl) == MOI.OPTIMAL || error("2 단계 실패")
    return objective_value(mdl)
end
rng = MersenneTwister(7)
Lbound = 5.0 * (1 + 0.4 / 0.3)
worst = 0.0; n = 0; viol = 0
for L in (4, 3), seed in 1:3
    nd = make_loc_tkp_L(; L=L, S=10, seed=seed, eps_hat=0.2, eps_tilde=0.2, delta=0.2/3)
    M = nd.meta; nA, nst = M[:nA], M[:nst]; K = M[:K]; tiers = M[:tiers]
    for trial in 1:60
        x = zeros(nd.nx); capB = Dict{Int,Float64}()
        for i in nA+1:nst
            k = rand(rng, 0:K)            # 0 = 안 엶
            k > 0 && (x[(i - nA - 1) * K + k] = 1.0)
            capB[i] = k > 0 ? tiers[k] : 0.0
        end
        hub = [i <= nA ? 300.0 : min(300.0, capB[i]) for i in 1:nst]
        h = rand(rng, nst) .* hub
        s = rand(rng, 1:nd.S)
        # 한 좌표 또는 여러 좌표를 바꾼 h'
        h2 = copy(h)
        if rand(rng) < 0.5
            i = rand(rng, 1:nst); h2[i] = rand(rng) * hub[i]
        else
            h2 = rand(rng, nst) .* hub
        end
        a = phi(nd, x, h, s); b = phi(nd, x, h2, s)
        (isnan(a) || isnan(b)) && continue
        d = sum(abs, h2 .- h); d < 1e-6 && continue
        ratio = abs(b - a) / d
        global worst = max(worst, ratio); global n += 1
        ratio > Lbound + 1e-6 && (global viol += 1; @printf("위반 L%d s%d 비 %.4f\n", L, seed, ratio))
    end
end
@printf("쌍 %d 개, 최대 |Δφ|/‖Δh‖₁ = %.4f, 상계 v(1+p/f) = %.4f, 위반 %d\n", n, worst, Lbound, viol)
