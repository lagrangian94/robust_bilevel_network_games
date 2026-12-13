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
