# 크기 비교 (풀이 없음): loc_tkp 지리 1~15 대 L1~L6 (원고 모형판), S = 10, 시드 1. Ω 크기는 build_nz_omega 로 만들기만.
using LinearAlgebra, Random, Printf, JuMP, Gurobi
import MathOptInterface as MOI
root = "C:/Users/user/robust_bilevel_network_games"
include(joinpath(@__DIR__, "loc_tkp_L.jl")); include(joinpath(root, "nonzero_sum", "nz_omega.jl"))
genv = Gurobi.Env()
grbo() = (o = Gurobi.Optimizer(genv); MOI.set(o, MOI.Silent(), true); o)
function row(name, nd, nA, nB, NB)
    K = nd.meta[:K]; nX = sum(binomial(nB, k) * K^k for k in 0:NB)
    ξ = nd.meta[:xi]; ncu = size(ξ, 1); tot = vec(sum(ξ; dims=1))
    O = build_nz_omega(nd; optimizer=grbo, silent=true); m = O.model
    nq = 0
    for (F, Sx) in list_of_constraint_types(m)
        F <: QuadExpr && (nq += num_constraints(m, F, Sx))
    end
    @printf("%-6s 시장 %2d  A %d  B 후보 %2d  N_B %d  n_h %2d (열린 거점 최대 %2d)  |X| %5d  y %3d  행 %2d  Ω 변수 %5d 행 %5d 2차행 %4d  총수요 %.0f~%.0f\n",
            name, ncu, nA, nB, NB, nz_nh(nd), nA + NB, nX, nz_ny(nd), nz_m(nd), num_variables(m),
            num_constraints(m; count_variable_in_set_constraints=false), nq, minimum(tot), maximum(tot))
end
for g in 1:15
    nd = make_loc_tkp(; g=g, S=10, seed=1, eps_hat=0.2, eps_tilde=0.2, delta=0.2 / 3, beta=0.4, lambdaU=1e4)
    row("g$g", nd, nd.meta[:nA], nd.meta[:nst] - nd.meta[:nA], 3)
end
for L in 1:6
    nd = make_loc_tkp_L(; L=L, S=10, seed=1, eps_hat=0.2, eps_tilde=0.2, delta=0.2 / 3)
    d, nA, nB, NB = LSPEC[L]
    row("L$L", nd, nA, nB, NB)
end
