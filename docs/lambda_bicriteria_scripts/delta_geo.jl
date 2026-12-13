root = "C:/Users/user/robust_bilevel_network_games"
include(joinpath(root, "nonzero_sum", "loc_tkp.jl"))
include(joinpath(dirname(@__FILE__), "delta_loc_fn.jl"))
using Printf
rel = Float64[]; δ1 = 0.0; D1 = 0.0
for g in 1:15
    nd = make_loc_tkp(; g=g, S=10, seed=1, eps_hat=0.2, eps_tilde=0.2, delta=0.2/3, beta=0.4, lambdaU=1e4, NB=3)
    Lc = max(5.0, nd.meta[:vsm] * 5.0); D = sum(nd.hU); δ = Lc * D / nd.lambdaU
    global δ1 = δ; global D1 = D
    push!(rel, δ / fcost(nd, zeros(nd.nx)) * 100)
end
@printf("지리 15 (시드 1, S 10): L %.3f, D %.0f, δ(λᵁ) %.3f, follower 기대 비용 대비 %.5f~%.5f %%\n", max(5.0, 5.0 * 800 / 600), D1, δ1, minimum(rel), maximum(rel))
