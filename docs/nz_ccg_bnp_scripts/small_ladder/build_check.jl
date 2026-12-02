# 만들기만 확인 (풀이 없음): L1~L6 × S 10, 시드 1
using LinearAlgebra, Random, Printf
include(joinpath(@__DIR__, "loc_tkp_L.jl"))
for L in 1:6
    nd = make_loc_tkp_L(; L=L, S=10, seed=1, eps_hat=0.2, eps_tilde=0.2, delta=0.2 / 3)
    d, nA, nB, NB = LSPEC[L]; K = nd.meta[:K]
    nX = sum(binomial(nB, k) * K^k for k in 0:NB)
    ξ = nd.meta[:xi]; tot = vec(sum(ξ; dims=1))
    @printf("L%d d=%d A=%d B=%d N_B=%d  n_h=%d nx=%d |X|=%d  y %d  행 %d  A 용량 %.0f×%d  총수요 %.0f~%.0f  θᵁ %.1f  거리 %.1f~%.1f\n",
            L, d, nA, nB, NB, nz_nh(nd), nd.nx, nX, nz_ny(nd), nz_m(nd), nd.meta[:bA], nA, minimum(tot), maximum(tot), nd.thetaU,
            minimum(nd.meta[:dist]), maximum(nd.meta[:dist]))
end
