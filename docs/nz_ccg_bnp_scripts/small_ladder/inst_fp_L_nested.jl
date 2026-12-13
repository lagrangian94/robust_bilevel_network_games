# 겹치는 시나리오 묶음 인스턴스 지문 (풀이 없음, 2026-12-13 심사 대응 5A): L4·L3 × 시드 1~10 × S 10·20·50, S_pool = 50.
#   서버 (Julia 1.13) 가 이 컴퓨터 (1.11) 와 같은 인스턴스를 만드는지 큐 시작 때 본다 (inst_fp_L.jl 과 같은 방식).
#   사용: julia inst_fp_L_nested.jl [저장소 경로]
using LinearAlgebra, Random, Printf
root = length(ARGS) >= 1 ? ARGS[1] : "C:/Users/user/robust_bilevel_network_games"
include(joinpath(root, "nonzero_sum", "loc_tkp_L.jl"))
for S in (10, 20, 50), L in (4, 3), s in 1:10
    r = 0.2
    nd = make_loc_tkp_L(; L=L, S=S, seed=s, eps_hat=r, eps_tilde=r, delta=r / 3, beta=0.4, lambdaU=1e4, S_pool=50)
    M = nd.meta
    @printf("FP S%d L%d s%d u %.6f g %.6f c %.6f A %.6f xi %.6f dist %.6f\n", S, L, s,
            sum(nd.u), sum(nd.g), sum(nd.c), sum(abs, nd.A), sum(M[:xi]), sum(M[:dist]))
end
