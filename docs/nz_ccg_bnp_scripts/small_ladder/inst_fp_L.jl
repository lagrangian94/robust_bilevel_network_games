# 인스턴스 지문 (풀이 없음): L4·L3 × 시드 1~10 × S 10 을 만들고 합계만 찍는다.
#   2026-12-12 (사용자 "그럼 서버에서 다시 돌려"): md 11.42 의 무작위 L 행을 서버에서 다시 돌리기 전에, 이 컴퓨터 (Julia 1.11) 와
#   서버 (1.13) 가 같은 인스턴스를 만드는지 본다. loc_tkp_L 은 MersenneTwister(seed) 만 쓰지만 (hash 안 씀), 판마다 확인한다.
#   hash 는 Julia 판마다 달라 (11-27 함정) 합계를 %.6f 로 찍어 비교한다.
#   사용: julia inst_fp_L.jl [저장소 경로]
using LinearAlgebra, Random, Printf
root = length(ARGS) >= 1 ? ARGS[1] : "C:/Users/user/robust_bilevel_network_games"
include(joinpath(root, "nonzero_sum", "loc_tkp_L.jl"))
for L in (4, 3), s in 1:10
    r = 0.2
    nd = make_loc_tkp_L(; L=L, S=10, seed=s, eps_hat=r, eps_tilde=r, delta=r / 3, beta=0.4, lambdaU=1e4)
    M = nd.meta
    @printf("FP L%d s%d u %.6f g %.6f c %.6f A %.6f xi %.6f dist %.6f\n", L, s,
            sum(nd.u), sum(nd.g), sum(nd.c), sum(abs, nd.A), sum(M[:xi]), sum(M[:dist]))
end
