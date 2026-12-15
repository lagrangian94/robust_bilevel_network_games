# loc_value_fp.jl (2026-12-16): 입지 가치 인스턴스 150 개 (지리 1~15 × 시드 1~10) 의 지문. loc_value_exact.sh 가 PC 사본 (해시 1.13 고정) 과
#   서버 (Julia 1.13, 저장소 loc_tkp.jl) 가 같은 인스턴스를 만드는지 맞대는 데 쓴다.
#   사용: julia loc_value_fp.jl <loc_tkp 파일> > fp.txt
include(ARGS[1])
using Printf
for g in 1:15, s in 1:10
    nd = make_loc_tkp(; g=g, S=10, seed=s, eps_hat=0.2, eps_tilde=0.2, delta=0.2 / 3, beta=0.4)
    ξ = nd.meta[:xi]
    @printf("g %2d s %2d  size %s  sum %.10e  ss %.10e  first %.10e  last %.10e  nx %d\n",
            g, s, string(size(ξ)), sum(ξ), sum(abs2, ξ), ξ[1], ξ[end], nd.nx)
end
