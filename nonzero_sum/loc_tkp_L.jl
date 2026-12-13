# loc_tkp_L.jl — 무작위 L 인스턴스 (Goyal §7.3 식 [0,1]² 무작위 좌표) 에 원고 입지 모형 (약정 물량 + 크기 단계) 을 얹는다.
#   2026-12-05 계획 C4 (사용자 "둘 다 진행"): 스크래치 시제품 (docs/nz_ccg_bnp_scripts/small_ladder/loc_tkp_L.jl, 2026-12-02) 을 저장소로 옮김.
#   내용은 시제품과 같고 include 경로만 @__DIR__ 기준으로 바꿈. 난수는 make_location_instance 의 MersenneTwister(seed) (hash 안 씀).
#   make_loc_tkp 와 같은 변환. 다른 점은 바탕만: make_sgb15_instance (SGB128 15 도시, 지역 요인 수요) 대신
#   make_location_instance(coords = :random) (LSPEC 의 d·nA·nB·N_B, 수요 U[50,150], A 용량 150·시장/nA).
#   가격은 [0,1]² 거리 척도에 맞춰 p = 0.4, f = 0.3 (loc_tkp 의 f/p = 0.75, p/평균거리 ≈ 0.7 과 같은 비율), 거리 해상도 0.1.
#   그 밖의 경제 상수 (v 5, 단계 200·300·400, q0 150, q1 2, 약정 한도 300) 는 loc_tkp 그대로.
isdefined(Main, :make_loc_tkp) || include(joinpath(@__DIR__, "loc_tkp.jl"))

const LSPEC = Dict(1 => (15, 2, 3, 3), 2 => (15, 3, 2, 2), 3 => (20, 2, 3, 3), 4 => (20, 3, 2, 2), 5 => (25, 2, 3, 3), 6 => (25, 5, 5, 5))   # (d, nA, nB, N_B)

function make_loc_tkp_L(; L::Int, S::Int=10, seed::Int=1, eps_hat::Real, eps_tilde::Real, delta::Real=Inf, beta::Real=0.4,
                        box::Bool=true, tiers=[200.0, 300.0, 400.0], q0::Real=150.0, q1::Real=2.0,
                        p::Real=0.4, f::Real=0.3, quota::Real=300.0, lambdaU::Real=1e4, NB::Int=-1,
                        S_pool::Union{Nothing,Int}=nothing)   # 2026-12-13: 겹치는 시나리오 묶음 (make_location_instance 참고), 기본은 예전 그대로
    d, nA, nBc, NBL = LSPEC[L]; NB = NB < 0 ? NBL : NB
    tiers = Float64.(tiers); K = length(tiers)
    v = 5.0; vsm = p / f; dist_res = 0.1
    θU = vsm * v / dist_res
    capA = 150.0 * (d - nA - nBc) / nA
    nd0 = make_location_instance(; coords=:random, n_loc=d, nA=nA, nB=nBc, NB=NB, S=S, seed=seed,
        bA=capA, bB=maximum(tiers), qB=750.0, dlo=50.0, dhi=150.0, v=v, p=p, f=f, dist_res=dist_res,
        reservation=:pooled, pool_limit=:store, quota=quota, eps_hat=eps_hat, eps_tilde=eps_tilde, beta=beta,
        thetaU=θU, lambdaU=lambdaU, S_pool=S_pool)
    M = nd0.meta
    nA, nst, ncu = M[:nA], M[:nst], M[:ncu]; nB = nst - nA
    iyR, iyS, rres, rcap, rdem, hidx = M[:iyR], M[:iyS], M[:rres], M[:rcap], M[:rdem], M[:hidx]
    ξ = M[:xi]; u = copy(nd0.u)
    nA * M[:bA] > maximum(sum(ξ; dims=1)) || error("make_loc_tkp_L: A 총용량 > 최대 총수요 필요")

    m0, ny0 = nz_m(nd0), nz_ny(nd0)
    A = zeros(m0 + nB, ny0 + nB); A[1:m0, 1:ny0] = nd0.A
    hrow = vcat(nd0.hrow, zeros(Int, nB)); hcoef = vcat(nd0.hcoef, zeros(nB))
    ys(i) = ny0 + (i - nA); rtop(i) = m0 + (i - nA)
    for i in nA+1:nst
        A[rres(i, 1), ys(i)] = 1.0
        A[rcap(i), ys(i)] = 1.0
        for j in 1:ncu; A[rtop(i), iyR(i, j)] = -1.0; end
        A[rtop(i), ys(i)] = -1.0; hrow[rtop(i)] = hidx(i, 1); hcoef[rtop(i)] = -1.0
    end
    c = vcat(nd0.c, zeros(nB))
    ell = vcat(nd0.ell, fill(-v, nB))
    for i in nA+1:nst, j in 1:ncu; ell[iyS(i, j)] = -vsm * v; end
    u = vcat(u, zeros(nB, S))
    m, ny = m0 + nB, ny0 + nB

    nx = nB * K
    xt(i, k) = (i - nA - 1) * K + k
    xrow = zeros(Int, m); gmat = zeros(m, S)
    xextra = Tuple{Int,Int,Vector{Float64}}[]
    for i in nA+1:nst, k in 1:K
        push!(xextra, (rcap(i), xt(i, k), fill(tiers[k], S)))
    end
    qx = [q0 + q1 * tiers[k] for i in nA+1:nst for k in 1:K]
    site_x = [i > nA ? [xt(i, k) for k in 1:K] : Int[] for i in 1:nst]
    omp_card = [(site_x[i], 1) for i in nA+1:nst]

    gapB = M[:gapB]
    isBcap = Dict(rcap(i) => i for i in nA+1:nst)
    piLU_fn = θ -> [haskey(isBcap, k) ? θ * gapB[isBcap[k]] : 0.0 for k in 1:m]
    piFU = [haskey(isBcap, k) ? gapB[isBcap[k]] : 0.0 for k in 1:m]
    dist = M[:dist]
    cA = [maximum(dist[a, j] for a in 1:nA) for j in 1:ncu]
    Utop = [max(maximum(cA[j] - dist[i, j] for j in 1:ncu), 0.0) for i in nA+1:nst]
    varpiU = vcat(nd0.varpiU, Utop)

    meta = copy(M)
    meta[:geo] = 100 + L; meta[:tiers] = tiers; meta[:K] = K
    meta[:xextra] = xextra; meta[:site_x] = site_x; meta[:omp_card] = omp_card; meta[:piLU_fn] = piLU_fn
    meta[:ys] = ys; meta[:rtop] = rtop; meta[:vsm] = vsm; meta[:takeorpay] = true
    meta[:q0] = q0; meta[:q1] = q1; meta[:quota] = quota
    meta[:bB] = maximum(tiers)
    isfinite(delta) && (meta[:delta] = Float64(delta))
    nd = NZData("loc_tkp_L$(L)_S$(S)_seed$(seed)", A, c, ell, u, hrow, hcoef, xrow, gmat,
        nd0.W, nd0.wvec, nd0.c0, nd0.hU, nx, fill(true, nx), NB, qx,
        S, nd0.q_hat, Float64(eps_hat), Float64(eps_tilde), Float64(beta),
        θU, piLU_fn(θU), piFU, Float64(lambdaU), varpiU, meta)
    box && nz_set_box!(nd)
    return nd
end
