# 도시 조합 사본 (scratchpad, 2026-11-08): 저장소 nonzero_sum/fac_builder.jl 의 REGION 을 경도로. nz_data_geo2.jl 다음에 include.
# 지역 요인 수요 SGB15 빌더 (sgb15_fac.jl 에서 떼어 냄, 2026-11-06). nz_data.jl·Distributions 를 먼저 include/using.
# 도시 조합 사본: 지역 = 경도 (서경) 로 서부 (≥ 105°), 중부 (89°~105°), 동부 (< 89°). SGB15 의 원래 REGION 과 같은 경계.
function _geo_lon(c)
    full = String.(sgb128_names()); k = findfirst(==(c), full)
    L = [split(l) for l in eachline(joinpath(_SGB128_DIR, "sgb128_dms.txt")) if !isempty(strip(l)) && !startswith(l, "#")]
    v = L[k]; return parse(Float64, v[5]) + parse(Float64, v[6]) / 60 + parse(Float64, v[7]) / 3600
end
# GEO_REGION = lon (기본, 고정 경계) | tertile (고른 15 도시 안에서 경도 3 등분 5·5·5, 서→동. 한 권역에서 고른 조합용)
const GEO_REGION = get(ENV, "GEO_REGION", "lon")
const REGION = GEO_REGION == "tertile" ?
    (o = sortperm([_geo_lon(c) for c in GEO_CITIES]; rev=true); Dict(GEO_CITIES[o[k]] => (k <= 5 ? 1 : k <= 10 ? 2 : 3) for k in 1:15)) :
    Dict(c => (lon = _geo_lon(c); lon >= 105 ? 1 : lon >= 89 ? 2 : 3) for c in GEO_CITIES)
const RNAME = ["서부", "중부", "동부"]

"지역 요인 수요 SGB15 (dem = :region) 또는 저장소 그대로 (dem = :iid)"
function make_sgb15_fac(; S=10, seed=1, dem=:region, ρ=0.9, kw...)
    nd = make_sgb15_instance(; S=S, seed=seed, dist=:euclid, dist_res=10.0, quota=300.0, kw...)
    dem == :iid && return nd
    nst = nd.meta[:nst]; ncu = nd.meta[:ncu]; custs = nd.meta[:cities][nst+1:nst+ncu]
    reg = [REGION[c] for c in custs]
    μ = sgb15_mu(sgb15_kuhn().pop)              # 고객 노드 = 표 순서 (nz_data.jl 과 같음)
    rng = MersenneTwister(hash((4242, seed)))
    Z = randn(rng, 3, S); E = randn(rng, ncu, S)
    ξ = [round(μ[j] * (0.5 + cdf(Normal(), ρ * Z[reg[j], s] + sqrt(1 - ρ^2) * E[j, s])); digits=1) for j in 1:ncu, s in 1:S]
    rd = nd.meta[:rdem]
    for s in 1:S, j in 1:ncu; nd.u[rd(j), s] = -ξ[j, s]; end
    nd.meta[:xi] = ξ; nd.meta[:region] = reg
    @assert nd.meta[:nA] * nd.meta[:bA] > maximum(sum(ξ; dims=1)) "A 총용량 > 최대 총수요 필요"
    return nd
end
