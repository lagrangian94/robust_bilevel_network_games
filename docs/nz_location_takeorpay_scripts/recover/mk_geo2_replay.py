# 도시 조합 사본 (geo/nz_data_geo2.jl, geo/fac_builder_geo2.jl) 만들기. 패턴이 안 맞으면 멈춤.
REPO_REAL = "C:/Users/user/robust_bilevel_network_games/nonzero_sum"
REPO = "C:/Users/user/robust_bilevel_network_games/docs/nz_location_takeorpay_scripts/recover/snap_0fa4808"
SPD = "C:/Users/user/robust_bilevel_network_games/docs/nz_location_takeorpay_scripts/recover/scratch_old/"
t = open(f"{REPO}/nz_data.jl", encoding="utf-8").read().replace("\r\n", "\n")
R = [
 ('        @assert (n_loc, nA, nB) == (30, 2, 13) "coords=:sgb15 은 점포 노드 15 (A 2 + B 13) + 고객 노드 15 (n_loc = 30) 전용"\n',
  '        @assert n_loc == 30 && nA + nB == 15 && nA == length(GEO_A) "도시 조합 사본: 점포 노드 15 (A + B) + 고객 노드 15"\n'),
 ('        ia = [findfirst(==("Saint Louis"), kd.names), findfirst(==("San Jose"), kd.names)]\n',
  '        ia = [findfirst(==(a), kd.names) for a in GEO_A]\n        any(isnothing, ia) && error("GEO_A 가 GEO_CITIES 에 없음: $GEO_A")\n'),
 ('    return make_location_instance(; coords=:sgb15, sgb15_dist=dist, n_loc=30, nA=2, nB=13, NB=3, S=S, seed=seed,',
  '    return make_location_instance(; coords=:sgb15, sgb15_dist=dist, n_loc=30, nA=length(GEO_A), nB=15 - length(GEO_A), NB=3, S=S, seed=seed,'),
]
for a, b in R:
    assert t.count(a) == 1, f"패턴 {t.count(a)} 번: {a[:60]}"
    t = t.replace(a, b)
t = t.replace("@__DIR__", f'"{REPO_REAL}"')
head = '''# 도시 조합 사본 (scratchpad, 2026-11-08): 저장소 nonzero_sum/nz_data.jl 의 SGB15 경로를 SGB128 의 임의 15 도시로.
#   GEO_CITIES = SGB128 전체 이름 15 개 (";" 구분, 예 "Tampa, FL"), GEO_A = 그중 A 도시 (";" 구분).
#   인구 GEO_POP = sgb128 (geo/sgb128_weight.txt, Burkardt SGB128 weight = 인구) | kuhn (Yanıkoğlu–Kuhn 표, Kuhn 15 도시일 때만, 재현 확인용).
#   μ = 50~100 인구 affine (sgb15_mu 그대로), 거리 = SGB128 xy 직선거리. 나머지 (용량·출점비·예약) 는 make_sgb15_instance 그대로.
const GEO_CITIES = String.(strip.(split(get(ENV, "GEO_CITIES", ""), ";")))
const GEO_A = String.(strip.(split(get(ENV, "GEO_A", ""), ";")))
const GEO_POP = get(ENV, "GEO_POP", "sgb128")
'''
tail = f'''
# ---- 도시 조합 사본: sgb15_kuhn 을 GEO_CITIES 로 바꿈 (위 정의를 덮어씀) ----
function sgb15_kuhn()
    full = String.(sgb128_names())
    length(GEO_CITIES) == 15 || error("GEO_CITIES 가 15 개가 아님: $(length(GEO_CITIES))")
    idx = [findfirst(==(c), full) for c in GEO_CITIES]
    any(isnothing, idx) && error("GEO_CITIES 중 SGB128 에 없는 이름: $(GEO_CITIES[isnothing.(idx)])")
    if GEO_POP == "kuhn"
        L = [split(l, "|") for l in eachline(_SGB15_FILE) if !isempty(strip(l)) && !startswith(l, "#")]
        kn = String.(strip.(getindex.(L, 1))); kp = parse.(Float64, strip.(getindex.(L, 3)))
        pop = [kp[findfirst(==(String(strip(first(split(c, ","))))), kn)] for c in GEO_CITIES]
    else
        w = [parse(Float64, l) for l in eachline("{SPD}geo/sgb128_weight.txt") if !isempty(strip(l)) && !startswith(l, "#")]
        length(w) == 128 || error("sgb128_weight.txt 가 128 줄이 아님")
        pop = w[idx]
    end
    return (; names=GEO_CITIES, abbr=GEO_CITIES, pop, road=zeros(15, 15), idx)
end
'''
open("geo/nz_data_geo2.jl", "w", encoding="utf-8", newline="\n").write(head + t + tail)
f = open(f"{REPO}/fac_builder.jl", encoding="utf-8").read().replace("\r\n", "\n")
a = f[f.index("const REGION = Dict("): f.index("const RNAME")]
f = f.replace(a, '''# 도시 조합 사본: 지역 = 경도 (서경) 로 서부 (≥ 105°), 중부 (89°~105°), 동부 (< 89°). SGB15 의 원래 REGION 과 같은 경계.
function _geo_lon(c)
    full = String.(sgb128_names()); k = findfirst(==(c), full)
    L = [split(l) for l in eachline(joinpath(_SGB128_DIR, "sgb128_dms.txt")) if !isempty(strip(l)) && !startswith(l, "#")]
    v = L[k]; return parse(Float64, v[5]) + parse(Float64, v[6]) / 60 + parse(Float64, v[7]) / 3600
end
const REGION = Dict(c => (lon = _geo_lon(c); lon >= 105 ? 1 : lon >= 89 ? 2 : 3) for c in GEO_CITIES)
''')
open("geo/fac_builder_geo2.jl", "w", encoding="utf-8", newline="\n").write("# 도시 조합 사본 (scratchpad, 2026-11-08): 저장소 nonzero_sum/fac_builder.jl 의 REGION 을 경도로. nz_data_geo2.jl 다음에 include.\n" + f)
print("ok")
