include(joinpath(root, "network_generator.jl")); using .NetworkGenerator; const NG = NetworkGenerator
include(joinpath(root, "true_dro", "true_dro_data.jl"))
using Statistics
"run_nig_coupled_scaling.jl 의 make_network·인스턴스 규칙과 같음 (grid5x5 구조는 seed 42 고정, 용량·v 는 ZSEED)"
function zs_instance(S, lamU)
    if NET == "grid5x5"
        net = NG.generate_grid_network(5, 5; seed=42); intd = net.interdictable_arcs
    else
        gen = Dict("polska" => NG.generate_polska_network, "abilene" => NG.generate_abilene_network,
                   "nobel_us" => NG.generate_nobel_us_network, "sioux_falls" => NG.generate_sioux_falls_network)
        haskey(gen, NET) || error("zs_instance: NET = $(NET) 모름")
        net0 = gen[NET](); intd = fill(true, length(net0.arcs))
        net = NG.RealWorldNetworkData(net0.name, net0.original_node_names, net0.nodes, net0.arcs, net0.N, intd, net0.arc_adjacency, net0.node_arc_incidence)
    end
    γ = ZGAMMA; Kz = length(net.arcs) - 1
    caps, _ = NG.generate_capacity_scenarios_factor_additive(length(net.arcs), S; interdictable_arcs=intd, seed=ZSEED, num_factors=5)
    w = round(0.5 * γ * median(caps[findall(intd[1:Kz]), :]); digits=4)
    Random.seed!(ZSEED); v = zeros(Kz, S)
    for k in 1:Kz, s in 1:S; v[k, s] = intd[k] ? (rand() < 0.75 ? 1.0 : 0.0) : 0.0; end
    td = make_true_dro_data(net, caps, fill(1.0 / S, S), ZEPS, ZEPS; w=w, lambda_U=lamU, gamma=γ, beta=ZBETA, v_scenarios=v)
    nd0 = nz_from_true_dro(td)
    card = Tuple{Vector{Int},Int}[]
    if NET != "grid5x5"
        src = [i for i in 1:Kz if net.arcs[i][1] == "s"]; snk = [i for i in 1:Kz if net.arcs[i][2] == "t"]
        length(src) >= 2 && push!(card, (src, length(src) - 1)); length(snk) >= 2 && push!(card, (snk, length(snk) - 1))
    end
    # linmin 의 탐욕이 정확하려면 카디널리티 집합이 서로 겹치지 않아야 함 (전체 상한 γ 와 함께 laminar matroid)
    length(card) == 2 && !isempty(intersect(card[1][1], card[2][1])) && error("zs_instance: source·sink 집합이 겹침 (linmin 탐욕이 정확하지 않음)")
    nd0.meta[:omp_card] = card; nd0.meta[:network] = NET; nd0.meta[:w] = w; nd0.meta[:K] = 1; nd0.meta[:nB] = nd0.nx
    return nz_with_delta(nd0, ZDELTA), td
end
zs_xstr(nd, z) = "{" * join(string.(findall(>(0.5), z)), ";") * "}"
"x 가 X 의 점인가 (카디널리티 γ, 차단 가능 호, source/sink cut)"
zs_ok(z) = sum(z) <= nd.gamma + 0.5 && all(nd.x_allowed[i] || z[i] < 0.5 for i in eachindex(z)) &&
           all(sum(z[i] for i in ix) <= rhs + 0.5 for (ix, rhs) in get(nd.meta, :omp_card, Tuple{Vector{Int},Int}[]))
const GEO = parse(Int, envf("GEO", "1")); const RR = parse(Float64, envf("R", "0.2"))
const TL = parse(Float64, envf("TL", "3600")); const TOL = parse(Float64, envf("TOL", "5e-3"))
const MU = parse(Float64, envf("MU", "1e4")); const ETA = parse(Float64, envf("ETA", "1e-4")); const MU_MAX = parse(Float64, envf("MU_MAX", "1e4"))
const NS = parse(Int, envf("NS", "10")); const SEED_ALL = envf("SEED_ALL", "0") == "1"; const NTOP = parse(Int, envf("NTOP", "5"))
const CGTOL = parse(Float64, envf("CGTOL", "1e-3")); const NRAND = parse(Int, envf("NRAND", "40"))
const PH1_CAP = parse(Float64, envf("PH1_CAP", "300")); const SB_K = parse(Int, envf("SB_K", "3")); const PH1 = envf("PH1", "1") == "1"; const ORCL_TL = parse(Float64, envf("ORCL_TL", "900")); const PSTOP = envf("PSTOP", "1") == "1"
const LAMU = parse(Float64, envf("LAMU", "1e4")); const ORCL_RESP = envf("ORCL_RESP", "1") == "1"   # oracle 의 λᵁ (loc_tkp 자체 기본은 100), resp 켬/끔
const HUCAP = envf("HUCAP", "0") == "1"; HUCAP && error("ccgbp_zs: HUCAP 은 입지 전용")   # v11: oracle 정의역 h_i ≤ b_i(x̄)
