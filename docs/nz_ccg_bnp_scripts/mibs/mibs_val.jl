# mibs_val.jl — MibS 입력 작성기 (nonzero_sum/nz_mibs.jl) 검증과 MPS·aux 쓰기 (2026-12-05, 사용자 "둘 다 진행").
#   1. 고정 x̄ 몇 개에서 big-M MIBLP 의 하위 문제 (Gurobi MILP, max (1/k) Σ w) 값 = nz_kkt_value (indicator 상보성, big-M 없음) 값 인지
#   2. 전체 MIBLP 를 OUT.mps / OUT.aux 로 쓴다 (MibS 입력)
#   인스턴스: gen_zs.py 의 zs_instance 와 같은 규칙 (factor_additive k = 5, 시드 ZSEED, w = 0.5 γ median, v ~ Bernoulli(0.75)), Belief-DR
#     (ε̂ = 0, ε̃ = ZEPS, 결합 없음, 상자 ε̃/√S), β = ZBETA, q̂ 균등.
#   환경 변수: NET (abilene), ZSEED (42), ZGAMMA (2), S (10), ZEPS (0.2), ZBETA (0.4), NX (검증할 x̄ 개수, 4), OUT (MPS·aux 경로 앞부분, 빈 값이면 안 씀)
root = get(ENV, "ROOT", "C:/Users/user/robust_bilevel_network_games")
using JuMP, Gurobi, Printf, LinearAlgebra, Random, Statistics
include(joinpath(root, "nonzero_sum", "nz_data.jl")); include(joinpath(root, "nonzero_sum", "nz_kkt_eval.jl"))
include(joinpath(root, "nonzero_sum", "nz_mibs.jl"))
include(joinpath(root, "network_generator.jl")); using .NetworkGenerator; const NG = NetworkGenerator
include(joinpath(root, "true_dro", "true_dro_data.jl"))
const NET = get(ENV, "NET", "abilene"); const ZSEED = parse(Int, get(ENV, "ZSEED", "42")); const ZGAMMA = parse(Int, get(ENV, "ZGAMMA", "2"))
const S = parse(Int, get(ENV, "S", "10")); const ZEPS = parse(Float64, get(ENV, "ZEPS", "0.2")); const ZBETA = parse(Float64, get(ENV, "ZBETA", "0.4"))
const NX = parse(Int, get(ENV, "NX", "4")); const OUT = get(ENV, "OUT", "")
const GRB = Gurobi.Env()
opt() = optimizer_with_attributes(() -> Gurobi.Optimizer(GRB), "Threads" => 8, "OutputFlag" => 0)

"gen_zs.py 의 zs_instance 와 같은 규칙, Belief-DR"
function zs_instance_belief()
    if NET == "grid5x5"
        net = NG.generate_grid_network(5, 5; seed=42); intd = net.interdictable_arcs
    else
        gen = Dict("polska" => NG.generate_polska_network, "abilene" => NG.generate_abilene_network,
                   "nobel_us" => NG.generate_nobel_us_network, "sioux_falls" => NG.generate_sioux_falls_network)
        net0 = gen[NET](); intd = fill(true, length(net0.arcs))
        net = NG.RealWorldNetworkData(net0.name, net0.original_node_names, net0.nodes, net0.arcs, net0.N, intd, net0.arc_adjacency, net0.node_arc_incidence)
    end
    γ = ZGAMMA; Kz = length(net.arcs) - 1
    caps, _ = NG.generate_capacity_scenarios_factor_additive(length(net.arcs), S; interdictable_arcs=intd, seed=ZSEED, num_factors=5)
    w = round(0.5 * γ * median(caps[findall(intd[1:Kz]), :]); digits=4)
    Random.seed!(ZSEED); v = zeros(Kz, S)
    for k in 1:Kz, s in 1:S; v[k, s] = intd[k] ? (rand() < 0.75 ? 1.0 : 0.0) : 0.0; end
    td = make_true_dro_data(net, caps, fill(1.0 / S, S), 0.0, ZEPS; w=w, lambda_U=1e4, gamma=γ, beta=ZBETA, v_scenarios=v)
    nd0 = nz_from_true_dro(td)
    card = Tuple{Vector{Int},Int}[]
    if NET != "grid5x5"
        src = [i for i in 1:Kz if net.arcs[i][1] == "s"]; snk = [i for i in 1:Kz if net.arcs[i][2] == "t"]
        length(src) >= 2 && push!(card, (src, length(src) - 1)); length(snk) >= 2 && push!(card, (snk, length(snk) - 1))
    end
    nd0.meta[:omp_card] = card; nd0.meta[:network] = NET; nd0.meta[:w] = w
    ndz = nz_with_delta(nd0, Inf)
    nz_set_box!(ndz)
    return ndz
end

nd = zs_instance_belief()
@printf("[mibs_val] net %s seed %d γ %d S %d ε̃ %.2f β %.2f (Belief-DR: ε̂ 0, 결합 없음, 상자), 호 %d, w %.4f\n",
        NET, ZSEED, ZGAMMA, S, ZEPS, ZBETA, nd.nx, nd.meta[:w]); flush(stdout)

# x̄ 후보: 0 과 무작위 실행가능 점
okx(z) = sum(z) <= nd.gamma && all(nd.x_allowed[i] || z[i] == 0 for i in eachindex(z)) &&
         all(sum(z[i] for i in ix) <= rhs for (ix, rhs) in nd.meta[:omp_card])
rng = MersenneTwister(7); xs = [zeros(nd.nx)]
while length(xs) < NX
    z = zeros(nd.nx); for i in randperm(rng, nd.nx)[1:nd.gamma]; z[i] = 1.0; end
    okx(z) && push!(xs, z)
end
XS = get(ENV, "XS", "")       # 예: XS="4;5" 이면 x̄ = {4}, {5} 를 더 본다 (호 번호, 쉼표로 여러 호)
for tok in split(XS, ';'; keepempty=false)
    z = zeros(nd.nx); for i in parse.(Int, split(tok, ',')); z[i] = 1.0; end; push!(xs, z)
end
maxdiff = 0.0
NX == 0 && isempty(XS) && (xs = Vector{Float64}[])      # NX = 0 이고 XS 없음: 검증 없이 MPS·aux 만 쓴다
NX == 0 && !isempty(XS) && (xs = xs[2:end])
for xb in xs
    tk = @elapsed (rk = nz_kkt_value(nd, xb; optimizer=opt(), time_limit=parse(Float64, get(ENV, "KKT_TL", "600")), gap=1e-7, allow_no_incumbent=true))
    M = nz_mibs_model(nd; x_fixed=xb, optimizer=opt(), phi_optimizer=opt())
    set_optimizer_attribute(M.model, "MIPGap", 1e-7); set_time_limit_sec(M.model, 600.0)
    @objective(M.model, Max, sum(M.wvars) / M.k)
    tm = @elapsed optimize!(M.model)
    vm = objective_value(M.model); bm = objective_bound(M.model)
    global maxdiff = max(maxdiff, abs(vm - rk[:value]) / max(1.0, abs(rk[:value])))
    @printf("  x̄ = %-10s KKT(indicator) %.6f [bd %.6f, %s, %.1fs] | big-M MILP %.6f [bd %.6f, %s, %.1fs] | 차 %.2e\n",
            string(findall(>(0.5), xb)), rk[:value], rk[:bound], string(rk[:status]), tk, vm, bm, string(termination_status(M.model)), tm,
            vm - rk[:value]); flush(stdout)
end
@printf("[mibs_val] 고정 x̄ %d 개 최대 상대차 %.2e\n", length(xs), maxdiff)

if !isempty(OUT)
    W = nz_mibs_write(nd, OUT; phi_optimizer=opt())
    @printf("[mibs_val] 썼음 %s, %s: 하위 변수 %d (이진 %d), 하위 제약 %d, k = %d\n", W.mps, W.aux, W.nlower_vars, W.nbin_lower, W.nlower_cons, W.k)
end
