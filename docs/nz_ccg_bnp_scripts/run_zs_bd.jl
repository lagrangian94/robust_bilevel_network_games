"""
run_zs_bd.jl — zero-sum 네트워크 차단을 Algorithm alg:benders (nz_belief_menu_benders) 로 푼다 (2026-12-04, 사용자 "반지름 세 값", "둘 다 진행").

왜 이 판인가: 지금까지 zero-sum Benders 는 true_dro 쪽 구현 (run_nig_coupled_scaling.jl, min-cut VI) 이었는데 그 구현에는
  볼마다 상자 (|q_s − q̂_s| ≤ ε/√S) 가 없다. 반지름 세 값 표는 가치 실험 main3 와 같은 집합 (TV ∩ 상자, δ = r/3) 이라,
  입지 Benders (run_loc_tkp.jl) 와 같은 nz_belief_menu_benders 를 zero-sum 인스턴스에 그대로 쓴다. 두 게임의 Benders 가 같은 구현이 된다.
인스턴스: gen_zs.py 의 zs_instance 와 같은 규칙 (아래 함수는 그 사본, 바꿀 때 둘 다 바꿀 것). 머리 줄의 w 로 B&P 로그와 대조한다.
설정: 입지 Benders 와 같음 (허용오차 0.5%, oracle gap 1e-3, local cut 먼저 60 s, belief cut 켬), 다만
  - oracle = nz_alpha_bnb (bnb = :legacy). zero-sum B&P 의 ZORCL = plain 과 같은 α-B&B. nz_alpha_bnb_dr 의 꼭짓점 LP 범위는 최대흐름에서 틀린다 (gen_zs.py (7b)).
  - 반응 정의역 프리솔브 끔. zero-sum B&P 의 plain oracle 도 쓰지 않는다.
환경 변수: NET abilene, ZSEED 42, ZGAMMA 2, S 10, ZEPS 0.3, ZBETA 0.4, ZDELTA 0.1, ZBOX 0, LAMU 1e4, TL 3600, ZB_WORKERS 11
실행: julia -t 12,1 --project=<저장소> docs/nz_ccg_bnp_scripts/run_zs_bd.jl
"""
root = "C:/Users/user/robust_bilevel_network_games"
using JuMP, Gurobi, Printf, LinearAlgebra, Random, Statistics
import MathOptInterface as MOI
const GRB_ENV = Gurobi.Env()
GRB() = Gurobi.Optimizer(GRB_ENV)
include(joinpath(root, "nonzero_sum", "loc_tkp.jl")); include(joinpath(root, "nonzero_sum", "nz_omega.jl"))
include(joinpath(root, "nonzero_sum", "nz_kkt_eval.jl")); include(joinpath(root, "nonzero_sum", "nz_benders.jl"))
isdefined(Main, :nz_alpha_bnb) || include(joinpath(root, "nonzero_sum", "nz_alpha_bnb.jl"))
include(joinpath(root, "network_generator.jl")); using .NetworkGenerator; const NG = NetworkGenerator
include(joinpath(root, "true_dro", "true_dro_data.jl"))
envf(k, d) = get(ENV, k, d)
const NET = envf("NET", "abilene"); const ZSEED = parse(Int, envf("ZSEED", "42")); const ZGAMMA = parse(Int, envf("ZGAMMA", "2"))
const S = parse(Int, envf("S", "10"))
const ZEPS = parse(Float64, envf("ZEPS", "0.3")); const ZBETA = parse(Float64, envf("ZBETA", "0.4")); const ZDELTA = parse(Float64, envf("ZDELTA", "0.1"))
const ZBOX = envf("ZBOX", "0"); ZBOX in ("0", "1") || error("run_zs_bd: ZBOX = 0 | 1")
const LAMU = parse(Float64, envf("LAMU", "1e4")); const TL = parse(Float64, envf("TL", "3600")); const nw = parse(Int, envf("ZB_WORKERS", "11"))
GRBK() = (o = Gurobi.Optimizer(GRB_ENV); MOI.set(o, MOI.Silent(), true); MOI.set(o, MOI.RawOptimizerAttribute("Threads"), nw); o)

"gen_zs.py 의 zs_instance 사본 (run_nig_coupled_scaling.jl·zsi10.jl 과 같은 규칙: grid5x5 구조는 seed 42 고정, 용량·v 는 ZSEED)"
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
    nd0.meta[:omp_card] = card; nd0.meta[:network] = NET; nd0.meta[:w] = w; nd0.meta[:K] = 1; nd0.meta[:nB] = nd0.nx
    ndz = nz_with_delta(nd0, ZDELTA)
    ZBOX == "1" && nz_set_box!(ndz)
    return ndz, td
end
zs_xstr(z) = "{" * join(string.(findall(>(0.5), z)), ";") * "}"

nd, _ = zs_instance(S, LAMU)
@printf("  [zero-sum Benders] net %s, seed %d, S %d, 호 %d (차단 가능 %d), γ %d, w %.4f, ε̂ = ε̃ = %.2f, β %.2f, δ %.3f, 상자 %s, λᵁ %.1e, 카디널리티 %s, TL %.0fs, workers %d, 스레드 %d\n",
        NET, ZSEED, nd.S, nd.nx, count(nd.x_allowed), nd.gamma, nd.meta[:w], ZEPS, ZBETA, ZDELTA, haskey(nd.meta, :box) ? "켬" : "끔", LAMU,
        string([(length(a), b) for (a, b) in nd.meta[:omp_card]]), TL, nw, Threads.nthreads())
flush(stdout)
t0 = time()
res = nz_belief_menu_benders(nd; optimizer=GRB, tol=5e-3, oracle=:alpha_bnb, bnb=:legacy, oracle_gap=1e-3, nworkers=nw, time_limit=TL, max_iter=10^7,
                             local_first=true, local_time=60.0, bnb_kw=(ipopt_time=120.0,), verbose=true, global_optimizer=GRBK, belief_cuts=true)
gap = abs(res[:UB] - res[:LB]) / max(1.0, abs(res[:UB]))
@printf("RESULT zs_bd net=%s seed=%d gamma=%d eps=%.2f beta=%.2f delta=%.3f box=%s lamU=%.0e status=%s x=%s LB=%.6f UB=%.6f gap=%.2e iters=%d global=%d local=%s menu=%s time=%.1f\n",
        NET, ZSEED, ZGAMMA, ZEPS, ZBETA, ZDELTA, ZBOX, LAMU, res[:status], zs_xstr(res[:x]), res[:LB], res[:UB], gap,
        res[:iters], res[:oracle_calls], string(get(res, :local_cuts, "-")), string(get(res, :menu_size, "-")), time() - t0)
flush(stdout)
