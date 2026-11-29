# zs_abb_knobs_lab.jl (2026-11-29, 사용자 "오라킁 상한 ㄱ"): zero-sum oracle (nz_alpha_bnb) 의 기존 인자 조합을 같은 고정 x̄ 에서 비교. 저장소 파일은 안 고침.
#   기본 인자는 입지 (비제로섬) S = 20 에서 맞춘 값 (tune_abb.jl). 최대흐름 차단에서도 맞는지 본다.
#   시험점 기본 = γ = 3 S = 20 Sioux Falls 시드 42 의 B&P 현재해 {43;52;72} (plain 1 시간 V ∈ [20.39, 22.06], 인증 목표 상한 ≤ 21.44).
#   julia -t 16,1 zs_abb_knobs_lab.jl   환경 변수 ROOT, NET, ZSEED, ZGAMMA, S, XS, LAMU, T (target, 0 이면 안 줌), TLIM, KW ("branch_score=:weighted,dive_max=0" 식)
#   MODE = plain (nz_alpha_bnb, 기본) | dr (nz_alpha_bnb_dr, KW 에 range_lp=false 필수: zero-sum 은 꼭짓점 범위 전제가 깨짐)
#   PATCH = 파일 경로면 nz_alpha_bnb 를 재정의한 실험 판을 include (기본 "" = 저장소 판)
root = get(ENV, "ROOT", "C:/Users/user/robust_bilevel_network_games")
using JuMP, Gurobi, Printf, LinearAlgebra, Random, Statistics
import MathOptInterface as MOI
include(joinpath(root, "nonzero_sum", "loc_tkp.jl")); include(joinpath(root, "nonzero_sum", "nz_omega.jl"))
isdefined(Main, :nz_alpha_bnb) || include(joinpath(root, "nonzero_sum", "nz_alpha_bnb.jl"))
isdefined(Main, :nz_alpha_bnb_dr) || include(joinpath(root, "nonzero_sum", "nz_alpha_bnb_dr.jl"))
const MODE = get(ENV, "MODE", "plain"); MODE in ("plain", "dr") || error("MODE = plain | dr")
const PATCH = get(ENV, "PATCH", ""); isempty(PATCH) || include(PATCH)
include(joinpath(root, "network_generator.jl")); using .NetworkGenerator; const NG = NetworkGenerator
include(joinpath(root, "true_dro", "true_dro_data.jl"))
const NET = get(ENV, "NET", "sioux_falls"); const ZSEED = parse(Int, get(ENV, "ZSEED", "42")); const ZGAMMA = parse(Int, get(ENV, "ZGAMMA", "3"))
const ZEPS = 0.3; const ZBETA = 0.4; const ZDELTA = 0.1; const S = parse(Int, get(ENV, "S", "20"))
const LAMU = parse(Float64, get(ENV, "LAMU", "1e4")); const T = parse(Float64, get(ENV, "T", "21.44")); const TLIM = parse(Float64, get(ENV, "TLIM", "300"))
function zs_instance(S, lamU)   # gen_zs.py 와 같은 규칙 (zs_orcl_g_check.jl 과 같음)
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
    td = make_true_dro_data(net, caps, fill(1.0 / S, S), ZEPS, ZEPS; w=w, lambda_U=lamU, gamma=γ, beta=ZBETA, v_scenarios=v)
    return nz_with_delta(nz_from_true_dro(td), ZDELTA), w
end
function parse_kw(s)
    kv = Pair{Symbol,Any}[]
    for t in split(s, ","; keepempty=false)
        a, b = split(t, "=")
        v = b == "true" ? true : b == "false" ? false : startswith(b, ":") ? Symbol(b[2:end]) : occursin(r"^-?[0-9]+$", b) ? parse(Int, b) : parse(Float64, b)
        push!(kv, Symbol(strip(a)) => v)
    end
    return (; kv...)
end
nd, w = zs_instance(S, LAMU)
xb = zeros(nd.nx); for i in parse.(Int, split(get(ENV, "XS", "43,52,72"), ",")); xb[i] = 1.0; end
kw = parse_kw(get(ENV, "KW", ""))
@printf("zs_abb_knobs_lab: MODE %s net %s seed %d S %d γ %d x %s λᵁ %.0e w %.4f, T %s, TLIM %.0f, KW %s, PATCH %s, 스레드 %d\n", MODE, NET, ZSEED, S, ZGAMMA,
        get(ENV, "XS", "43,52,72"), LAMU, w, T > 0 ? string(T) : "없음", TLIM, string(kw), isempty(PATCH) ? "없음" : basename(PATCH), Threads.nthreads()); flush(stdout)
t = @elapsed (r = MODE == "plain" ?
    nz_alpha_bnb(nd, xb; nworkers=Threads.nthreads() - 2, time_limit=TLIM, rel_gap=1e-4, target=(T > 0 ? T : nothing), log_every=60.0, kw...) :
    nz_alpha_bnb_dr(nd, xb; nworkers=Threads.nthreads() - 1, time_limit=TLIM, rel_gap=1e-4, target=(T > 0 ? T : nothing), log_every=60.0, kw...))
@printf("RESULT knobs MODE=%s KW=%s V in [%.6f, %.6f] 노드 %d root_UB %.6f t_relax %.0f t_eval %.0f ipopt %d %.1f s\n", MODE, get(ENV, "KW", ""), r[:LB], r[:UB], r[:nodes],
        get(r, :root_UB, NaN), get(r, :t_relax, NaN), get(r, :t_eval, NaN), get(r, :ipopt_calls, -1), t)
