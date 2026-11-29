# zs_obbt_lab.jl (2026-11-29, 사용자 "오라킁 상한 ㄱ"): zero-sum oracle (nz_alpha_bnb) 상한 강화 실험실. 저장소 파일은 안 고침.
#   γ = 3 S = 20 Sioux Falls 시드 42 의 B&P 현재해 {43;52;72} 는 plain oracle 1 시간에 V ∈ [20.39, 22.06] 로 인증 못 함 (목표 상한 ≤ 21.44).
#   maxflow 판은 α 프리솔브 (nz_presolve_hU) 가 없어 α 76 좌표가 모두 [0, w] 상자에서 시작한다.
#   시험: 루트 RLT 완화 + 목적 ≥ T (인증 목표) 에서 각 α_i 의 최대·최소 (OBBT, Ryoo & Sahinidis 1996 의 optimality-based bound tightening).
#     목적 ≥ T 인 실행가능해는 완화에서도 목적 ≥ T 이므로, 줄인 상자 밖에는 V > T 인 점이 없다 → "V ≤ T 인가" 판정에 유효.
#   단계: (1) 루트 분리 → 루트 상한 z0, (2) OBBT 라운드 R 번 (상자 갱신 → RLT 재분리 → 루트 상한), (3) 선택: 줄인 상한 hU 로 nz_alpha_bnb (BNB_TL 초).
#   julia -t 16,1 zs_obbt_lab.jl   환경 변수 ROOT, NET, ZSEED, ZGAMMA, S, XS, LAMU, T (목표), R (라운드 3), NCOPY (병렬 LP 사본 14), BNB_TL (0 = 안 함)
root = get(ENV, "ROOT", "C:/Users/user/robust_bilevel_network_games")
using JuMP, Gurobi, Printf, LinearAlgebra, Random, Statistics
import MathOptInterface as MOI
include(joinpath(root, "nonzero_sum", "loc_tkp.jl")); include(joinpath(root, "nonzero_sum", "nz_omega.jl"))
isdefined(Main, :nz_alpha_bnb) || include(joinpath(root, "nonzero_sum", "nz_alpha_bnb.jl"))
include(joinpath(root, "network_generator.jl")); using .NetworkGenerator; const NG = NetworkGenerator
include(joinpath(root, "true_dro", "true_dro_data.jl"))
const NET = get(ENV, "NET", "sioux_falls"); const ZSEED = parse(Int, get(ENV, "ZSEED", "42")); const ZGAMMA = parse(Int, get(ENV, "ZGAMMA", "3"))
const ZEPS = 0.3; const ZBETA = 0.4; const ZDELTA = 0.1; const S = parse(Int, get(ENV, "S", "20"))
const LAMU = parse(Float64, get(ENV, "LAMU", "1e4")); const T = parse(Float64, get(ENV, "T", "21.44"))
const R = parse(Int, get(ENV, "R", "3")); const NCOPY = parse(Int, get(ENV, "NCOPY", "14")); const BNB_TL = parse(Float64, get(ENV, "BNB_TL", "0"))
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
nd, w = zs_instance(S, LAMU)
xb = zeros(nd.nx); for i in parse.(Int, split(get(ENV, "XS", "43,52,72"), ",")); xb[i] = 1.0; end
nh = nz_nh(nd)
@printf("zs_obbt_lab: net %s seed %d S %d γ %d x %s λᵁ %.0e w %.4f n_h %d, 목표 T %.4f, 라운드 %d, 사본 %d, 스레드 %d\n",
        NET, ZSEED, S, ZGAMMA, get(ENV, "XS", "43,52,72"), LAMU, w, nh, T, R, NCOPY, Threads.nthreads()); flush(stdout)

envs = _nz_envs(NCOPY + 1)
mk(env) = () -> (o = Gurobi.Optimizer(env); MOI.set(o, MOI.Silent(), true); MOI.set(o, MOI.RawOptimizerAttribute("Threads"), 1); o)
tb = @elapsed (Ps = [_nz_build_sep(nd, xb; optimizer=mk(envs[k])) for k in 1:NCOPY])
P1 = Ps[1]
tz = @elapsed (z0 = _nz_sep_solve!(P1; maxrounds=30))
α̂0 = value.(P1.O.v[:α])
@printf("루트: 상한 z0 = %.6f (%.1f s, 사본 구성 %.1f s), RLT 행 %d, α̂ 양수 좌표 %d 개 (합 %.4f)\n", z0, tz, tb, length(P1.allrows),
        count(α̂0 .> 1e-6), sum(α̂0)); flush(stdout)
OBJ = [objective_function(P.O.model) for P in Ps]; SENSE = objective_sense(P1.O.model)
function sync_rows!(Ps)   # 사본 1 의 RLT 행을 나머지 사본에 복사 (이미 있는 행은 건너뜀)
    for k in 2:length(Ps)
        P = Ps[k]; have = Set((r[1], r[6], r[2], r[3]) for r in P.allrows)
        for r in P1.allrows
            key = (r[1], r[6], r[2], r[3]); key in have && continue
            _nz_sep_add!(P, key...)
        end
    end
end
l = zeros(nh); u = copy(nd.hU)
for rnd in 1:R
    sync_rows!(Ps)
    for P in Ps; _nz_sep_set_box!(P, l, u); end
    cuts = [@constraint(P.O.model, OBJ[k] >= T) for (k, P) in enumerate(Ps)]
    lo = copy(l); hi = copy(u); infeas = Threads.Atomic{Int}(0); nlp = Threads.Atomic{Int}(0)
    tasks = Any[]
    t1 = @elapsed begin
        jobs = Channel{Tuple{Int,Bool}}(2nh); for i in 1:nh; put!(jobs, (i, true)); put!(jobs, (i, false)); end; close(jobs)
        for k in 1:NCOPY
            push!(tasks, Threads.@spawn begin
                P = Ps[k]; m = P.O.model; α = P.O.v[:α]
                for (i, ismax) in jobs
                    set_objective(m, ismax ? MAX_SENSE : MIN_SENSE, α[i])
                    optimize!(m); Threads.atomic_add!(nlp, 1)
                    st = termination_status(m)
                    if st == MOI.OPTIMAL
                        vv = objective_value(m)
                        ismax ? (hi[i] = min(u[i], vv + 1e-7 * max(1.0, abs(vv)))) : (lo[i] = max(l[i], vv - 1e-7 * max(1.0, abs(vv))))
                    elseif st == MOI.INFEASIBLE
                        Threads.atomic_add!(infeas, 1)
                    else
                        println("  LP 상태 ", st, " (α_", i, ismax ? " 최대" : " 최소", ") → 상자 그대로")
                    end
                end
            end)
        end
        foreach(wait, tasks)
    end
    for (k, P) in enumerate(Ps); delete(P.O.model, cuts[k]); set_objective(P.O.model, SENSE, OBJ[k]); end
    if infeas[] > 0
        @printf("라운드 %d: 목적 ≥ T 에서 완화 실행 불가능 (%d 번) → V ≤ T 인증 (%.1f s)\n", rnd, infeas[], t1); flush(stdout)
        break
    end
    nfix0 = count(hi .<= 1e-6); nshr = count(hi .< 0.99 .* u); nlo = count(lo .> 1e-6)
    global l = lo; global u = hi
    _nz_sep_set_box!(P1, l, u)
    tz = @elapsed (z = _nz_sep_solve!(P1; maxrounds=30))
    @printf("라운드 %d: LP %d 번 %.1f s. α 상한 0 이 된 좌표 %d / %d, 상한이 1%% 넘게 준 좌표 %d, 하한 > 0 좌표 %d, Σ상한 %.3f (w %.4f). 줄인 상자 루트 상한 %.6f (%.1f s, RLT 행 %d)\n",
            rnd, nlp[], t1, nfix0, nh, nshr, nlo, sum(u), w, z, tz, length(P1.allrows)); flush(stdout)
    big = sortperm(u; rev=true)[1:min(12, nh)]
    println("    상한 큰 좌표: ", join([@sprintf("%d:[%.3f,%.3f]", i, l[i], u[i]) for i in big if u[i] > 1e-6], " ")); flush(stdout)
end
if BNB_TL > 0
    ndr = nz_with_hU(nd, u)
    t = @elapsed (r = nz_alpha_bnb(ndr, xb; nworkers=Threads.nthreads() - 2, time_limit=BNB_TL, rel_gap=1e-4, target=T, envs=envs))
    @printf("줄인 상자 nz_alpha_bnb (target %.4f): V in [%.6f, %.6f], 노드 %d, %.1f s  → 판정 상한 max(T, UB) = %.6f\n", T, r[:LB], r[:UB], r[:nodes], t, max(T, r[:UB]))
end
