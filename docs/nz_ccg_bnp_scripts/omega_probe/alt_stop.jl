# alt_stop.jl (2026-12-18, 사용자 "임시로 해바"): ipopt_stop (판정이 나면 Ipopt 도 바로 멈춤) 확인.
#   alt_bnb.jl 의 일곱 점과 같은 조건 (worker 4, 90 s, PC, 표 판 목표). alt_lp = true 에 ipopt_stop = true. false 판은 alt_bnb.log 에 있어 다시 돌리지 않음.
root = "C:/Users/user/robust_bilevel_network_games"
using JuMP, Gurobi, Printf, LinearAlgebra, Random, Statistics
import MathOptInterface as MOI
include(joinpath(root, "nonzero_sum", "loc_tkp.jl")); include(joinpath(root, "nonzero_sum", "nz_omega.jl"))
include(joinpath(root, "nonzero_sum", "nz_alpha_bnb.jl"))
include(joinpath(root, "network_generator.jl")); using .NetworkGenerator; const NG = NetworkGenerator
include(joinpath(root, "true_dro", "true_dro_data.jl"))

"gen_zs.py 의 zs_instance 와 같은 규칙. 표 판 (srv_zs_rad_queue.sh) 설정: MODEL coupled, ZEPS = r, ZDELTA = r/3, ZBOX 1, β 0.4, λᵁ 1e4"
function zs_inst(NET, ZSEED, γ, S, ZEPS; lamU=1e4, ZBETA=0.4, ZDELTA=ZEPS / 3)
    if NET == "grid5x5"
        net = NG.generate_grid_network(5, 5; seed=42); intd = net.interdictable_arcs
    else
        gen = Dict("polska" => NG.generate_polska_network, "abilene" => NG.generate_abilene_network,
                   "nobel_us" => NG.generate_nobel_us_network, "sioux_falls" => NG.generate_sioux_falls_network)
        net0 = gen[NET](); intd = fill(true, length(net0.arcs))
        net = NG.RealWorldNetworkData(net0.name, net0.original_node_names, net0.nodes, net0.arcs, net0.N, intd, net0.arc_adjacency, net0.node_arc_incidence)
    end
    Kz = length(net.arcs) - 1
    caps, _ = NG.generate_capacity_scenarios_factor_additive(length(net.arcs), S; interdictable_arcs=intd, seed=ZSEED, num_factors=5)
    w = round(0.5 * γ * median(caps[findall(intd[1:Kz]), :]); digits=4)
    Random.seed!(ZSEED); v = zeros(Kz, S)
    for k in 1:Kz, s in 1:S; v[k, s] = intd[k] ? (rand() < 0.75 ? 1.0 : 0.0) : 0.0; end
    td = make_true_dro_data(net, caps, fill(1.0 / S, S), ZEPS, ZEPS; w=w, lambda_U=lamU, gamma=γ, beta=ZBETA, v_scenarios=v)
    return nz_set_box!(nz_with_delta(nz_from_true_dro(td), ZDELTA))
end

# 망, 시드, γ, S, 반지름, x̄, 목표 (표 판 호출), 표 판 abb 해 (그 호출), 참값 하한, 참값 상한
pts = [("grid5x5", 2, 2, 10, 0.3, [25, 37], 26.24, 25.93, 26.45, 26.55),
       ("nobel_us", 6, 2, 10, 0.2, [20, 34], 11.77, 11.67, 12.05, 12.17),
       ("sioux_falls", 1, 2, 10, 0.2, [52, 73], 22.76, 22.67, 22.97, 22.98),
       ("sioux_falls", 2, 2, 10, 0.1, [11, 73], 14.15, 14.38, 14.45, 14.60),
       ("abilene", 1, 3, 20, 0.2, [5, 8, 15], 7.61, 7.30, 7.97, 8.37),
       ("nobel_us", 2, 3, 20, 0.2, [7, 20, 25], 10.97, 10.97, 11.00, 11.00),
       ("sioux_falls", 1, 3, 20, 0.2, [14, 35, 73], 20.15, 20.11, 20.23, 20.24)]
const TL = parse(Float64, get(ENV, "AB_TL", "90")); const NW = parse(Int, get(ENV, "AB_NW", "4"))
println("oracle = 저장소 nz_alpha_bnb, alt_lp = true, ipopt_stop = true (false 판은 alt_bnb.log 의 alt_lp=true 줄), worker $NW, 시간 $TL s, Julia 스레드 $(Threads.nthreads())")
let nd = zs_inst("grid5x5", 2, 2, 10, 0.3); xb = zeros(nd.nx); xb[[25, 37]] .= 1.0
    for st in (true,); nz_alpha_bnb(nd, xb; nworkers=NW, time_limit=8.0, verbose=false, alt_lp=true, ipopt_stop=st); end
end
for (net, sd, γ, S, eps, xs, tg, abb_lo, vl, vh) in pts
    tag = "$(net) s$(sd) g$(γ) S$(S) $(join(xs, ";"))"
    nd = zs_inst(net, sd, γ, S, eps); xb = zeros(nd.nx); xb[xs] .= 1.0
    @printf("== %-32s 목표 %.2f, 참값 [%.2f, %.2f]\n", tag, tg, vl, vh)
    for st in (true,)
        r = nz_alpha_bnb(nd, xb; nworkers=NW, time_limit=TL, target=tg, verbose=false, alt_lp=true, ipopt_stop=st)
        dec = r[:LB] >= tg ? "해 ≥ 목표 (위반)" : r[:UB] <= tg ? "상한 ≤ 목표" : "판정 못 함"
        @printf("   ipopt_stop=%-5s %6.1f s  %-16s 해 %.4f 상한 %.4f 노드 %5d ipopt %d | climb %.1f s\n",
                string(st), r[:time], dec, r[:LB], r[:UB], r[:nodes], r[:ipopt_calls], r[:t_alt])
        r[:LB] > vh + 1e-6 * max(1, abs(vh)) && println("   !! 해가 참값 상한보다 큼")
        flush(stdout)
    end
end
println("ALT_STOP DONE")
