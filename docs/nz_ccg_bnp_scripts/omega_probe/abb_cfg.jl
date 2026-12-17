# abb_cfg.jl (2026-12-17, 사용자 "실험 먼저"): zero-sum α-B&B 의 노드당 비용을 기존 인자로 줄일 수 있는가.
#   기본 (child_rounds = 1), child_rounds = 0 (자식 노드에서 RLT 분리 안 함), defer_rows = true (마지막 분리 행을 자식으로 미뤄 노드당 LP 1 번)
#   막힌 점 셋에서 120 s 씩, target 없이. 인스턴스는 alt_lp.jl 의 zs_inst (표 판 설정). PC, julia -t 6,1 (worker 4).
root = "C:/Users/user/robust_bilevel_network_games"
using JuMP, Gurobi, Printf, LinearAlgebra, Random, Statistics
import MathOptInterface as MOI
include(joinpath(root, "nonzero_sum", "loc_tkp.jl")); include(joinpath(root, "nonzero_sum", "nz_omega.jl"))
include(joinpath(root, "nonzero_sum", "nz_alpha_bnb.jl"))
include(joinpath(root, "network_generator.jl")); using .NetworkGenerator; const NG = NetworkGenerator
include(joinpath(root, "true_dro", "true_dro_data.jl"))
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
pts = [("g2", "sioux_falls", 1, 2, 10, 0.2, [52, 73], 22.97, 22.98),
       ("g2", "nobel_us", 6, 2, 10, 0.2, [20, 34], 12.05, 12.17),
       ("g3S20", "sioux_falls", 1, 3, 20, 0.2, [14, 35, 73], 20.23, 20.24)]
cfgs = [("기본", (;)), ("child_rounds 0", (child_rounds=0,)), ("defer_rows", (defer_rows=true,))]
TL = parse(Float64, get(ENV, "TL", "120"))
for (grp, net, sd, γ, S, eps, xs, vl, vh) in pts
    nd = zs_inst(net, sd, γ, S, eps); xb = zeros(nd.nx); xb[xs] .= 1.0
    println("== $(net) s$(sd) $(grp) {$(join(xs, ";"))} 참값 [$(vl), $(vh)]"); flush(stdout)
    for (lab, kw) in cfgs
        r = nz_alpha_bnb(nd, xb; nworkers=4, time_limit=TL, verbose=false, kw...)
        n = r[:nodes]
        @printf("    %-15s 해 %.4f 상한 %.4f (루트 %.4f) | 노드 %d, 이완 %.1f s → 노드당 %.3f s | %.0f s\n",
                lab, r[:LB], r[:UB], r[:root_UB], n, r[:t_relax], r[:t_relax] / max(n, 1), r[:time]); flush(stdout)
    end
end
println("ABB_CFG DONE")
