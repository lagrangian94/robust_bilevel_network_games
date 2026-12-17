# alt_lp.jl (2026-12-17, 사용자 "실험 먼저"): zero-sum oracle 의 해 찾기 (하한 쪽).
#   orcl_compare 에서 abb 가 "위반 해를 못 찾아" 막힌 일곱 점 (P) 에서 교대 LP 를 돌린다.
#   zero-sum (θ = 0, ℓ = c) 에서 Ω 의 곱은 α × (r, d) 뿐이다 (WD 행은 θ = 0 이면 함의되는 행이라 뺌).
#     belief 단계: r, d 고정 → ζL = α r̂, ζF = α d̂ 가 선형 → α·ŷ·ȳ·쌍대에 대한 LP (정확, 하한)
#     α 단계: α 고정 → nz_eval_alpha! (정확, 하한), 해의 r, d 를 다음 belief 로
#   출발점 셋: 루트 LP (D = McCormick + 항등식 + 예산 행) 의 belief, 루트 LP 의 α, 명목 belief (r = d = 1/S).
#   PC, Gurobi 1 스레드, LP 만. 저장소 파일은 안 고침.
root = "C:/Users/user/robust_bilevel_network_games"
using JuMP, Gurobi, Printf, LinearAlgebra, Random, Statistics
import MathOptInterface as MOI
include(joinpath(root, "nonzero_sum", "loc_tkp.jl")); include(joinpath(root, "nonzero_sum", "nz_omega.jl"))
include(joinpath(root, "nonzero_sum", "nz_alpha_bnb.jl"))
include(joinpath(root, "network_generator.jl")); using .NetworkGenerator; const NG = NetworkGenerator
include(joinpath(root, "true_dro", "true_dro_data.jl"))
const GENV = Gurobi.Env()
grbo() = (o = Gurobi.Optimizer(GENV); MOI.set(o, MOI.RawOptimizerAttribute("Threads"), 1); MOI.set(o, MOI.Silent(), true); o)
lbv(v) = has_lower_bound(v) ? lower_bound(v) : 0.0
function mc!(m, z, a, b)
    aL, aU, bL, bU = lbv(a), upper_bound(a), lbv(b), upper_bound(b)
    @constraint(m, z >= aL * b + bL * a - aL * bL); @constraint(m, z >= aU * b + bU * a - aU * bU)
    @constraint(m, z <= aU * b + bL * a - aU * bL); @constraint(m, z <= aL * b + bU * a - aL * bU)
end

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

"루트 LP D (McCormick 네 행 + 항등식 + 예산 행 × 확률, WD 행 없음). 반환 (상한, α, r, d)"
function root_D(nd, xb)
    O = build_nz_omega(nd; optimizer=grbo, mode=:relax, weak_duality=false); m = O.model; v = O.v
    α, r, d, ζL, ζF = v[:α], v[:r], v[:d], v[:ζL], v[:ζF]
    nh, S, nW = nz_nh(nd), nd.S, size(nd.W, 1)
    for i in 1:nh, s in 1:S; mc!(m, ζL[i, s], α[i], r[s]); mc!(m, ζF[i, s], α[i], d[s]); end
    for i in 1:nh; @constraint(m, sum(ζL[i, s] for s in 1:S) == α[i]); @constraint(m, sum(ζF[i, s] for s in 1:S) == α[i]); end
    for l in 1:nW, s in 1:S
        @constraint(m, sum(nd.W[l, i] * ζL[i, s] for i in 1:nh if nd.W[l, i] != 0) <= nd.wvec[l] * r[s])
        @constraint(m, sum(nd.W[l, i] * ζF[i, s] for i in 1:nh if nd.W[l, i] != 0) <= nd.wvec[l] * d[s])
    end
    nz_set_objective!(O, nd, xb); optimize!(m)
    termination_status(m) == MOI.OPTIMAL || error("root_D: LP 상태 $(termination_status(m))")
    return objective_value(m), value.(α), value.(r), value.(d)
end

"belief 고정 LP: r, d 를 고정하고 ζ = α·(r̂, d̂) 를 정확히 건다. 반환 (값, α)"
function belief_step(nd, xb, rv, dv)
    O = build_nz_omega(nd; optimizer=grbo, mode=:relax, weak_duality=false); m = O.model; v = O.v
    α, r, d, ζL, ζF = v[:α], v[:r], v[:d], v[:ζL], v[:ζF]
    nh, S = nz_nh(nd), nd.S
    for s in 1:S
        fix(r[s], clamp(rv[s], lbv(r[s]), upper_bound(r[s])); force=true); fix(d[s], clamp(dv[s], lbv(d[s]), upper_bound(d[s])); force=true)
    end
    for i in 1:nh, s in 1:S
        @constraint(m, ζL[i, s] == α[i] * fix_value(r[s])); @constraint(m, ζF[i, s] == α[i] * fix_value(d[s]))
    end
    nz_set_objective!(O, nd, xb); optimize!(m)
    termination_status(m) == MOI.OPTIMAL || return (NaN, nothing)
    return objective_value(m), value.(α)
end

"α 고정 LP (저장소 nz_eval_alpha!). 반환 (값, r, d)"
function alpha_step(F, nd, a)
    z = nz_eval_alpha!(F, nd, a)
    isfinite(z) || return (NaN, nothing, nothing)
    return z, value.(F.v[:r]), value.(F.v[:d])
end

function alternate(nd, xb, F; r0=nothing, d0=nothing, a0=nothing, maxit=30, tol=1e-7)
    best = -Inf; hist = Float64[]; t0 = time(); r, d, a = r0, d0, a0; it = 0
    if a !== nothing
        z, r, d = alpha_step(F, nd, a); push!(hist, z); best = max(best, z)
    end
    while it < maxit
        it += 1
        z1, a = belief_step(nd, xb, r, d); isnan(z1) && break; push!(hist, z1)
        z2, r, d = alpha_step(F, nd, a); isnan(z2) && break; push!(hist, z2)
        zb = max(z1, z2); improved = zb > best + tol * max(1.0, abs(best)); best = max(best, zb)
        improved || break
    end
    return best, it, time() - t0, hist
end

# 그룹, 망, 시드, γ, S, 반지름, x̄, abb 가 찾은 해, 참값 구간 (orcl_compare (4) 의 P)
pts = [("g2", "grid5x5", 2, 2, 10, 0.3, [25, 37], 25.93, 26.45, 26.55),
       ("g2", "nobel_us", 6, 2, 10, 0.2, [20, 34], 11.67, 12.05, 12.17),
       ("g2", "sioux_falls", 1, 2, 10, 0.2, [52, 73], 22.67, 22.97, 22.98),
       ("g2", "sioux_falls", 2, 2, 10, 0.1, [11, 73], 13.72, 14.45, 14.6),
       ("g3S20", "abilene", 1, 3, 20, 0.2, [5, 8, 15], 7.3, 7.97, 8.37),
       ("g3S20", "nobel_us", 2, 3, 20, 0.2, [7, 20, 25], 10.85, 11.0, 11.0),
       ("g3S20", "sioux_falls", 1, 3, 20, 0.2, [14, 35, 73], 20.11, 20.23, 20.24)]
only = get(ENV, "ONLY", "")
for (grp, net, sd, γ, S, eps, xs, abb_lo, vl, vh) in pts
    tag = "$(net) s$(sd) $(grp) $(join(xs, ";"))"
    (isempty(only) || occursin(only, tag)) || continue
    nd = zs_inst(net, sd, γ, S, eps); xb = zeros(nd.nx); xb[xs] .= 1.0
    hUp, _ = nz_presolve_hU(nd, xb); ndg = nz_with_hU(nd, hUp)
    t = time(); ub, a_r, r_r, d_r = root_D(ndg, xb); troot = time() - t
    F = nz_build_fixed_alpha(ndg, xb; optimizer=grbo)
    @printf("%-34s 참값 [%.4f, %.4f] abb 해 %.4f | 루트 D 상한 %.4f (%.1f s, 열린 α %d)\n",
            tag, vl, vh, abb_lo, ub, troot, count(>(1e-9), hUp))
    nominal = fill(1.0 / S, S)
    for (lab, kw) in (("루트 belief", (r0=r_r, d0=d_r)), ("루트 α", (a0=a_r,)), ("명목 belief", (r0=nominal, d0=nominal)))
        best, it, tt, hist = alternate(ndg, xb, F; kw...)
        first2 = join([@sprintf("%.4f", h) for h in hist[1:min(4, end)]], " → ")
        @printf("    %-12s 최선 %.4f (참값 하한 대비 %+.2f%%, abb 해 대비 %+.2f%%) 반복 %d, %.1f s | %s%s\n",
                lab, best, 100 * (best - vl) / abs(vl), 100 * (best - abb_lo) / abs(abb_lo), it, tt, first2, length(hist) > 4 ? " …" : "")
        best > vh + 1e-6 * max(1, abs(vh)) && println("    !! 최선이 참값 상한보다 큼 (인스턴스가 다르거나 LP 가 하한이 아님)")
        flush(stdout)
    end
end
println("ALT_LP DONE")
