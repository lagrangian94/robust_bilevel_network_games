# zsi10.jl (2026-12-02, ledger entry 5, speed-up) = zsi9.jl + evaluation reuse: ZI_REUSE=<tag> reads eval_<net>_s<seed>.csv of that config (same draws, seed 9595)
#   and, for a decision found there, takes JK, JD, JU1.0, JU0.75, JU0.0 from it and computes only the other rho; other decisions as before.  The decision stage is unchanged.
# zsi9.jl (2026-12-02, ledger entry 5) = zsi8.jl + deterministic tie rule: among decisions whose model value is within tau = 1e-6 max(1, |v|) of the best, the lowest expected flow
#   under q̂ (M0 = mean of the scenario flows at the follower's pessimistic response at belief q̂), then the smallest label.  Applied to N, D (enumeration) and to the screening and
#   selection of B, C (a decision that can still tie is searched until it exceeds the best by tau if its key is smaller).  vn and sel files get a column M0.
# zsi8.jl (2026-12-02, ledger entry 4) = zsi7.jl with the output folder moved out of the scratchpad (true_dro/factor_5/logs/zsi/<tag>/); nothing else changed.
# zsi7.jl (2026-11-19 밤, ledger entry 3) = zsi6.jl + the Gurobi fallback opens its env only for that cost and frees it right after, and retries a failed env start (WLS license 926906, 2 sessions).
# zsi6.jl (2026-11-19 저녁, ledger entry 2) = zsi5.jl + if the rebuilt HiGHS models fail too, this one cost is computed with Gurobi (OPTG), then back to HiGHS.  zsi5.jl (2026-11-19 저녁, ledger entry 2) = zsi4.jl + rebuild of the response models when an LP fails after the retry (cost in the evaluation).  zsi4.jl (2026-11-19 오후, ledger entry 2) = zsi2.jl + (i) the source-sink rule of the exact runs on the decisions (okx) + (ii) solve!: on a HiGHS failure (OTHER_ERROR, seen in 10 of 25
#   evaluations of config main at beliefs with tiny entries) attach a fresh solver and solve once more; still an error if that fails.  zsi2.jl: (= zsi.jl of the original session + world D in the evaluation + output folder of the forked session): zero-sum network interdiction, the value analysis in the frame of the location game (ledger docs/zs_interdiction_config_log.md, entry 1).
#   Instance = network x seed, generated exactly as true_dro/factor_5/oos_coupled_eval.jl (factor_additive k = 5, w = 0.5 gamma median, v ~ Bernoulli(0.75), S = 10, budget 2 arcs).
#   Leader: interdict two arcs x.  Follower: recovery h >= 0 (sum h <= w) chosen under his belief d to maximize the expected max flow; ties are broken against the leader
#   (among the belief-optimal h, the one with the largest average max flow).  Leader's cost = CVaR_beta (upper tail) of the scenario max flows under the truth a.
#   Sets (same rule as the location game, ledger 4.24 there): U(r) = {TV(pi, q̂) <= r, |pi_s - q̂_s| <= r / sqrt(S)} (ZI_BOX = 0 drops the box).
#   Models, decision by FULL enumeration of the pairs of interdictable arcs:
#     N    argmin V0(x) = CVaR_q̂[Z(x, q̂)]                                              exact
#     D_r  argmin V_D(x) = max_{a in U(r)} CVaR_a[Z(x, q̂)]                              exact (LP)
#     B_r  argmin V_B(x) = max_{d in U(r)} CVaR_q̂[Z(x, d)]                              point search over d (lower bound)
#     C_r  argmin V_C(x) = max_{a, d in U(r), TV(a, d) <= delta} CVaR_a[Z(x, d)]         max over a is an LP, point search over d (lower bound); delta = r * ZI_DFRAC or ZI_DELTA
#   B and C: every decision is screened with a valid lower bound (V0 for B, the value at d = q̂ for C) against the best found value; the search of a decision stops as soon as
#   it reaches the best found value; a decision that finishes below it gets the pair moves; the final choice is validated with a deeper search (new points) and the selection
#   is repeated with the corrected value if the deep search raises it (at most 3 rounds).
#   Stage ZI_STAGE = dec: writes vn_<net>_s<seed>.csv (all decisions), sel_<net>_s<seed>.csv (model, x, value).
#   Stage ZI_STAGE = eval: evaluation of the stored decisions on the gamma-zeta grid of the location game (zsW.jl): draw alpha = max(gamma (1 + zeta z), 0.01), p ~ Dir(alpha), p2 likewise;
#     world K: truth q̂, belief p;  world D (zsi2.jl): truth p, belief q̂;  world U(rho): truth p, belief rho p + (1 - rho) p2.
#     Writes eval_<net>_s<seed>.csv (seed,gamma,zeta,m,x,JK,JD,JU<rho>...) and dec_<net>_s<seed>.csv.  K, D and U(1) give the decomposition belief only / truth only / both.
#   Env: ZI_NET, ZI_SEED, ZI_STAGE, ZI_TAG (output folder zsi/<tag>), ZI_RADII, ZI_BOX, ZI_DFRAC, ZI_DELTA, ZI_BETA, ZI_SOLVER = highs | gurobi, ZI_EXTRA (extra Coupled models "label:r:delta,...").
root = "C:/Users/user/robust_bilevel_network_games"
const SPO = "C:/Users/user/robust_bilevel_network_games/true_dro/factor_5/logs/zsi/"     # zsi8.jl: durable output folder (the scratchpad of zsi7.jl was cleaned)
using JuMP, Printf, Statistics, Random, Distributions, LinearAlgebra
E(k, d) = get(ENV, k, d)
const SOLVER = E("ZI_SOLVER", "highs")
if SOLVER == "gurobi"
    using Gurobi
    const GRB_ENV = Gurobi.Env()
    OPT() = (o = Gurobi.Optimizer(GRB_ENV); MOI.set(o, MOI.Silent(), true); MOI.set(o, MOI.RawOptimizerAttribute("Threads"), 1); o)
elseif SOLVER == "highs"
    using HiGHS
    OPT() = (o = HiGHS.Optimizer(); MOI.set(o, MOI.Silent(), true); MOI.set(o, MOI.RawOptimizerAttribute("threads"), 1); o)
else
    error("ZI_SOLVER = highs | gurobi")
end
"solve m; if the solver does not report OPTIMAL, attach a fresh solver instance (the model is copied into it, nothing of the earlier solves is kept) and solve once more (zsi4.jl;
 clearing HiGHS's basis alone, zsi3.jl, did not help).  Returns true if OPTIMAL."
const NRETRY = Ref(0)
function solve!(m, opt=OPT)
    optimize!(m); termination_status(m) == MOI.OPTIMAL && return true
    set_optimizer(m, opt); NRETRY[] += 1; optimize!(m)
    return termination_status(m) == MOI.OPTIMAL
end
include(joinpath(root, "network_generator.jl"))
using .NetworkGenerator
const NET = ENV["ZI_NET"]; const SEED = parse(Int, ENV["ZI_SEED"]); const STAGE = E("ZI_STAGE", "dec"); const TAG = E("ZI_TAG", "main")
const RADII = parse.(Float64, split(E("ZI_RADII", "0.1,0.2,0.3"), ",")); const BOX = E("ZI_BOX", "1") == "1"; const DFRAC = parse(Float64, E("ZI_DFRAC", string(1 / 3)))
const DELTA = E("ZI_DELTA", "") == "" ? nothing : parse(Float64, ENV["ZI_DELTA"]); const β = parse(Float64, E("ZI_BETA", "0.4"))
const NPT = parse(Int, E("ZI_NPT", "30")); const NDEEP = parse(Int, E("ZI_NDEEP", "300")); const XMAX = parse(Int, E("ZI_XMAX", "0"))
const EXTRA = [(String(f[1]), parse(Float64, f[2]), parse(Float64, f[3])) for f in (split(t, ":") for t in split(E("ZI_EXTRA", ""), ",") if !isempty(t))]
const NETS = ["grid5x5", "polska", "sioux_falls", "abilene", "nobel_us"]; const OUT = SPO * TAG * "/"; mkpath(OUT)
t0 = time()
# ---- instance (copied from true_dro/factor_5/oos_coupled_eval.jl)
function make_network(name)
    if name == "grid5x5"
        net = generate_grid_network(5, 5; seed=42)
        return net, 2, net.interdictable_arcs
    end
    gen = Dict("polska" => generate_polska_network, "abilene" => generate_abilene_network, "nobel_us" => generate_nobel_us_network, "sioux_falls" => generate_sioux_falls_network)
    net = gen[name]()
    intd_arcs = fill(true, length(net.arcs))
    net = RealWorldNetworkData(net.name, net.original_node_names, net.nodes, net.arcs, net.N, intd_arcs, net.arc_adjacency, net.node_arc_incidence)
    return net, 2, intd_arcs
end
function make_instance(name, seed; S=10)
    net, γ, intd_arcs = make_network(name)
    num_arcs = length(net.arcs) - 1
    caps, _ = generate_capacity_scenarios_factor_additive(length(net.arcs), S; interdictable_arcs=intd_arcs, seed=seed, num_factors=5)
    intd_idx = findall(intd_arcs[1:num_arcs])
    w = round(0.5 * γ * median(caps[intd_idx, :]); digits=4)
    Random.seed!(seed)
    v = zeros(num_arcs, S)
    for k in 1:num_arcs, s in 1:S
        v[k, s] = intd_arcs[k] ? (rand() < 0.75 ? 1.0 : 0.0) : 0.0
    end
    return net, caps, v, w, intd_idx
end
net, caps, vmat, wbud, INTD = make_instance(NET, SEED); const S = size(caps, 2); const q = fill(1 / S, S)
const na = length(net.arcs); const num_arcs = na - 1; const dummy = findfirst(a -> a == ("t", "s"), net.arcs); dummy == na || error("the dummy arc is not the last arc")
"source-sink rule of the exact runs (true_dro/factor_5/run_nig_coupled_scaling.jl make_ss_cut, belief_menu_benders.jl): not all source arcs and not all sink arcs at once, except grid5x5 (zsi4.jl; ZI_SSCUT = 0 drops it)"
const SRC = [i for i in 1:num_arcs if net.arcs[i][1] == "s"]; const SNK = [i for i in 1:num_arcs if net.arcs[i][2] == "t"]
const SSCUT = E("ZI_SSCUT", "1") == "1" && NET != "grid5x5"
okx(x) = !SSCUT || ((length(SRC) < 2 || count(in(x), SRC) <= length(SRC) - 1) && (length(SNK) < 2 || count(in(x), SNK) <= length(SNK) - 1))
const XS = [(i, j) for (ii, i) in enumerate(INTD) for j in INTD[ii+1:end] if okx((i, j))]; const LAB = ["$(i);$(j)" for (i, j) in XS]; const IDX = Dict(LAB[k] => k for k in eachindex(LAB))
function cvar(Z, p)
    ord = sortperm(Z; rev=true); cap = p ./ (1 - β); rest = 1.0; val = 0.0
    for s in ord; m = min(cap[s], rest); val += m * Z[s]; rest -= m; rest <= 1e-12 && break; end
    return val
end
# ---- follower: belief-optimal recovery with the tie broken against the leader; returns the scenario max flows
function build_resp(opt=OPT)
    function base()
        m = Model(opt); @variable(m, h[1:num_arcs] >= 0); @variable(m, y[1:na, 1:S] >= 0); @constraint(m, sum(h) <= wbud)
        for k in 1:S; @constraint(m, net.N * y[:, k] .== 0.0); end
        cap = [@constraint(m, y[a, k] - h[a] <= caps[a, k]) for a in 1:num_arcs, k in 1:S]
        return m, h, y, cap
    end
    mA, hA, yA, cA = base(); mB, hB, yB, cB = base()
    cop = @constraint(mB, sum(q[k] * yB[dummy, k] for k in 1:S) >= -1e30); @objective(mB, Max, sum(yB[dummy, k] for k in 1:S) / S)
    cur = Ref((0, 0))
    function setx!(x)
        for a in (cur[]..., x...), k in 1:S
            a == 0 && continue
            r = caps[a, k] * (1.0 - (a in x ? vmat[a, k] : 0.0)); set_normalized_rhs(cA[a, k], r); set_normalized_rhs(cB[a, k], r)
        end
        cur[] = x; return nothing
    end
    "fix the belief: solves the follower's problem and restricts the tie-break model to his optimal recoveries"
    function setbelief!(d)
        @objective(mA, Max, sum(d[k] * yA[dummy, k] for k in 1:S)); solve!(mA, opt) || error("response LP: $(termination_status(mA))")
        vv = objective_value(mA); for k in 1:S; set_normalized_coefficient(cop, yB[dummy, k], d[k]); end; set_normalized_rhs(cop, vv - 1e-7 * max(1.0, abs(vv)))
        return nothing
    end
    "scenario max flows at the belief-optimal recovery that maximizes sum_s omega_s flow_s (the small uniform weight makes every scenario's flow maximal given h)"
    function tie(ω)
        @objective(mB, Max, sum((ω[k] + 1e-3 / S) * yB[dummy, k] for k in 1:S)); solve!(mB, opt) || error("tie-break LP: $(termination_status(mB))")
        return [value(yB[dummy, k]) for k in 1:S]
    end
    return setx!, setbelief!, tie
end
const RESP = Ref{Any}(build_resp()); const NREBUILD = Ref(0); const NGRB = Ref(0)
using Gurobi
const GENV = Ref{Any}(nothing)
"zsi7.jl: Gurobi env for one fallback cost.  The WLS license 926906 allows 2 sessions at a time, so a failed env start is retried every 30 s for up to 30 tries (then the error stops the run)"
function genv()
    for t in 1:30
        try
            return Gurobi.Env()
        catch e
            t == 30 && rethrow(); println("Gurobi env start failed (try $t), waiting 30 s: ", sprint(showerror, e)[1:min(end, 150)]); flush(stdout); sleep(30)
        end
    end
end
OPTG() = (GENV[] === nothing && (GENV[] = genv()); o = Gurobi.Optimizer(GENV[]); MOI.set(o, MOI.Silent(), true); MOI.set(o, MOI.RawOptimizerAttribute("Threads"), 1); o)
setx!(x) = RESP[][1](x); setbelief!(d) = RESP[][2](d); tie(w) = RESP[][3](w)
"CVaR tail weights of the flows Z under the distribution a"
function tailw(Z, a)
    ord = sortperm(Z; rev=true); cap = a ./ (1 - β); rest = 1.0; r = zeros(S)
    for s in ord; m = min(cap[s], rest); r[s] = m; rest -= m; rest <= 1e-12 && break; end
    return r
end
"pessimistic value at the current decision and belief.  wfun(Z) -> (leader's value, the distribution a it is taken under).  The follower's tie is broken against the leader:
 max over his optimal recoveries of the leader's value is a convex maximization, solved by alternating (flows that maximize the current tail weights -> the leader's worst a
 and its tail weights -> ...) from NST starts: the uniform weights and each single scenario.  A local maximum, so a lower bound of the pessimistic value."
const NST = parse(Int, E("ZI_NST", string(S + 1)))
function pess(wfun)
    best = -Inf; ab = q; Zb = zeros(S)
    for st in 1:NST
        ω = st == 1 ? fill(1 / S, S) : (e = zeros(S); e[st-1] = 1.0; e); cur = -Inf
        for _ in 1:6
            Z = tie(ω); v, a = wfun(Z); (a === nothing || v <= cur + 1e-9) && break
            cur = v; v > best && (best = v; ab = a; Zb = Z); ω = tailw(Z, a)
        end
    end
    return best, ab, Zb
end
"LP solutions cleaned into the set U(r): nonnegative, sums to one, TV distance to q̂ at most r"
function clean(a, r); a = max.(a, 0.0); a = a ./ sum(a); t = 0.5 * sum(abs.(a .- q)); t > r && (a = q .+ (a .- q) .* (r / t)); return a; end
# ---- sets
boxw(r) = BOX ? fill(r / sqrt(S), S) : fill(Inf, S)
"max over a in U(r) (and TV(a, d) <= delta if coupled) of CVaR_a[Z]; returns (value, a)"
function build_worst(r, coupled::Bool)
    Γ = boxw(r); m = Model(OPT); lo = max.(0.0, q .- Γ); hi = min.(1.0, q .+ Γ)
    @variable(m, lo[s] <= a[s=1:S] <= hi[s]); @variable(m, t[1:S] >= 0); @variable(m, wv[1:S] >= 0)
    @constraint(m, sum(a) == 1); @constraint(m, [s=1:S], t[s] >= a[s] - q[s]); @constraint(m, [s=1:S], t[s] >= q[s] - a[s]); @constraint(m, sum(t) <= 2r)
    @constraint(m, [s=1:S], wv[s] <= a[s] / (1 - β)); @constraint(m, sum(wv) == 1)
    c1 = nothing; c2 = nothing; cd = nothing
    if coupled
        @variable(m, u[1:S] >= 0); c1 = [@constraint(m, u[s] - a[s] >= -q[s]) for s in 1:S]; c2 = [@constraint(m, u[s] + a[s] >= q[s]) for s in 1:S]; cd = @constraint(m, sum(u) <= 0.0)
    end
    return function (Z, d, δ)
        @objective(m, Max, sum(Z[s] * wv[s] for s in 1:S))
        if coupled; for s in 1:S; set_normalized_rhs(c1[s], -d[s]); set_normalized_rhs(c2[s], d[s]); end; set_normalized_rhs(cd, 2δ); end
        solve!(m) || return (-Inf, nothing)
        return objective_value(m), value.(a)
    end
end
function set_pts(r, rng, n)
    Γ = boxw(r); pts = Vector{Vector{Float64}}()
    for _ in 1:n
        p = randperm(rng, S); d = copy(q); rest = r; k = 1
        while rest > 1e-12 && k <= S; s = p[k]; mm = min(rest, Γ[s], d[s]); d[s] -= mm; rest -= mm; k += 1; end
        kd = k - 1; rest = r; k = S
        while rest > 1e-12 && k > kd; s = p[k]; mm = min(rest, Γ[s]); d[s] += mm; rest -= mm; k -= 1; end
        rest <= 1e-9 && push!(pts, d)
    end
    return unique(x -> round.(x; digits=8), pts)
end
inset(d, r) = (Γ = boxw(r); minimum(d) >= -1e-9 && all(abs.(d .- q) .<= Γ .+ 1e-6) && 0.5 * sum(abs.(d .- q)) <= r + 1e-6)
tv(a, b) = 0.5 * sum(abs.(a .- b))
if STAGE == "dec"
    nx = length(XS); nuse = XMAX > 0 ? min(XMAX, nx) : nx
    @printf("ZSI %s seed %d: %d arcs, %d interdictable, %d decisions, w = %.4f, box %d, radii %s, solver %s\n", NET, SEED, num_arcs, length(INTD), nx, wbud, Int(BOX), string(RADII), SOLVER); flush(stdout)
    # models: (label, kind, r, delta)
    MODS = Tuple{String,Symbol,Float64,Float64}[]
    for r in RADII; push!(MODS, ("B$(r)", :B, r, 0.0)); push!(MODS, ("C$(r)", :C, r, DELTA === nothing ? r * DFRAC : DELTA)); end
    for (lb, r, dl) in EXTRA; push!(MODS, (lb, :C, r, dl)); end
    RS = sort(unique(vcat(RADII, [m[3] for m in MODS]))); WD = Dict(r => build_worst(r, false) for r in RS); WC = Dict(r => build_worst(r, true) for r in RS)
    wN(Z) = (cvar(Z, q), q)                                              # truth q̂ (Nominal, Belief-only)
    wD(r) = Z -> WD[r](Z, q, Inf)                                        # truth in U(r)
    wC(r, dl, d) = Z -> WC[r](Z, d, dl)                                  # truth in U(r) within delta of the belief d
    # ---- 1. full enumeration at the belief q̂
    V0 = fill(Inf, nx); M0 = fill(Inf, nx); VD = Dict(r => fill(Inf, nx) for r in RADII); LBC = Dict(m[1] => fill(Inf, nx) for m in MODS if m[2] == :C)
    for k in 1:nuse
        setx!(XS[k]); setbelief!(q); v0, _, z0 = pess(wN); V0[k] = v0; M0[k] = sum(q .* z0)   # zsi9.jl: M0 = expected flow under q̂ (tie key)
        for r in RADII; VD[r][k] = pess(wD(r))[1]; isfinite(VD[r][k]) || error("worst-case LP failed"); end
        for m in MODS; m[2] == :C && (LBC[m[1]][k] = pess(wC(m[3], m[4], q))[1]); end
    end
    @printf("ENUM %d decisions %.0f s\n", nuse, time() - t0); flush(stdout)
    open(OUT * "vn_$(NET)_s$(SEED).csv", "w") do io
        println(io, "x,V0," * join(["VD$(r)" for r in RADII], ",") * "," * join(["LB_$(m[1])" for m in MODS if m[2] == :C], ",") * ",M0")
        for k in 1:nuse; println(io, LAB[k], ",", @sprintf("%.6f", V0[k]), ",", join([@sprintf("%.6f", VD[r][k]) for r in RADII], ","), ",", join([@sprintf("%.6f", LBC[m[1]][k]) for m in MODS if m[2] == :C], ","), ",", @sprintf("%.6f", M0[k])); end
    end
    # zsi9.jl: tie rule (value within tau, then M0 within tau, then label)
    τ(v) = 1e-6 * max(1.0, abs(v))
    keyless(k, p) = M0[k] < M0[p] - τ(M0[p]) || (abs(M0[k] - M0[p]) <= τ(M0[p]) && LAB[k] < LAB[p])
    better(v, k, thr, p) = v < thr - τ(thr) || (abs(v - thr) <= τ(thr) && keyless(k, p))
    function best(v)
        p = 0; for k in 1:nuse; (p == 0 || better(v[k], k, v[p], p)) && (p = k); end
        nt = count(k -> abs(v[k] - v[p]) <= τ(v[p]), 1:nuse); nt > 1 && @printf("TIE %d decisions within tau, picked %s (M0 %.6f)
", nt, LAB[p], M0[p]); return p
    end
    SEL = Tuple{String,Int,Float64}[]; kN = best(V0); push!(SEL, ("N", kN, V0[kN])); for r in RADII; kd = best(VD[r]); push!(SEL, ("D$(r)", kd, VD[r][kd])); end
    # ---- 2. Belief-only and Coupled: screening + point search over the belief
    "value of the decision currently set (setx!) at the belief d: (value, the adversary's a), cached"
    function mkval(kind, r, dl)
        c = Dict{Vector{Float64},Tuple{Float64,Vector{Float64}}}()
        return d -> get!(c, round.(d; digits=8)) do
            setbelief!(d); v, a, _ = pess(kind == :C ? wC(r, dl, d) : wN); (v, a)
        end
    end
    function search(val, r, PTS, cut)
        best, _ = val(q); bd = copy(q); best >= cut && return best, bd, false
        setbelief!(q); _, aD, _ = pess(wD(r)); aD = clean(aD, r)
        for d in (aD, 0.5 .* (aD .+ q)); inset(d, r) || continue; v, _ = val(d); v > best && (best = v; bd = d); end
        best >= cut && return best, bd, false
        d = bd
        for _ in 1:3   # the adversary's distribution becomes the follower's belief
            _, a = val(d); a = clean(a, r); inset(a, r) || break
            v, _ = val(a); v > best && (best = v; bd = a); maximum(abs.(a .- d)) < 1e-9 && break; d = a
        end
        best >= cut && return best, bd, false
        for step in (r / 3, r / 6)   # the belief follows the truth in small steps (the worst case of a zero-sum game has the follower know the truth): candidates for every model
            d = copy(q)
            for _ in 1:ceil(Int, r / step) + 1
                setbelief!(d); _, a, _ = pess(wC(r, step, d)); a = clean(a, r); (inset(a, r) && maximum(abs.(a .- d)) > 1e-9) || break
                v, _ = val(a); v > best && (best = v; bd = a); best >= cut && return best, bd, false; d = a
            end
        end
        for d in PTS; v, _ = val(d); v > best && (best = v; bd = d); best >= cut && return best, bd, false; end
        return best, bd, true
    end
    function improve(val, r, best, bd, cut)
        Γ = boxw(r); imp = true; rounds = 0
        while imp && rounds < 2
            imp = false; rounds += 1; base = bd
            for i1 in 1:S, j1 in 1:S
                i1 == j1 && continue
                for mm in (min(Γ[i1], r), min(Γ[i1], r) / 2)
                    d = copy(base); m = min(mm, d[i1]); m <= 1e-9 && continue; d[i1] -= m; d[j1] += m
                    inset(d, r) || continue
                    v, _ = val(d); v > best + 1e-9 && (best = v; bd = d; imp = true)
                    best >= cut && return best, bd
                end
            end
        end
        return best, bd
    end
    for (lab, kind, r, dl) in MODS
        t1 = time(); LB = kind == :C ? LBC[lab] : V0
        PTS = vcat(set_pts(r, MersenneTwister(hash((9898, SEED, 1))), NPT), set_pts(r / 2, MersenneTwister(hash((9898, SEED, 2))), NPT))
        PD = vcat(set_pts(r, MersenneTwister(hash((9899, SEED, 1))), NDEEP), set_pts(r / 2, MersenneTwister(hash((9899, SEED, 2))), NDEEP))
        ord = sortperm(collect(zip(LB[1:nuse], LAB[1:nuse]))); known = Dict{Int,Float64}(); pick = 0; thr = Inf; nev = 0; nfin = 0; rounds = 0; raised = 0.0; bdp = copy(q)
        while true
            rounds += 1; thr = Inf; pick = 0
            for (k, v) in known; (pick == 0 || better(v, k, thr, pick)) && (thr = v; pick = k); end   # deep-validated values first (zsi9.jl: tie rule)
            for k in ord
                pick != 0 && LB[k] > thr + τ(thr) && break
                haskey(known, k) && continue
                pick != 0 && LB[k] >= thr - τ(thr) && !keyless(k, pick) && continue                 # zsi9.jl: can at best tie and lose
                cut = pick == 0 ? Inf : (keyless(k, pick) ? thr + τ(thr) : thr - τ(thr))
                setx!(XS[k]); val = mkval(kind, r, dl); vc, bd, fin = search(val, r, PTS, cut); nev += 1
                if fin
                    vc, bd = improve(val, r, vc, bd, cut); nfin += 1
                    (pick == 0 || better(vc, k, thr, pick)) && (thr = vc; pick = k; bdp = bd)
                end
            end
            haskey(known, pick) && break                                 # the choice already carries a deep value
            setx!(XS[pick]); val = mkval(kind, r, dl); vd = thr; bd = bdp
            for d in PD; v, _ = val(d); v > vd && (vd = v; bd = d); end
            vd, bd = improve(val, r, vd, bd, Inf); known[pick] = vd; raised = max(raised, vd - thr); bdp = bd
            (vd <= thr + 1e-7 * max(1.0, abs(thr)) || rounds >= 3) && (thr = vd; break)
        end
        push!(SEL, (lab, pick, thr))
        @printf("SEL %s (%s, r %.2f, delta %.3f): x=%s value %.6f (V0 %.6f, lower bound %.6f), evaluated %d of %d, finished %d, rounds %d, deep search raised by %.6f, belief tv %.3f, %.0f s\n",
            lab, string(kind), r, dl, LAB[pick], thr, V0[pick], LB[pick], nev, nuse, nfin, rounds, raised, tv(bdp, q), time() - t1); flush(stdout)
    end
    open(OUT * "sel_$(NET)_s$(SEED).csv", "w") do io; println(io, "model,x,value,V0,M0"); for (lab, k, v) in SEL; println(io, lab, ",", LAB[k], ",", @sprintf("%.6f", v), ",", @sprintf("%.6f", V0[k]), ",", @sprintf("%.6f", M0[k])); end; end
    for (lab, k, v) in SEL[1:1+length(RADII)]; @printf("SEL %s: x=%s value %.6f\n", lab, LAB[k], v); end
    @printf("ZSI_DEC_DONE %s seed %d: %.0f s, retries after a solver failure %d\n", NET, SEED, time() - t0, NRETRY[])
elseif STAGE == "eval"
    GAMS = parse.(Float64, split(E("ZI_GAMMA", "0.1,0.3,0.5,1,3,10"), ",")); ZETS = parse.(Float64, split(E("ZI_ZETA", "0,0.5,1,2,5"), ",")); MZ = parse(Int, E("ZI_M", "100"))
    RHOS = parse.(Float64, split(E("ZI_RHO", "1,0.75,0.5,0.25,0"), ",")); SEEDB = parse(Int, E("ZI_SEEDBASE", "9595")); gi = findfirst(==(NET), NETS)
    REU = Dict{Tuple{String,String,Int,String},Vector{Float64}}(); RU = E("ZI_REUSE", ""); NREU = Ref(0)     # zsi10.jl: (gamma, zeta, m, x) -> JK, JD, JU1.0, JU0.75, JU0.0
    if RU != "" && isfile(SPO * RU * "/eval_$(NET)_s$(SEED).csv")
        LR = readlines(SPO * RU * "/eval_$(NET)_s$(SEED).csv"); hr = split(LR[1], ","); ci = [findfirst(==(c), hr) for c in ("JK", "JD", "JU1.0", "JU0.75", "JU0.0")]
        any(isnothing, ci) && error("reuse file lacks a column: $(LR[1])")
        for l in LR[2:end]; f = split(l, ","); REU[(String(f[2]), String(f[3]), parse(Int, f[4]), String(f[5]))] = [parse(Float64, f[i]) for i in ci]; end
    end
    SELR = [split(l, ",") for l in readlines(OUT * "sel_$(NET)_s$(SEED).csv")[2:end]]; DEC = [(String(f[1]), IDX[String(f[2])]) for f in SELR]; EV = sort(unique(last.(DEC)))
    "leader's cost of decision k when the follower believes d and the truth is each of the distributions in truths (pessimistic tie per truth)"
    cost0(k, d, truths) = (setx!(XS[k]); setbelief!(d); [pess(Z -> (cvar(Z, a), a))[1] for a in truths])
    "zsi5.jl: if a response or tie-break LP fails even after the fresh-solver retry, rebuild both response models and compute this cost once more (a second failure stops the run)"
    function cost(k, d, truths)
        try
            return cost0(k, d, truths)
        catch e
            (e isa ErrorException && (startswith(e.msg, "tie-break LP") || startswith(e.msg, "response LP"))) || rethrow()
            RESP[] = build_resp(); NREBUILD[] += 1
            try
                return cost0(k, d, truths)
            catch e2
                (e2 isa ErrorException && (startswith(e2.msg, "tie-break LP") || startswith(e2.msg, "response LP"))) || rethrow()
                SOLVER == "highs" || rethrow()
                RESP[] = build_resp(OPTG); NGRB[] += 1; v = cost0(k, d, truths)          # zsi6.jl: this one cost with Gurobi; a failure there stops the run
                RESP[] = build_resp(); GENV[] = nothing; GC.gc(); GC.gc(); return v          # zsi7.jl: free the Gurobi models and env (WLS session) right after
            end
        end
    end
    function draw_dir(rng, γ, ζ)
        for _ in 1:1000
            α = max.(γ .* (1.0 .+ ζ .* randn(rng, S)), 0.01); p = rand(rng, Dirichlet(α))
            (all(isfinite, p) && abs(sum(p) - 1) < 1e-9 && minimum(p) >= 0) && return p ./ sum(p)
        end
        error("draw_dir failed (γ = $γ, ζ = $ζ)")
    end
    @printf("ZSI %s seed %d eval: %d models, %d distinct decisions, γ = %s, ζ = %s, M = %d, ρ = %s\n", NET, SEED, length(DEC), length(EV), string(GAMS), string(ZETS), MZ, string(RHOS)); flush(stdout)
    Vq = Dict(k => cost(k, q, [q])[1] for k in EV)
    open(OUT * "dec_$(NET)_s$(SEED).csv", "w") do io; println(io, "net,seed,who,x,Vq"); for (w, k) in DEC; println(io, NET, ",", SEED, ",", w, ",", LAB[k], ",", @sprintf("%.6f", Vq[k])); end; end
    ioe = open(OUT * "eval_$(NET)_s$(SEED).csv", "w"); iod = open(OUT * "draw_$(NET)_s$(SEED).csv", "w")
    println(ioe, "seed,gamma,zeta,m,x,JK,JD," * join(["JU$(ρ)" for ρ in RHOS], ",")); println(iod, "seed,gamma,zeta,m,tv_p_q,tv_p2_q,tv_p_p2")
    for (ig, γ) in enumerate(GAMS), (iz, ζ) in enumerate(ZETS)
        rng = MersenneTwister(hash((SEEDB, gi, SEED, ig, iz)))
        for m in 1:MZ
            p = draw_dir(rng, γ, ζ); p2 = draw_dir(rng, γ, ζ)
            @printf(iod, "%d,%s,%s,%d,%.4f,%.4f,%.4f\n", SEED, string(γ), string(ζ), m, tv(p, q), tv(p2, q), tv(p, p2))
            for k in EV
                ky = (string(γ), string(ζ), m, LAB[k])
                if haskey(REU, ky)                                           # zsi10.jl: stored in the reuse config (same draw), only the missing rho
                    jk, jd, j1, j75, j0 = REU[ky]; NREU[] += 1
                    JU = [ρ == 1 ? j1 : ρ == 0.75 ? j75 : ρ == 0 ? j0 : cost(k, ρ .* p .+ (1 - ρ) .* p2, [p])[1] for ρ in RHOS]
                else
                jk, j1 = cost(k, p, [q, p])                                   # belief p: truth q̂ (world K) and truth p (rho = 1)
                JU = [ρ == 1 ? j1 : cost(k, ρ .* p .+ (1 - ρ) .* p2, [p])[1] for ρ in RHOS]
                jd = cost(k, q, [p])[1]                                      # belief q̂, truth p (the truth alone is off; zsi2.jl)
                end
                println(ioe, join([string(SEED), string(γ), string(ζ), string(m), LAB[k], @sprintf("%.6f", jk), @sprintf("%.6f", jd), join([@sprintf("%.6f", v) for v in JU], ",")], ","))
            end
        end
        flush(ioe); flush(iod); @printf("  γ %.1f ζ %.1f done %.0f s\n", γ, ζ, time() - t0); flush(stdout)
    end
    close(ioe); close(iod)
    @printf("ZSI_EVAL_DONE %s seed %d: %.0f s, retries after a solver failure %d, rebuilds %d, Gurobi costs %d, reused rows %d\n", NET, SEED, time() - t0, NRETRY[], NREBUILD[], NGRB[], NREU[])
end
