# zs_vf_lab.jl (2026-11-29, 사용자 "시험해볼랴"): zero-sum 고정 x̄ oracle 의 값함수 정식화를 Gurobi (NonConvex 2) 로. 저장소 파일은 안 고침.
#   nonzero_sum/lab_vf_form.jl (입지, 2026-10-14) 의 vf 정식화를 zero-sum (nz_from_true_dro, ℓ = c, θ = 0) 에 맞춘 것.
#
#     max  Σ_s r_s t_s
#     s.t. (a, b, r, d, e, cpl) ∈ 𝔅_δ (Ω 와 같은 TV 볼·CVaR·결합),  α ≥ 0, α ≤ hU, Wα ≤ w
#          A y_s ≤ b_s(x̄) + H α,  y_s ≥ 0,  t_s = cᵀ y_s                      (시나리오별 흐름, α 에 선형)
#          Σ_s d_s t_s ≥ Σ_s b_s(x̄)ᵀ π̃_s + wᵀκ,  Aᵀπ̃_s ≥ d_s c,  Σ_s Hᵀπ̃_s ≤ Wᵀκ,  π̃, κ ≥ 0
#                                                                             (follower 1·2 단계 LP 의 강쌍대: α ∈ Ψ(d))
#   곱은 d_s t_s 와 r_s t_s 의 2S 개뿐 (Ω 는 α × (r, d, ϖ) 로 n_h · S · 3 개).
#   정확성: t_s ≤ Q_s(α) (최대흐름) 는 항상 성립하므로 강쌍대 줄은 Σ d_s Q_s(α) ≥ 쌍대 목적 = max_α' Σ d_s Q_s(α') 를 뜻한다 (α ∈ Ψ(d)).
#     zero-sum 은 리더도 같은 흐름 cᵀy 를 최대화하므로 목적이 t_s 를 Q_s(α) 까지 올린다. 그래서 d_s = 0 인 시나리오도
#     recourse 최적성을 따로 걸 필요가 없다 (입지 판의 VF_REC = lattice 가 필요 없음). λᵁ 벌점이 없는 정확한 V*(x̄).
#   julia -t 16,1 zs_vf_lab.jl   환경 변수 ROOT, NET, ZSEED, ZGAMMA, S, XS, TLIM (300), NTHR (16), RLT (0 | 1), CUTOFF (0 = 안 씀; 값이면 Gurobi Cutoff =
#     그 값: 그보다 큰 해만 찾고 상한이 그 아래인 노드는 버림 → "V ≤ CUTOFF ?" 판정용), GRB ("OBBT=3,RLTCuts=2" 식)
root = get(ENV, "ROOT", "C:/Users/user/robust_bilevel_network_games")
using JuMP, Gurobi, Printf, LinearAlgebra, Random, Statistics
import MathOptInterface as MOI
include(joinpath(root, "nonzero_sum", "loc_tkp.jl")); include(joinpath(root, "nonzero_sum", "nz_omega.jl"))
include(joinpath(root, "network_generator.jl")); using .NetworkGenerator; const NG = NetworkGenerator
include(joinpath(root, "true_dro", "true_dro_data.jl"))
const NET = get(ENV, "NET", "sioux_falls"); const ZSEED = parse(Int, get(ENV, "ZSEED", "42")); const ZGAMMA = parse(Int, get(ENV, "ZGAMMA", "3"))
const ZEPS = 0.3; const ZBETA = 0.4; const ZDELTA = 0.1; const S = parse(Int, get(ENV, "S", "20"))
const TLIM = parse(Float64, get(ENV, "TLIM", "300")); const NTHR = parse(Int, get(ENV, "NTHR", "16")); const RLT = parse(Int, get(ENV, "RLT", "0"))
const CUTOFF = parse(Float64, get(ENV, "CUTOFF", "0"))
const GRBKW = [(String(strip(a)), parse(Float64, b)) for (a, b) in (split(kv, "=") for kv in split(get(ENV, "GRB", ""), ","; keepempty=false))]
function zs_instance(S)   # gen_zs.py 와 같은 규칙 (zs_orcl_g_check.jl 과 같음). λᵁ 는 vf 에 안 쓰임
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
    td = make_true_dro_data(net, caps, fill(1.0 / S, S), ZEPS, ZEPS; w=w, lambda_U=1e4, gamma=γ, beta=ZBETA, v_scenarios=v)
    return nz_with_delta(nz_from_true_dro(td), ZDELTA), w
end
nd, w = zs_instance(S)
get(nd.meta, :kind, nothing) == :maxflow || error("zs_vf_lab: zero-sum (maxflow) 인스턴스 전용")
nd.thetaU == 0 && nd.ell == nd.c || error("zs_vf_lab: θ = 0, ℓ = c 가정 (zero-sum)")
all(nd.c0 .== 0) || error("zs_vf_lab: c0 = 0 가정")
xs = get(ENV, "XS", "43,52,72"); x̄ = zeros(nd.nx); for i in parse.(Int, split(xs, ",")); x̄[i] = 1.0; end
A, c = nd.A, nd.c; m, ny, nh = nz_m(nd), nz_ny(nd), nz_nh(nd); nW = size(nd.W, 1); q = nd.q_hat; ε̂, ε̃, β = nd.eps_hat, nd.eps_tilde, nd.beta
@printf("zs_vf_lab: net %s seed %d S %d γ %d x {%s} w %.4f n_h %d m %d ny %d, RLT %d, CUTOFF %s, TLIM %.0f, 스레드 %d, GRB %s\n",
        NET, ZSEED, S, ZGAMMA, xs, w, nh, m, ny, RLT, CUTOFF > 0 ? string(CUTOFF) : "없음", TLIM, NTHR, string(GRBKW)); flush(stdout)
const ENV1 = Gurobi.Env()
GRB1() = (o = Gurobi.Optimizer(ENV1); MOI.set(o, MOI.Silent(), true); MOI.set(o, MOI.RawOptimizerAttribute("Threads"), 1); o)
bvec(s) = [nd.u[k, s] + (nd.xrow[k] > 0 ? nd.g[k, s] * x̄[nd.xrow[k]] : 0.0) for k in 1:m]       # α 를 뺀 우변
B = [bvec(s) for s in 1:S]
function trange(s)   # Q_s(0) ≤ t_s ≤ max_{α ∈ H} Q_s(α)  (Q_s 는 α 에 단조증가)
    mdl = Model(GRB1); @variable(mdl, 0 <= αv[i = 1:nh] <= nd.hU[i]); @variable(mdl, yv[1:ny] >= 0); @constraint(mdl, nd.W * αv .<= nd.wvec)
    @constraint(mdl, [k = 1:m], sum(A[k, j] * yv[j] for j in 1:ny if A[k, j] != 0) <= B[s][k] + (nd.hrow[k] > 0 ? nd.hcoef[k] * αv[nd.hrow[k]] : 0.0))
    @objective(mdl, Max, dot(c, yv)); optimize!(mdl); hi = objective_value(mdl)
    for i in 1:nh; fix(αv[i], 0.0; force=true); end
    optimize!(mdl); return objective_value(mdl) - 1e-6, hi + 1e-6
end
tr = [trange(s) for s in 1:S]

M = Model(() -> Gurobi.Optimizer(ENV1))
set_optimizer_attribute(M, "NonConvex", 2); set_optimizer_attribute(M, "MIPGap", 1e-4); set_time_limit_sec(M, TLIM)
set_optimizer_attribute(M, "Threads", NTHR); CUTOFF > 0 && set_optimizer_attribute(M, "Cutoff", CUTOFF)
for (a, b) in GRBKW; set_optimizer_attribute(M, a, isinteger(b) ? Int(b) : b); end
amin = [max(0.0, q[s] - ε̂) for s in 1:S]; amax = [min(1.0, q[s] + ε̂) for s in 1:S]            # TV 볼 + 합 1: 한 좌표 이동은 ε 이하
dmin = [max(0.0, q[s] - ε̃) for s in 1:S]; dmax = [min(1.0, q[s] + ε̃) for s in 1:S]
@variable(M, amin[s] <= a[s = 1:S] <= amax[s]); @variable(M, 0 <= b[1:S] <= 2ε̂); @variable(M, 0 <= r[s = 1:S] <= min(1.0, amax[s] / (1 - β)))
@constraint(M, sum(a) == 1); @constraint(M, sum(r) == 1)
@constraint(M, [s = 1:S], a[s] - b[s] <= q[s]); @constraint(M, [s = 1:S], a[s] + b[s] >= q[s])
@constraint(M, sum(b) <= 2ε̂); @constraint(M, [s = 1:S], (1 - β) * r[s] <= a[s])
@variable(M, dmin[s] <= d[s = 1:S] <= dmax[s]); @variable(M, 0 <= e[1:S] <= 2ε̃); @constraint(M, sum(d) == 1)
@constraint(M, [s = 1:S], d[s] - e[s] <= q[s]); @constraint(M, [s = 1:S], d[s] + e[s] >= q[s]); @constraint(M, sum(e) <= 2ε̃)
if nz_coupled(nd)
    @variable(M, cpl[1:S] >= 0)
    @constraint(M, [s = 1:S], a[s] - d[s] <= cpl[s]); @constraint(M, [s = 1:S], d[s] - a[s] <= cpl[s]); @constraint(M, sum(cpl) <= 2nz_delta(nd))
end
@variable(M, 0 <= α[i = 1:nh] <= nd.hU[i]); @constraint(M, nd.W * α .<= nd.wvec)
@variable(M, y[1:ny, 1:S] >= 0)
@constraint(M, [k = 1:m, s = 1:S], sum(A[k, j] * y[j, s] for j in 1:ny if A[k, j] != 0) <= B[s][k] + (nd.hrow[k] > 0 ? nd.hcoef[k] * α[nd.hrow[k]] : 0.0))
@variable(M, tr[s][1] <= t[s = 1:S] <= tr[s][2]); @constraint(M, [s = 1:S], t[s] == sum(c[j] * y[j, s] for j in 1:ny if c[j] != 0))
@variable(M, wF[1:S]); @variable(M, wL[1:S])
@constraint(M, [s = 1:S], wF[s] == d[s] * t[s]); @constraint(M, [s = 1:S], wL[s] == r[s] * t[s])
if RLT >= 1   # (Σ_s d_s − 1) t_s' = 0, (Σ_s r_s − 1) t_s' = 0: 교차 곱 d_s t_s', r_s t_s' 를 변수로 (pooling 의 pq 정식화와 같은 종류, 곱 2S² 개)
    Wd = [s == s2 ? wF[s] : (z = @variable(M); @constraint(M, z == d[s] * t[s2]); z) for s in 1:S, s2 in 1:S]
    Wr = [s == s2 ? wL[s] : (z = @variable(M); @constraint(M, z == r[s] * t[s2]); z) for s in 1:S, s2 in 1:S]
    @constraint(M, [s2 = 1:S], sum(Wd[:, s2]) == t[s2]); @constraint(M, [s2 = 1:S], sum(Wr[:, s2]) == t[s2])
end
@variable(M, π̃[1:m, 1:S] >= 0); @variable(M, κ[1:nW] >= 0)
@constraint(M, [j = 1:ny, s = 1:S], sum(A[k, j] * π̃[k, s] for k in 1:m if A[k, j] != 0) >= c[j] * d[s])
@constraint(M, [i = 1:nh], sum(nd.hcoef[k] * π̃[k, s] for k in 1:m, s in 1:S if nd.hrow[k] == i) <= sum(nd.W[l, i] * κ[l] for l in 1:nW))
@constraint(M, sum(wF) >= sum(B[s][k] * π̃[k, s] for k in 1:m, s in 1:S if B[s][k] != 0) + dot(nd.wvec, κ))
@objective(M, Max, sum(wL))
optimize!(M)
st = termination_status(M); val = has_values(M) ? objective_value(M) : NaN; bd = objective_bound(M)
@printf("RESULT zs_vf net=%s seed=%d S=%d γ=%d x={%s} RLT=%d CUTOFF=%s status=%s 해=%.6f 상한=%.6f gap=%.3e time=%.1f nodes=%d 곱 %d\n",
        NET, ZSEED, S, ZGAMMA, xs, RLT, CUTOFF > 0 ? string(CUTOFF) : "-", string(st), val, bd, (bd - val) / max(1.0, abs(val)), solve_time(M),
        Int(MOI.get(M, MOI.NodeCount())), num_constraints(M, QuadExpr, MOI.EqualTo{Float64}))
if has_values(M)
    @printf("  α 양수: %s\n  d = %s\n  r = %s\n", join([@sprintf("%d:%.3f", i, value(α[i])) for i in 1:nh if value(α[i]) > 1e-6], " "),
            string(round.(value.(d); digits=4)), string(round.(value.(r); digits=4)))
end
