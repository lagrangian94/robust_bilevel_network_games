# Lagrangian cut (Benders dual decomposition 형) 을 belief 블록에서 만들어 restricted ISP cut 과 비교 (2026-11-21).
#   블록 L_b(z) (z ∈ X 마다 follower 반응을 다시 최적화) 를 x 로 사영한 cut:  t0 ≥ L̂ + πᵀ(x − x̂),  L̂ = L_b(x̂)
#   π 는 "모든 정수 z 에서 L_b(z) − πᵀ(z − x̂) ≥ L̂" 를 지키면서 core point 에서의 cut 값을 최대로 (MW 형).
#   지키는지는 MILP min_z [L_b(z) − πᵀ(z − x̂)] 로 분리, 어기면 그 z 를 π-LP 에 추가.
# π 목적: Σ|π| 최소 (처음 판의 MW 형 목적은 π 를 상자 경계로 밀어 가파른 cut 을 만들었음, lagcut_mw.log).
# 저장소 코드는 읽기만 (nz_belief_ccg.jl 의 블록 함수 재사용).
root = "C:/Users/user/robust_bilevel_network_games"
using JuMP, Gurobi, Printf, LinearAlgebra, Random
include(joinpath(root, "nonzero_sum", "loc_tkp.jl")); include(joinpath(root, "nonzero_sum", "nz_omega.jl"))
include(joinpath(root, "nonzero_sum", "nz_benders.jl")); include(joinpath(root, "nonzero_sum", "nz_belief_ccg.jl"))
const ENVG = Gurobi.Env()
envf(k, d) = get(ENV, k, d)
NT = parse(Int, envf("NT", "6")); MU = parse(Float64, envf("MU", "10")); ETA = parse(Float64, envf("ETA", "0.1"))
GRB1() = (o = Gurobi.Optimizer(ENVG); MOI.set(o, MOI.Silent(), true); MOI.set(o, MOI.RawOptimizerAttribute("Threads"), 1); o)
nd = make_loc_tkp(; g=1, S=10, seed=1, eps_hat=0.2, eps_tilde=0.2, delta=0.2/3, beta=0.4)
K = nd.meta[:K]; nB = nd.meta[:nB]; S = nd.S; nx = nd.nx; m, ny = nz_m(nd), nz_ny(nd); A = nd.A; XE = nz_xentries(nd)
xi(site, k) = (site - 1) * K + k
x̂ = zeros(nx); x̂[xi(1, 2)] = 1; x̂[xi(8, 1)] = 1; x̂[xi(13, 2)] = 1
@printf("x̂ = %s, μ = %.3g, η = %.3g, 스레드 %d\n", loc_tkp_xstr(nd, x̂), MU, ETA, NT); flush(stdout)

# belief: 싼 탐색 (두 성분 질량 이동) 의 최고
ev = BCCGEval(nd, ENVG); _bccg_setx!(ev, nd, x̂)
qh = nd.q_hat; bx = nd.meta[:box]
best = (v = -Inf, d = nothing, r = nothing)
for i in 1:S, j in 1:S
    i == j && continue
    mv = min(qh[i] - bx.dl[i], bx.du[j] - qh[j], nd.eps_tilde); mv <= 1e-9 && continue
    d = copy(qh); d[i] -= mv; d[j] += mv
    v, dd, r, α = _bccg_g!(ev, nd, d)
    (dd !== nothing && v > best.v) && (global best = (v = v, d = dd, r = r))
end
@printf("belief 평가값 (리더 항) %.3f\n", best.v); flush(stdout)

# 블록 하나짜리 모형: z ∈ X, t ≥ L_b(z)
M = Model(() -> (o = Gurobi.Optimizer(ENVG); MOI.set(o, MOI.Silent(), true); MOI.set(o, MOI.RawOptimizerAttribute("Threads"), NT); o))
set_optimizer_attribute(M, "MIPGap", 1e-6); set_optimizer_attribute(M, "IntFeasTol", 1e-9)
@variable(M, z[1:nx], Bin); @variable(M, t >= -1e7)
@constraint(M, sum(z) <= nd.gamma)
for (idx, rhs) in get(nd.meta, :omp_card, Tuple{Vector{Int},Int}[]); @constraint(M, sum(z[i] for i in idx) <= rhs); end
C = (nd = nd, M = M, x = z, t0 = t, eta = ETA, vub = false, XE = XE, lp_opt = GRB1,
     rowA = [[(j, A[k, j]) for j in 1:ny if A[k, j] != 0] for k in 1:m], colA = [[(k, A[k, j]) for k in 1:m if A[k, j] != 0] for j in 1:ny],
     ents_of_row = [[e for e in XE if e.k == k] for k in 1:m])
_bccg_add_block!(C, best.d, best.r, MU)

"고정 z 에서 블록 값 L_b(z)"
function Lb(zz)
    for i in 1:nx; fix(z[i], zz[i]; force=true); end
    @objective(M, Min, t); optimize!(M)
    v = objective_value(M)
    for i in 1:nx; unfix(z[i]); set_binary(z[i]); end
    return v
end
L̂ = Lb(x̂); @printf("L_b(x̂) = %.3f\n", L̂); flush(stdout)

# π-LP: max (core − x̂)ᵀπ  s.t.  L_k − πᵀ(z_k − x̂) ≥ L̂ − tol  (모은 z_k),  |π| ≤ PB
xc = nz_core_point(nd); PB = 1e5; tol = 1e-4 * max(1.0, abs(L̂))
P = Model(GRB1); @variable(P, -PB <= π[1:nx] <= PB); @variable(P, πa[1:nx] >= 0); @constraint(P, πa .>= π); @constraint(P, πa .>= -π)
@objective(P, Min, sum(πa))      # x̂ 에서 정확한 cut 중 가장 평평한 것 (Σ|π| 최소)
Zs = Tuple{Vector{Float64},Float64}[]; πfin = nothing; θfin = NaN
wall = time(); nmilp = 0; tmilp = 0.0
for it in 1:200
    optimize!(P); πv = value.(π)
    @objective(M, Min, t - sum(πv[i] * (z[i] - x̂[i]) for i in 1:nx))
    tm = @elapsed optimize!(M); global tmilp += tm; global nmilp += 1
    θ = objective_bound(M); zk = Float64.(value.(z) .> 0.5); Lk = value(t)
    @printf("  it %2d  min_z[L(z) − πᵀ(z−x̂)] 하한 %.3f (목표 ≥ %.3f)  z=%s  MILP %.1fs  |π|∞ %.0f\n", it, θ, L̂ - tol, loc_tkp_xstr(nd, zk), tm, maximum(abs, πv)); flush(stdout)
    if θ >= L̂ - tol
        global πfin = πv; global θfin = θ; break
    end
    push!(Zs, (zk, Lk)); @constraint(P, Lk - dot(zk .- x̂, π) >= L̂ - tol)
end
πfin === nothing && error("200 회 안에 π 를 못 찾음")
@printf("Lagrangian cut: 절편 %.3f, MILP %d 회 %.0f s, 전체 %.0f s\n", θfin, nmilp, tmilp, time() - wall); flush(stdout)

# 비교: 표본 정수점에서 L_b(z), Lagrangian cut, (같은 belief 의) 블록 LP 값
rng = MersenneTwister(5)
samples = Vector{Vector{Float64}}()
for (st, k) in [(4, 2), (6, 2), (11, 2), (2, 1)]           # x̂ 에서 거점 하나 바꾸기 (13 → st)
    zz = copy(x̂); zz[xi(13, 2)] = 0; zz[xi(st, k)] = 1; push!(samples, zz)
end
for _ in 1:12
    zz = zeros(nx); for st in randperm(rng, nB)[1:3]; zz[xi(st, rand(rng, 1:K))] = 1; end; push!(samples, zz)
end
@printf("\n%-26s %12s %12s %12s\n", "z", "L_b(z)", "Lag cut", "차이")
for zz in samples
    lv = Lb(zz); cv = θfin + dot(πfin, zz .- x̂)
    @printf("%-26s %12.1f %12.1f %12.1f\n", loc_tkp_xstr(nd, zz), lv, cv, lv - cv)
end
@printf("\nπ 의 크기: 최대 |π| %.1f, 중앙 |π| %.1f (리더 단위 / x 한 단위)\n", maximum(abs, πfin), sort(abs.(πfin))[cld(nx, 2)])
