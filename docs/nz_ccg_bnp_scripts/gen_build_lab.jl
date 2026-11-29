# gen_build_lab.jl — belief 생성기 (_bccg_gen) 구성 시간 실험실 (2026-11-29, S = 20 지리 11 에서 belief 하나에 31 s).
#   (a) 한 스레드에서 하나 만들기, (b) ccgbp 의 mkgens 처럼 NT 개를 스레드마다 동시에, (c) 하나 만들고 JuMP copy_model 로 NT−1 개 복사.
#   (c) 의 사본이 원본과 같은 값을 내는지 무작위 정수점 몇 개에서 확인. 저장소 파일은 고치지 않음.
root = get(ENV, "RBNG_ROOT", joinpath(homedir(), "rbng_runs", "wt_dd"))
using JuMP, Gurobi, Printf, LinearAlgebra, Random
import MathOptInterface as MOI
include(joinpath(root, "nonzero_sum", "loc_tkp.jl")); include(joinpath(root, "nonzero_sum", "nz_omega.jl"))
include(joinpath(root, "nonzero_sum", "nz_benders.jl")); include(joinpath(root, "nonzero_sum", "nz_exact_eval.jl"))
include(joinpath(root, "nonzero_sum", "nz_belief_ccg.jl")); include(joinpath(root, "nonzero_sum", "nz_belief_ccg_tree.jl"))
GEO = parse(Int, get(ENV, "GEO", "11")); SS = parse(Int, get(ENV, "S", "20")); RR = 0.2
nd = make_loc_tkp(; g=GEO, S=SS, seed=1, eps_hat=RR, eps_tilde=RR, delta=RR / 3, beta=0.4, lambdaU=1e4, NB=3)
m, ny = nz_m(nd), nz_ny(nd); A = nd.A; XE = nz_xentries(nd); S = nd.S; NT = Threads.nthreads()
envs = _nz_envs(NT + 1)
lp_opt = () -> (o = Gurobi.Optimizer(envs[NT + 1]); MOI.set(o, MOI.Silent(), true); MOI.set(o, MOI.RawOptimizerAttribute("Threads"), 1); o)
C = (nd = nd, eta = 1e-4, vub = false, wd = false, XE = XE, lp_opt = lp_opt,
     rowA = [[(j, A[k, j]) for j in 1:ny if A[k, j] != 0] for k in 1:m], colA = [[(k, A[k, j]) for k in 1:m if A[k, j] != 0] for j in 1:ny],
     ents_of_row = [[e for e in XE if e.k == k] for k in 1:m])
rng = MersenneTwister(7)
d = rand(rng, S); d ./= sum(d); r = rand(rng, S); μ = 1e4
# 컴파일
_bccg_gen(C, d, r, μ, envs[1], 1); GC.gc()
ta = @elapsed G1 = _bccg_gen(C, d, r, μ, envs[1], 1)
@printf("S %d 지리 %d, 스레드 %d. (a) 하나: %.2f s, 변수 %d, 제약 %d\n", S, GEO, NT, ta, num_variables(G1.P), num_constraints(G1.P; count_variable_in_set_constraints=false))
GC.gc()
tb = @elapsed begin
    out = Vector{Any}(undef, NT)
    @sync for th in 1:NT; Threads.@spawn (out[th] = _bccg_gen(C, d, r, μ, envs[th], th)); end
end
@printf("(b) mkgens 식 %d 개 동시: %.2f s\n", NT, tb)
GC.gc()
function copygen(G::BCCGGen, env)
    P2, rm = copy_model(G.P)
    set_optimizer(P2, () -> (o = Gurobi.Optimizer(env); MOI.set(o, MOI.Silent(), true); MOI.set(o, MOI.RawOptimizerAttribute("Threads"), 1); o))
    BCCGGen(P2, [rm[v] for v in G.xv], [rm[c] for c in G.fixc], copy(G.d), copy(G.r), G.μ, G.grp, Dict{Vector{Float64},Float64}())
end
copygen(G1, envs[2]); GC.gc()
tc = @elapsed begin
    G0 = _bccg_gen(C, d, r, μ, envs[1], 1)
    cp = Vector{Any}(undef, NT); cp[1] = G0
    @sync for th in 2:NT; Threads.@spawn (cp[th] = copygen(G0, envs[th])); end
end
@printf("(c) 하나 + copy_model %d 개 (스레드 병렬): %.2f s\n", NT - 1, tc)
GC.gc()
tc2 = @elapsed begin
    G0 = _bccg_gen(C, d, r, μ, envs[1], 1)
    cp2 = Vector{Any}(undef, NT); cp2[1] = G0
    for th in 2:NT; cp2[th] = copygen(G0, envs[th]); end
end
@printf("(c') 하나 + copy_model %d 개 (차례로): %.2f s\n", NT - 1, tc2)
# 첫 평가 (Gurobi 로 옮기는 비용 포함) 와 두 번째 평가
al = findall(nd.x_allowed); K = nd.meta[:K]
function randx()
    z = zeros(nd.nx); sites = unique((al .- 1) .÷ K .+ 1); for s in shuffle(rng, sites)[1:min(nd.gamma, length(sites))]; ks = [i for i in al if (i - 1) ÷ K + 1 == s]; z[rand(rng, ks)] = 1.0; end; z
end
xs = [randx() for _ in 1:5]
t1 = @elapsed v1 = first(_bccg_gen_eval!(out[2], xs[1])); t1b = @elapsed first(_bccg_gen_eval!(out[2], xs[2]))
t2 = @elapsed v2 = first(_bccg_gen_eval!(cp[2], xs[1])); t2b = @elapsed first(_bccg_gen_eval!(cp[2], xs[2]))
@printf("첫 평가: 만든 것 %.2f s (둘째 %.3f s), 복사본 %.2f s (둘째 %.3f s)\n", t1, t1b, t2, t2b)
dmax = 0.0
for x in xs, th in 2:NT
    a = first(_bccg_gen_eval!(out[th], x)); b = first(_bccg_gen_eval!(cp[th], x)); global dmax = max(dmax, abs(a - b) / max(1.0, abs(a)))
end
@printf("복사본 값 차 (상대, 점 %d × 스레드 %d): 최대 %.1e\n", length(xs), NT - 1, dmax)
println("DONE")
