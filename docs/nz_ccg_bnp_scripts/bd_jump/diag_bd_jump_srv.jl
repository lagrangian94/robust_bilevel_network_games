# 진단 (저장소 코드 수정 없음, 2026-12-15): 서버 Benders 지리 1 r 0.2 (수정 코드 c1d6640) 가 it 1918 에서 LB −9,998,900 → 0 으로 뛰고
#   x = {} 를 Optimal 로 냄 (Ours 최적 {3:300;10:200;15:300}, UB −1,626.27 과 모순). 지리 9 r 0.3 (예전 코드) 과 같은 모양.
#   이 스크립트는 같은 설정으로 Benders 를 돌리되 마스터 풀이 함수 _nz_omp_solve! 를 이 파일에서 다시 정의해 LB 가 1e5 넘게 뛰는 순간
#   (1) Gurobi 상태·값·하한·노드, (2) 저장된 (조인) cut 으로 X 전체 열거한 마스터 최적, (3) 같은 cut 으로 새 마스터 (기본 / NumericFocus 3),
#   (4) x* 에서 가장 큰 cut 을 찍고, 마스터를 MPS 로 남긴 뒤 멈춘다. 뛰지 않으면 TL 까지 돌고 끝.
#   환경: G (1), R (0.2), XSTAR ("3:300;10:200;15:300"), UBSTAR (-1626.2737), TL (1200), NW (11)
root = "/home/swkim/rbng_runs/wt_nested"
SP = @__DIR__
using JuMP, Gurobi, Printf, LinearAlgebra, Serialization
const GRB_ENV = Gurobi.Env()
GRB() = Gurobi.Optimizer(GRB_ENV)
include("/home/swkim/rbng_runs/srv_src/loc_tkp_s20_nested.jl"); include(joinpath(root, "nonzero_sum", "nz_omega.jl"))
include(joinpath(root, "nonzero_sum", "nz_kkt_eval.jl")); include(joinpath(root, "nonzero_sum", "nz_benders.jl"))
isdefined(Main, :nz_alpha_bnb) || include(joinpath(root, "nonzero_sum", "nz_alpha_bnb.jl"))
isdefined(Main, :nz_alpha_bnb_dr) || include(joinpath(root, "nonzero_sum", "nz_alpha_bnb_dr.jl"))
include(joinpath(root, "nonzero_sum", "nz_root_tighten.jl"))
const NW = parse(Int, get(ENV, "NW", "11"))
GRBK() = (o = Gurobi.Optimizer(GRB_ENV); MOI.set(o, MOI.Silent(), true); MOI.set(o, MOI.RawOptimizerAttribute("Threads"), NW); o)
const G = parse(Int, get(ENV, "G", "1")); const R = parse(Float64, get(ENV, "R", "0.2"))
const XSTAR = get(ENV, "XSTAR", "3:300;10:200;15:300"); const UBSTAR = parse(Float64, get(ENV, "UBSTAR", "-1626.2737"))
nd = make_loc_tkp(; g=G, S=10, seed=1, eps_hat=R, eps_tilde=R, delta=R / 3, beta=0.4, box=true, tiers=[200.0, 300.0, 400.0], NB=3, lambdaU=1e4)
const _RT_CACHE = Dict{Any,Tuple{Vector{Float64},Int}}()
const _RT_DEADLINE = Ref(Inf)
function nz_presolve_hU(nd::NZData, x̄::Vector{Float64})
    key = (nd.name, nd.S, copy(nd.hU), copy(x̄))
    haskey(_RT_CACHE, key) && return _RT_CACHE[key]
    hU1, n1 = invoke(nz_presolve_hU, Tuple{NZData,Any}, nd, x̄)
    rem = _RT_DEADLINE[] - time()
    hU2, n2, t, stopped = rem <= 0 ? (hU1, 0, 0.0, true) : nz_response_presolve(nz_with_hU(nd, hU1), x̄; env=_nz_envs(1)[1], time_limit=rem)
    return (_RT_CACHE[key] = (hU2, n1 + n2))
end

# ---- X 열거와 x*
card = get(nd.meta, :omp_card, Tuple{Vector{Int},Int}[])
okx(z) = all(nd.x_allowed[i] || z[i] == 0 for i in 1:nd.nx) && all(sum(z[i] for i in ix) <= rhs for (ix, rhs) in card)
X = Vector{Float64}[]
function rec(start, z, n)
    okx(z) && push!(X, copy(z))
    n == nd.gamma && return
    for i in start:nd.nx
        z[i] = 1.0; rec(i + 1, z, n + 1); z[i] = 0.0
    end
end
rec(1, zeros(nd.nx), 0)
const Xm = reduce(hcat, X)
xs = zeros(nd.nx); K = nd.meta[:K]; nA = nd.meta[:nA]
for p in split(XSTAR, ";"); i, t = parse(Int, split(p, ":")[1]), parse(Float64, split(p, ":")[2]); xs[(i - nA - 1) * K + findfirst(==(t), nd.meta[:tiers])] = 1.0; end
@printf("[diag] g=%d r=%.2f nx=%d γ=%d |X|=%d x*=%s q'x*=%.2f UB*=%.4f\n", G, R, nd.nx, nd.gamma, length(X), loc_tkp_xstr(nd, xs), dot(nd.qx, xs), UBSTAR); flush(stdout)

function diag_jump(omp, lb_prev, lb)
    xv = all_variables(omp); xs_m = [v for v in xv if is_binary(v)]; t0v = [v for v in xv if !is_binary(v)][1]
    xm = Float64.(value.(xs_m) .> 0.5)
    @printf("\n[diag] LB 뜀: %.4f → %.4f. 상태 %s, 목적값 %.6f, 하한 %.6f, 상대 간격 %s, 노드 %s, x=%s, t0=%.6f, cut %d 개\n",
            lb_prev, lb, termination_status(omp), objective_value(omp), objective_bound(omp),
            string(try relative_gap(omp) catch; NaN end), string(try node_count(omp) catch; -1 end),
            loc_tkp_xstr(nd, xm), value(t0v), length(omp.ext[:cuts]))
    C = omp.ext[:cuts]; A = [c[1] for c in C]; Gm = reduce(hcat, [c[2] for c in C])'
    CV = A .+ Gm * Xm
    mval = [dot(nd.qx, X[j]) + max(-1e7, maximum(CV[:, j])) for j in eachindex(X)]
    jb = argmin(mval)
    @printf("[diag] 저장된 cut 이 함의하는 마스터 최적 (열거) = %.4f at x=%s\n", mval[jb], loc_tkp_xstr(nd, X[jb]))
    cvs = A .+ Gm * xs
    @printf("[diag] x* 에서 cut 최댓값 + q'x* = %.4f (Ours UB %.4f, 이보다 크면 무효 cut)\n", dot(nd.qx, xs) + max(-1e7, maximum(cvs)), UBSTAR)
    for c in sortperm(cvs; rev=true)[1:min(5, end)]
        @printf("   cut %4d: 값(x*)+q'x* = %.4f, |a| = %.3e, max|g| = %.3e\n", c, cvs[c] + dot(nd.qx, xs), abs(A[c]), maximum(abs.(C[c][2])))
    end
    @printf("[diag] 계수 범위: |a| 최대 %.3e, |g| 최대 %.3e, |g| 최소 (0 아님) %.3e\n", maximum(abs.(A)), maximum(abs.(Gm)),
            minimum(filter(>(0), abs.(Gm)); init=Inf))
    write_to_file(omp, joinpath(SP, "jump_g$(G)_r$(R).mps"))
    for nf in (0, 3)
        m, x, t0 = _nz_omp(nd; optimizer=GRB, cut_tighten=false)
        for (a, g) in C; @constraint(m, t0 >= a + dot(g, x)); end
        set_optimizer_attribute(m, "NumericFocus", nf); set_optimizer_attribute(m, "MIPGap", 0.0)
        optimize!(m)
        @printf("[diag] 새 마스터 (NumericFocus %d, MIPGap 0): 상태 %s, 목적값 %.4f, 하한 %.4f, x=%s\n", nf, termination_status(m),
                objective_value(m), objective_bound(m), loc_tkp_xstr(nd, Float64.(value.(x) .> 0.5)))
    end
    serialize(joinpath(SP, "jump_g$(G)_r$(R)_cuts.jls"), C)
    flush(stdout)
    error("diag: LB 뜀에서 멈춤")
end

const _PREV_LB = Ref(-Inf); const _NSOLVE = Ref(0)
function _nz_omp_solve!(omp)
    optimize!(omp)
    st = termination_status(omp)
    st == MOI.OPTIMAL || error("nz Benders 마스터: $st")
    lb = objective_bound(omp); _NSOLVE[] += 1
    _NSOLVE[] % 250 == 0 && (@printf("[diag] 마스터 %d 번, LB %.4f, 노드 %s\n", _NSOLVE[], lb, string(try node_count(omp) catch; -1 end)); flush(stdout))
    isfinite(_PREV_LB[]) && lb > _PREV_LB[] + 1e5 && diag_jump(omp, _PREV_LB[], lb)
    _PREV_LB[] = lb
    return lb
end

TL = parse(Float64, get(ENV, "TL", "1200")); _RT_DEADLINE[] = time() + TL
res = nz_belief_menu_benders(nd; optimizer=GRB, tol=5e-3, oracle=:alpha_bnb, bnb=:dr, oracle_gap=1e-3, nworkers=NW, time_limit=TL,
                             max_iter=10^7, local_first=true, local_time=60.0, bnb_kw=(ipopt_time=120.0,), verbose=false,
                             global_optimizer=GRBK, belief_cuts=true)
@printf("[diag] 뜀 없이 끝남: status=%s LB=%.6f UB=%.6f iters=%d x=%s\n", res[:status], res[:LB], res[:UB], res[:iters], loc_tkp_xstr(nd, res[:x]))
