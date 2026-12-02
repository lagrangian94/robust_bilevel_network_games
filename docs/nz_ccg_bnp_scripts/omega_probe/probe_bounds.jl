# 2026-12-02 18시 (사용자 "제로섬에선 왜 구로비가 더 잘 풀린 거지?"): 같은 Gurobi oracle (ccgbp ORACLE=grb, 빈 GRB_CFG) 의 Ω 를
#   zero-sum 두 점과 입지 한 점에서 만들어 크기·쌍선형 항 수를 세고, 1 스레드로 루트만 (NodeLimit 1)·60 s 풀어 상한이 어떻게 움직이는지 본다.
#   점은 각 판의 최적해 x*. 서버 wt_orc (11.40 의 큐와 같은 코드), 입지 인스턴스는 loc_tkp_s20.jl (Julia 1.11 hash 고정판).
root = "/home/swkim/rbng_runs/wt_orc"
using JuMP, Gurobi, Printf, LinearAlgebra, Random, Statistics
import MathOptInterface as MOI
include("/home/swkim/rbng_runs/srv_src/loc_tkp_s20.jl"); include(joinpath(root, "nonzero_sum", "nz_omega.jl"))
include(joinpath(root, "nonzero_sum", "nz_benders.jl"))
include(joinpath(root, "nonzero_sum", "nz_gurobi_rlt.jl")); include(joinpath(root, "docs", "nz_ccg_bnp_scripts", "grb_oracle_cfg.jl"))
envf(k, d) = get(ENV, k, d)
NET = "grid5x5"; ZSEED = 42; ZGAMMA = 3; ZEPS = 0.3; ZBETA = 0.4; ZDELTA = 0.1
include(joinpath(@__DIR__, "zs_inst_part.jl"))
const GENV = Gurobi.Env()
function size_line(tag, nd, xb)
    hUp, _ = nz_presolve_hU(nd, xb); ndg = nz_with_hU(nd, hUp)
    O, _ = grb_build_omega(ndg, xb, Dict{String,String}(); genv=GENV, threads=1)
    m = O.model; nq = 0; nbil = 0
    for (F, Sx) in list_of_constraint_types(m)
        F <: QuadExpr || continue
        for c in all_constraints(m, F, Sx); nq += 1; nbil += length(constraint_object(c).func.terms); end
    end
    ob = objective_function(m); nbo = ob isa QuadExpr ? length(ob.terms) : 0
    nbin = num_constraints(m, VariableRef, MOI.ZeroOne)
    @printf("%-22s S %2d  n_h %3d (열린 %3d)  y %4d  행 %4d | Ω 변수 %5d (이진 %4d)  선형행 %5d  2차행 %4d  쌍선형 항 %5d (목적 %d)\n",
            tag, nd.S, nz_nh(nd), count(hUp .> 0), nz_ny(nd), nz_m(nd), num_variables(m), nbin,
            num_constraints(m; count_variable_in_set_constraints=false) - nq, nq, nbil, nbo); flush(stdout)
    return ndg
end
function bound_line(tag, ndg, xb)
    O, _ = grb_build_omega(ndg, xb, Dict{String,String}(); genv=GENV, threads=1); m = O.model
    αs = Set(O.v[:α][i] for i in 1:nz_nh(ndg))
    wα = Float64[]; wo = Float64[]; nαα = 0
    w(v) = (has_upper_bound(v) ? upper_bound(v) : (is_fixed(v) ? fix_value(v) : Inf)) - (has_lower_bound(v) ? lower_bound(v) : (is_fixed(v) ? fix_value(v) : -Inf))
    for (F, Sx) in list_of_constraint_types(m)
        F <: QuadExpr || continue
        for c in all_constraints(m, F, Sx), (p, _) in constraint_object(c).func.terms
            a, b = p.a, p.b
            if a in αs && !(b in αs); push!(wα, w(a)); push!(wo, w(b))
            elseif b in αs && !(a in αs); push!(wα, w(b)); push!(wo, w(a))
            else nαα += 1; push!(wo, max(w(a), w(b))); end
        end
    end
    q(v, p) = isempty(v) ? NaN : sort(v)[clamp(round(Int, p * length(v)), 1, length(v))]
    @printf("%-20s 쌍선형 %5d (α×다른 것 %d, 그 밖 %d) | α 폭 중앙 %.3g 최대 %.3g | 상대 인수 폭 중앙 %.3g  90%% %.3g  최대 %.3g  무한 %d\n",
            tag, length(wo), length(wα), nαα, q(wα, 0.5), q(wα, 1.0), q(wo, 0.5), q(wo, 0.9), q(wo, 1.0), count(isinf, wo)); flush(stdout)
end
zx(nd, idx) = (z = zeros(nd.nx); z[idx] .= 1.0; z)
for (net, sd, xs) in (("grid5x5", 42, [25, 28, 33]), ("sioux_falls", 3, [51, 52, 73]))
    global NET = net; global ZSEED = sd
    nd, _ = zs_instance(10, 1e4); xb = zx(nd, xs); hUp, _ = nz_presolve_hU(nd, xb); bound_line("zs $(net) s$(sd)", nz_with_hU(nd, hUp), xb)
end
ndl = make_loc_tkp(; g=10, S=10, seed=1, eps_hat=0.2, eps_tilde=0.2, delta=0.2 / 3, beta=0.4, lambdaU=1e4, NB=3)
K = ndl.meta[:K]; nA = ndl.meta[:nA]; tiers = ndl.meta[:tiers]
xl = zeros(ndl.nx); for (i, b) in ((4, 200.0), (13, 300.0)); xl[(i - nA - 1) * K + findfirst(==(b), tiers)] = 1.0; end
hUp, _ = nz_presolve_hU(ndl, xl); bound_line("loc g10 s1", nz_with_hU(ndl, hUp), xl)
println("BOUNDS DONE")
