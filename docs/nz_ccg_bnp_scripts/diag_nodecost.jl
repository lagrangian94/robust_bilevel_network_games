# 진단 (2026-12-18): S 20 과 S 50 의 α-B&B 노드 비용 나누어 재기. 저장소 코드는 그대로, NZ_NODELP_LOG 만 켬.
# 환경 변수: GEO, S, XS (예 "{9:200;10:300;15:200}"), T (초), NW (worker 수)
root = "/home/swkim/rbng_runs/wt_s50"
using JuMP, Gurobi, Printf, LinearAlgebra, Random, Serialization
import MathOptInterface as MOI
include("/home/swkim/rbng_runs/srv_src/loc_tkp_s20.jl"); include(joinpath(root, "nonzero_sum", "nz_omega.jl"))
include(joinpath(root, "nonzero_sum", "nz_benders.jl"))
G = parse(Int, ENV["GEO"]); S = parse(Int, ENV["S"]); XS = ENV["XS"]; T = parse(Float64, ENV["T"]); NW = parse(Int, ENV["NW"])
nd = make_loc_tkp(; g=G, S=S, seed=1, eps_hat=0.2, eps_tilde=0.2, delta=0.2 / 3, beta=0.4, lambdaU=1e4, NB=3)
K = nd.meta[:K]; tiers = nd.meta[:tiers]; nA = nd.meta[:nA]
xb = zeros(nd.nx)
for p in split(strip(XS, ['{', '}']), ';')
    i, t = parse.(Int, split(p, ':')); k = findfirst(==(t), round.(Int, tiers)); xb[(i - nA - 1) * K + k] = 1.0
end
loc_tkp_xstr(nd, xb) == XS || error("x 복원 실패: $(loc_tkp_xstr(nd, xb))")
hU = copy(nd.hU); hidx = nd.meta[:hidx]; sx = nd.meta[:site_x]
for i in nd.meta[:nA]+1:nd.meta[:nst]
    b = sum(tiers[(t - 1) % K + 1] * xb[t] for t in sx[i]; init=0.0); k = hidx(i, 1); (b > 0.5 && b < hU[k]) && (hU[k] = b)
end
ndh = nz_with_hU(nd, hU)
# 노드 LP 크기 (worker 하나 몫과 같은 구성으로 따로 만들어 셈)
env = Gurobi.Env(); mk() = (o = Gurobi.Optimizer(env); MOI.set(o, MOI.Silent(), true); MOI.set(o, MOI.RawOptimizerAttribute("Threads"), 1); o)
P = _nz_build_sep(ndh, xb; optimizer=mk)
_nz_dr_attach!(P, ndh, xb; optimizer=mk, vcut=true, cslift=true, fwd=true, kmc=true, dd=true)
@printf("SIZE g=%d S=%d nh=%d 변수 %d 제약 %d (분리 후보 행 제외)\n", G, S, nz_nh(ndh), num_variables(P.O.model),
        num_constraints(P.O.model; count_variable_in_set_constraints=false))
n0, w0, g0 = _NZ_LPN[], _NZ_LPWALL[], _NZ_LPGRB[]
gc0 = Base.gc_num().total_time
tt = @elapsed (res = nz_alpha_bnb_dr(ndh, xb; nworkers=NW, time_limit=T, rel_gap=1e-3, target=nothing, verbose=false, resp=true, dd=true))
@printf("RES g=%d S=%d NW=%d wall %.0fs 노드 %d 이완 %.0fs 범위 %.0fs 평가 %.0fs | LP %d 개, optimize! wall %.0fs, Gurobi %.0fs | GC 전체 %.0fs, safepoint 대기 %.1fs | V [%.2f, %.2f] 루트 %.2f 수치 %d\n",
        G, S, NW, tt, res[:nodes], res[:t_relax], res[:t_range], res[:t_eval], _NZ_LPN[] - n0, _NZ_LPWALL[] - w0, _NZ_LPGRB[] - g0,
        (Base.gc_num().total_time - gc0) / 1e9, res[:gc_wait], res[:LB], res[:UB], res[:root_UB], res[:numerr])
