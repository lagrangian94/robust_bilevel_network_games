# grb_tune_lab.jl — 고정 x̄ oracle 을 Gurobi Ω (NonConvex) 로 풀며 α-B&B 의 강화·Gurobi 파라미터를 하나씩 넣어 보는 실험실 (2026-12-01, 사용자 "alpha-bnb 에서 열심히 튜닝한 것들을
#   최대한 구로비에 넣을 수 있을 만큼 넣고 튜닝해서"). B&P 의 Gurobi oracle (ccgbp.jl ORACLE = grb) 에 쓸 구성을 고른다. 저장소 코드는 고치지 않음.
#   점은 md 11.33·11.34 의 고정 x̄ 와 목표 (srv_dd14_queue.sh 의 표). 정의역은 B&P 와 같음 (HUCAP + nz_presolve_hU 의 닫힌 거점 0 고정).
#   구성 (CFGS, 공백으로 나눔, 각 구성은 쉼표로 나눈 키=값):
#     rlt=0|1|2|3   nz_gurobi_rlt.jl 의 정적 RLT 단계 (0 = build_nz_omega 그대로, 2 = α-B&B 루트 RLT 와 같은 행, 3 = 2 + 여유 변수 곱으로 노드 McCormick 갱신)
#     tol=9|6       Feasibility·OptimalityTol 1e-9 + NumericFocus 2 (BD-G 기본) | 1e-6 + NumericFocus 0 (Gurobi 기본)
#     dr=0|1        α-B&B 의 루트 쌍대 범위 (꼭짓점 LP, 상자 [0, hU]) 행과 그 RLT 를 Ω 에 넣음 (add_root_dr!, 입지 전용)
#     cut=0|1       Cutoff = 목표 (α-B&B 의 tprune 과 같은 목표 가지치기: 상한 ≤ 목표인 노드를 버림, 끝까지 가면 CUTOFF = 인증)
#     그 밖의 키     Gurobi 파라미터 그대로 (예 MIPFocus=3, Cuts=2, Presolve=2, Heuristics=0)
#   환경 변수: PTS ("10 4", 지리 번호), CFGS, TLIM 600, GAP 1e-3, LAMU 1e4, GRB_DISP 60 (0 이면 Gurobi 로그 끔)
#   실행: julia -t 12,1 --project=. docs/nz_ccg_bnp_scripts/grb_tune_lab.jl
root = get(ENV, "ROOT", "C:/Users/user/robust_bilevel_network_games")
using JuMP, Gurobi, Printf, LinearAlgebra, Random
import MathOptInterface as MOI
include(joinpath(root, "nonzero_sum", "loc_tkp.jl")); include(joinpath(root, "nonzero_sum", "nz_omega.jl"))
include(joinpath(root, "nonzero_sum", "nz_benders.jl")); include(joinpath(root, "nonzero_sum", "nz_exact_eval.jl"))
include(joinpath(root, "nonzero_sum", "nz_belief_ccg.jl")); include(joinpath(root, "nonzero_sum", "nz_gurobi_rlt.jl"))
include(joinpath(root, "docs", "nz_ccg_bnp_scripts", "grb_oracle_cfg.jl"))
envf(k, d) = get(ENV, k, d)
const PTAB = Dict(9 => ("{5:300;12:200}", -2329.76), 10 => ("{4:200;13:300}", -2390.37), 4 => ("{10:200;15:400}", -2852.48), 11 => ("{5:300;9:300}", -2886.69),
                  7 => ("{4:200;5:300;9:200}", -3201.80), 12 => ("{8:200;14:400}", -3137.10), 3 => ("{8:300;13:200;15:300}", -3456.02),
                  1 => ("{3:300;10:200;15:300}", -3673.31), 2 => ("{4:300;9:200;13:200}", -3059.59), 8 => ("{7:300;10:200;13:200}", -3206.93),
                  15 => ("{8:200;10:300;14:200}", -3166.91), 14 => ("{8:200;9:200;13:200}", -2835.52), 6 => ("{6:300;10:200;15:300}", -3618.10),
                  5 => ("{4:200;7:200;12:300}", -3151.60))
pts = parse.(Int, split(envf("PTS", "10 4"))); cfgs = split(envf("CFGS", "rlt=0"))
tl = parse(Float64, envf("TLIM", "600")); gap = parse(Float64, envf("GAP", "1e-3")); lam = parse(Float64, envf("LAMU", "1e4")); disp = parse(Int, envf("GRB_DISP", "60"))
genv = Gurobi.Env(); nthr = Threads.nthreads()
function point(g)
    xs, tau = PTAB[g]
    nd = make_loc_tkp(; g=g, S=10, seed=1, eps_hat=0.2, eps_tilde=0.2, delta=0.2 / 3, beta=0.4, lambdaU=lam)
    K = nd.meta[:K]; tiers = nd.meta[:tiers]; nA = nd.meta[:nA]
    x̄ = zeros(nd.nx)
    for p in split(strip(xs, ['{', '}']), ";"; keepempty=false)
        i, t = parse.(Int, split(p, ":")); x̄[(i - nA - 1) * K + findfirst(==(Float64(t)), tiers)] = 1.0
    end
    loc_tkp_xstr(nd, x̄) == xs || error("x 복원 실패")
    hU = copy(nd.hU); hidx = nd.meta[:hidx]; sx = nd.meta[:site_x]           # HUCAP (ccgbp.jl nd_hucap 과 같음)
    for i in nA+1:nd.meta[:nst]
        b = sum(tiers[(t - 1) % K + 1] * x̄[t] for t in sx[i]; init=0.0)
        k = hidx(i, 1); (b > 0.5 && b < hU[k]) && (hU[k] = b)
    end
    nd = nz_with_hU(nd, hU)
    hUp, _ = nz_presolve_hU(nd, x̄)
    return nz_with_hU(nd, hUp), x̄, xs, tau
end
@printf("--- Gurobi oracle 실험실: 점 %s, 구성 %s, 상한 %.0fs, gap %.1e, 스레드 %d\n", string(pts), string(cfgs), tl, gap, nthr); flush(stdout)
for g in pts
    ndg, x̄, xs, tau = point(g)
    for c in cfgs
        d = grb_parsecfg(c)
        tb = @elapsed ((O, drs) = grb_build_omega(ndg, x̄, d; genv=genv, threads=nthr, disp=disp))
        drs === nothing || @printf("    [루트 쌍대 범위] 행 %d, 성분 %d 중 한 점 고정 %d, 폭 합 / 전역 폭 합 %.3f\n", drs.rows, drs.n, drs.fixed, drs.shrink)
        m = O.model
        @printf("=== 지리 %d x=%s 목표 %.2f 구성 %s (모형 %.1fs, 변수 %d, 행 %d)\n", g, xs, tau, c, tb, num_variables(m),
                num_constraints(m; count_variable_in_set_constraints=false)); flush(stdout)
        t = @elapsed (k = grb_solve_omega!(O, ndg, d; time_limit=tl, gap=gap, target=tau))
        out = k[:bound] <= tau ? "인증" : k[:value] > tau ? "막음" : "미결"
        @printf("RESULT g=%d cfg=%s %s %.1fs V in [%.4f, %.4f] 상한-목표 %.2f 노드 %d 상태 %s%s\n", g, c, out, t, k[:value], k[:bound], k[:bound] - tau,
                k[:nodes], string(k[:status]), k[:cutoff] ? " (Cutoff)" : ""); flush(stdout)
    end
end
