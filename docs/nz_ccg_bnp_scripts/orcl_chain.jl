# orcl_chain.jl (docs/nz_ccg_bnp_scripts, md 11.37) — oracle (α-B&B) 하나를 토막 (CHUNK 초) 으로 이어 풀며 토막마다 전체 상태와 전선을 저장 (2026-11-30, 지리 14 S=20 인증 병목 실험실)
#  orcl_replay.jl 과 같은 준비 (HUCAP, 같은 x̄·인자). 환경 변수: GEO 14, S 20, XSTR, TAU, GAP, CHUNK 900, NCH 4, KW, TAG, RESUME (상태 파일, 이어 시작)
root = "C:/Users/user/robust_bilevel_network_games"
using JuMP, Gurobi, Printf, LinearAlgebra, Random, Serialization
import MathOptInterface as MOI
include(joinpath(root, "nonzero_sum", "loc_tkp.jl")); include(joinpath(root, "nonzero_sum", "nz_omega.jl"))
include(joinpath(root, "nonzero_sum", "nz_benders.jl")); include(joinpath(root, "nonzero_sum", "nz_exact_eval.jl"))
include(joinpath(root, "nonzero_sum", "nz_belief_ccg.jl"))
haskey(ENV, "ABB_PATCH") && include(ENV["ABB_PATCH"])
envf(k, d) = get(ENV, k, d)
g = parse(Int, envf("GEO", "14")); S = parse(Int, envf("S", "20")); lam = 1e4
xs = envf("XSTR", "{8:200;9:200;13:200}"); tau = parse(Float64, envf("TAU", "-2834.5412")); gap = parse(Float64, envf("GAP", "8.376e-4"))
chunk = parse(Float64, envf("CHUNK", "900")); nch = parse(Int, envf("NCH", "4")); tag = envf("TAG", "")
kw = eval(Meta.parse(envf("KW", "(dd=true, resp=true)")))
nd = make_loc_tkp(; g=g, S=S, seed=1, eps_hat=0.2, eps_tilde=0.2, delta=0.2 / 3, beta=0.4, lambdaU=lam)
K = nd.meta[:K]; tiers = nd.meta[:tiers]; nA = nd.meta[:nA]
x̄ = zeros(nd.nx)
for p in split(strip(xs, ['{', '}']), ";"; keepempty=false)
    i, t = parse.(Int, split(p, ":")); k = findfirst(==(Float64(t)), tiers); x̄[(i - nA - 1) * K + k] = 1.0
end
loc_tkp_xstr(nd, x̄) == xs || error("x 복원 실패")
hU = copy(nd.hU); hidx = nd.meta[:hidx]; sx = nd.meta[:site_x]
for i in nA+1:nd.meta[:nst]
    b = sum(tiers[(t - 1) % K + 1] * x̄[t] for t in sx[i]; init=0.0)
    k = hidx(i, 1); b > 0.5 && b < hU[k] && (hU[k] = b)
end
nd = nz_with_hU(nd, hU)
st = haskey(ENV, "RESUME") ? deserialize(ENV["RESUME"]) : nothing
tcum = st === nothing ? 0.0 : st.tcum; ncum = st === nothing ? 0 : st.ncum; state = st === nothing ? nothing : st.state
@printf("--- oracle 토막 g=%d S=%d x=%s 목표 %.4f gap %.2e 토막 %.0fs × %d, 스레드 %d, 인자 %s, 시작 누적 %.0fs\n", g, S, xs, tau, gap, chunk, nch, Threads.nthreads(), string(kw), tcum); flush(stdout)
for c in 1:nch
    t = @elapsed (res = nz_alpha_bnb_dr(nd, x̄; nworkers=max(1, Threads.nthreads() - 1), time_limit=chunk, rel_gap=gap, target=tau, verbose=true, log_every=120.0,
                                         resume=state, kw...))
    global state = res[:state]; global tcum += t; global ncum += res[:nodes]
    ubs = [n[3] for n in state.open]; thr = res[:LB] + gap * max(1.0, abs(res[:LB]))
    @printf("CHUNK %d 누적 %.0fs 노드 %d (이번 %d) V in [%.4f, %.4f] 열린 %d (상한 ≤ 목표 %d, (문턱 %.2f, 목표] %d) 이완 %.0fs 평가 %.0fs 범위 %.0fs MIP %d 수치 오류 %d gc %.1fs DD %s\n",
            c, tcum, ncum, res[:nodes], res[:LB], res[:UB], length(ubs), count(<=(tau), ubs), thr, count(u -> thr < u <= tau, ubs),
            res[:t_relax], res[:t_eval], res[:t_range], res[:range_mips], res[:numerr], res[:gc_wait], string(res[:dd_screen])); flush(stdout)
    serialize(@sprintf("chain_state_g%d%s.jls", g, tag), (state=state, tcum=tcum, ncum=ncum))
    boxes = [(l=n[1], u=n[2], ub=n[3], lo=n[4], hi=n[5], phib=n[7], eq=collect(n[8].eq)) for n in state.open]
    serialize(@sprintf("orep_front_g%d_S%d%s_c%d.jls", g, S, tag, c), (g=g, S=S, xs=xs, x=x̄, lam=lam, LB=res[:LB], UB=res[:UB], α=res[:α], root_UB=res[:root_UB], boxes=boxes, tcum=tcum))
    (res[:UB] <= tau || res[:LB] >= tau) && (println("끝: 결론"); break)
end
