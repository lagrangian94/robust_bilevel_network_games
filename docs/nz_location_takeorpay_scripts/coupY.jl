# dwLeanP.jl (2026-11-16 night) = dwLean.jl + SC_VSM: leader margin on B at-once units = VSM * v (price-based revenue f*h + p*spot, VSM = p/f). VSM = 1 is dwLean.jl.
# dwTier (2026-11-15): 자료 세계 (리더가 q̂ 를 추정) + 약정 물량 방식 + 거점별 용량 단계. dwS.jl (결정) 과 otS.jl (진짜 F 평가) 를 tkT.jl 의 결정 공간에 맞춰 합친 것.
#   결정 = (입지 ≤ 3 곳, 거점마다 용량 단계), x̄_i = b_i / bBmax 가 용량 행에만 들어감, s_i 는 용량 제약 안. 값은 개설비 없이 저장하고 점포 비용 q0 + c·b 는 사후.
#   리더: 표본 시나리오 10 개 (q̂ 균등). N = argmin V_N, D_ε = argmin V_D (TV(q̂, ε) ∩ 상자, 전체 열거), B_δ = argmin_{후보} V_N + adv_δ, C = argmin_{후보} V_Ch (ε̂ = 0.3, δ = 0.1).
#   후보 = 비용 시나리오별 V_N 상위·V_D 상위 + 총 용량 구간별 상위 입지. 평가 = 진짜 F 시험 표본 500 개의 CVaR, 소매상 belief = F 에서 새로 뽑은 N_F 개 × K 번.
#   출력 geo/dw/vn_<TAG>.csv (전체 결정), geo/dw/dw_<TAG>.csv (후보), geo/dw/sel_<TAG>.csv (비용 시나리오·모형별 결정), geo/oos/true/ot_<TAG>.csv (nf,k,x,J0). 저장소 코드는 include 만 한다.
root = "C:/Users/user/robust_bilevel_network_games"
const SPD = "C:/Users/user/AppData/Local/Temp/claude/C--Users-user-robust-bilevel-network-games/52fc5b93-ef5c-4aee-815c-8f3e7523e9c7/scratchpad/"
using JuMP, Gurobi, Printf, LinearAlgebra, Random, Distributions, Statistics
const GRB_ENV = Gurobi.Env()
GRB1() = (o = Gurobi.Optimizer(GRB_ENV); MOI.set(o, MOI.Silent(), true); MOI.set(o, MOI.RawOptimizerAttribute("Threads"), 1); o)
include(SPD * "geo/nz_data_geo2.jl")
include(SPD * "box/nz_exact_eval_box.jl"); include(joinpath(root, "nonzero_sum", "nz_resp_heuristic.jl"))
include(SPD * "geo/fac_builder_geo2.jl")
E(k, d) = get(ENV, k, d)
SEED = parse(Int, ENV["C0H_SEED"]); TAG = ENV["C0H_TAG"]; const β = parse(Float64, E("SC_BETA", "0.4")); const P = 800.0; const FR = parse(Float64, E("SC_FR", "0.25"))
const BB = parse(Float64, E("SC_BB", "300")); const WQ = 300.0; const NR = 20; const DS = parse.(Float64, split(E("DT_DS", "0.05,0.1,0.2,0.3"), ",")); const NOC = E("DT_NOC", "0") == "1"; const NOOT = E("DT_NOOT", "0") == "1"; const EDS = [0.1, 0.2, 0.3]
const TIERS = parse.(Float64, split(E("SC_TIERS", "200,250,300"), ",")); const SCEN = [(0.0, 2.5), (150.0, 2.0)]
const NCN = parse.(Int, split(E("DT_NCN", "12,6"), ",")); const NCD = parse.(Int, split(E("DT_NCD", "4,2"), ",")); const STRK = parse(Int, E("DT_STRK", "3")); const STRMIN = 450.0
const NFS = parse.(Int, split(E("DT_NF", "5,20"), ",")); const K = parse(Int, E("DT_K", "40")); const NT = parse(Int, E("DT_NT", "500")); const TSEED = 7770001
const MAXC = parse(Int, E("DT_MAXC", "0"))   # 시험용: 후보 수 상한 (0 = 제한 없음)
nd0 = make_sgb15_fac(; S=2, seed=SEED, dem=:region, p=P, f=FR * P, eps_hat=0.0, eps_tilde=0.0, beta=β, bB=BB)
const nA = nd0.meta[:nA]; const nst = nd0.meta[:nst]; const ncu = nd0.meta[:ncu]
"약정 물량 방식 (tkT.jl 과 같은 구성, s_i 를 용량 제약에 포함)"
function with_takeorpay(nd)
    m, ny = nz_m(nd), nz_ny(nd); S = nd.S; rres = nd.meta[:rres]; iyR = nd.meta[:iyR]; hidx = nd.meta[:hidx]; nB = nst - nA
    A = zeros(m + nB, ny + nB); A[1:m, 1:ny] = nd.A
    hrow = vcat(nd.hrow, zeros(Int, nB)); hcoef = vcat(nd.hcoef, zeros(nB))
    for (k, i) in enumerate(nA+1:nst)
        A[rres(i, 1), ny+k] = 1.0
        A[nd.meta[:rcap](i), ny+k] = 1.0
        for j in 1:ncu; A[m+k, iyR(i, j)] = -1.0; end
        A[m+k, ny+k] = -1.0; hrow[m+k] = hidx(i, 1); hcoef[m+k] = -1.0
    end
    return NZData(nd.name * "_top", A, vcat(nd.c, zeros(nB)), vcat(nd.ell, fill(-nd.meta[:v], nB)), vcat(nd.u, zeros(nB, S)), hrow, hcoef, vcat(nd.xrow, zeros(Int, nB)), vcat(nd.g, zeros(nB, S)), nd.W, nd.wvec, nd.c0, nd.hU,
        nd.nx, nd.x_allowed, nd.gamma, nd.qx, nd.S, nd.q_hat, nd.eps_hat, nd.eps_tilde, nd.beta,
        nd.thetaU, vcat(nd.piLU, zeros(nB)), vcat(nd.piFU, zeros(nB)), nd.lambdaU, vcat(nd.varpiU, fill(Inf, nB)), nd.meta)
end
const VSM = parse(Float64, E("SC_VSM", "1.0")); setvs!(ndx) = (iyS = ndx.meta[:iyS]; for i in nA+1:nst, j in 1:ncu; ndx.ell[iyS(i, j)] = -VSM * ndx.meta[:v]; end; ndx); mk(S, seed) = setvs!(with_takeorpay(make_sgb15_fac(; S=S, seed=seed, dem=:region, p=P, f=FR * P, eps_hat=0.0, eps_tilde=0.0, beta=β, quota=vcat(fill(WQ, nA), fill(WQ, nst - nA)), bB=BB)))
nd = mk(10, SEED); const BBMAX = nd.meta[:bB]; @assert maximum(TIERS) <= BBMAX + 1e-9
const S = nd.S; const q = nd.q_hat; nh = nz_nh(nd); nh == nst || error("h 가 거점별이 아님: nh=$nh nst=$nst"); const apess = vcat(nd.hU[1:nA], zeros(nh - nA))
dstr(sites, lv) = "{" * join(["$(i):$(round(Int, b))" for (i, b) in zip(sites, lv)], ";") * "}"
function xfrac(sites, lv); v = zeros(nd.nx); for (i, b) in zip(sites, lv); v[i] = b / BBMAX; end; v; end
const BOXT = parse(Float64, E("SC_BOXT", "0")); const BOXTB = parse(Float64, E("SC_BOXTB", "0")); boxw(r, t) = t > 0 ? 2t * r .* q : fill(2r / sqrt(S), S)   # box half-width of a ball of radius r
function cvar(Z, p)
    ord = sortperm(Z; rev=true); cap = p ./ (1 - β); rest = 1.0; val = 0.0
    for s in ord; m = min(cap[s], rest); val += m * Z[s]; rest -= m; rest <= 1e-12 && break; end
    return val
end
"max_a CVaR^a[Z]: a ∈ TV(q̂, ε) ∩ 상자 (Γ = 2ε/√S), (δ 유한이면) TV(a, d) ≤ δ"
function worst(Z, d, δ, eps)
    Γ = boxw(eps, BOXT); m = Model(GRB1); lo = max.(0.0, q .- Γ); hi = min.(1.0, q .+ Γ)
    @variable(m, lo[s] <= a[s=1:S] <= hi[s]); @variable(m, t[1:S] >= 0); @variable(m, w[1:S] >= 0)
    @constraint(m, sum(a) == 1); @constraint(m, [s=1:S], t[s] >= a[s] - q[s]); @constraint(m, [s=1:S], t[s] >= q[s] - a[s]); @constraint(m, sum(t) <= 2eps)
    if isfinite(δ)
        @variable(m, u[1:S] >= 0); @constraint(m, [s=1:S], u[s] >= a[s] - d[s]); @constraint(m, [s=1:S], u[s] >= d[s] - a[s]); @constraint(m, sum(u) <= 2δ)
    end
    @constraint(m, [s=1:S], w[s] <= a[s] / (1 - β)); @constraint(m, sum(w) == 1); @objective(m, Max, dot(w, Z)); optimize!(m)
    return termination_status(m) == MOI.OPTIMAL ? (objective_value(m), value.(a)) : (-Inf, nothing)
end
function ball_pts(t, rng)
    pts = Vector{Vector{Float64}}()
    for i in 1:S, j in 1:S
        i == j && continue
        d = copy(q); m = min(t, d[i]); d[i] -= m; d[j] += m
        rest = t - m; k = 1; o = sortperm(q; rev=true)
        while rest > 1e-12 && k <= S
            s = o[k]; (s == j || d[s] <= 0) && (k += 1; continue); mm = min(rest, d[s]); d[s] -= mm; d[j] += mm; rest -= mm; k += 1
        end
        push!(pts, d)
    end
    for _ in 1:NR
        Q = rand(rng, Dirichlet(0.5 .* ones(S))); dd = 0.5 * sum(abs.(Q .- q)); dd < 1e-9 && continue
        d = q .+ (t / dd) .* (Q .- q); minimum(d) >= 0 && push!(pts, d ./ sum(d))
    end
    return pts
end
"belief ball of radius t WITH the proportional box (SC_BOXTB): NVB random extreme points (mass t taken from some scenarios, at most the box width each, and given to others) + NR random directions inside the box"
const NVB = parse(Int, E("SC_NVB", "150"))
function ball_pts_box(t, rng)
    Γ = boxw(t, BOXTB); pts = Vector{Vector{Float64}}()
    for _ in 1:NVB
        p = randperm(rng, S); d = copy(q); rest = t; k = 1
        while rest > 1e-12 && k <= S; s = p[k]; mm = min(rest, Γ[s], d[s]); d[s] -= mm; rest -= mm; k += 1; end
        kd = k - 1; rest = t; k = S
        while rest > 1e-12 && k > kd; s = p[k]; mm = min(rest, Γ[s]); d[s] += mm; rest -= mm; k -= 1; end
        rest <= 1e-9 && push!(pts, d)
    end
    for _ in 1:NR, _ in 1:200
        Q = rand(rng, Dirichlet(0.5 .* ones(S))); dd = 0.5 * sum(abs.(Q .- q)); dd < 1e-9 && continue
        d = q .+ (t / dd) .* (Q .- q); (minimum(d) >= 0 && all(abs.(d .- q) .<= Γ .+ 1e-9)) && (push!(pts, d ./ sum(d)); break)
    end
    return unique(x -> round.(x; digits=8), pts)
end
const EPS = 0.3; const DEL = EPS / 3; const ΓC = 2EPS / sqrt(S); const NS = 60; const NRD = 30; const RND = 3
function belief_pts(rng)
    pts = [copy(q)]
    for t in (0.1, 0.2, 0.3)
        kf = ceil(Int, t / 0.1 - 1e-9); kt = ceil(Int, t / ΓC - 1e-9)
        for _ in 1:NS
            p = randperm(rng, S); d = copy(q); d[p[1:kf]] .-= t / kf; d[p[kf+1:kf+kt]] .+= t / kt; push!(pts, d)
        end
        for _ in 1:NRD
            Q = rand(rng, Dirichlet(0.5 .* ones(S))); dd = 0.5 * sum(abs.(Q .- q)); dd < 1e-9 && continue
            d = q .+ (t / dd) .* (Q .- q); (minimum(d) >= 0 && maximum(abs.(d .- q)) <= ΓC + 1e-9) && push!(pts, d ./ sum(d))
        end
    end
    return unique(x -> round.(x; digits=8), pts)
end
"결정 x̄ 의 belief d ↦ 시나리오별 φ (개설비 없음)"
function evalx(x̄)
    R = _nz_build_resp(nd, x̄; optimizer=GRB1); hc = Dict{Vector{Float64},Vector{Float64}}(); dc = Dict{Vector{Float64},Vector{Float64}}()
    return d -> get!(dc, round.(d; digits=8)) do
        h = _nz_resp!(R, nd, d, apess); h === nothing && error("응답 실패")
        get!(() -> nz_recourse_values(nd, x̄, h)[2], hc, round.(h; digits=6))
    end
end
# coupY.jl (2026-11-19 night) = dwLeanB.jl lines 1-117 + this body.  Ledger 4.36: remove the candidate restriction of Belief-DR (B0.1, B0.2, B0.3) and of Coupled with delta = 0 and delta = 0.6 (r = 0.3),
#   the same way as coupX.jl (ledger 4.35) did for Coupled with delta = r/3.
#   Belief-DR   V_B(x) = max { CVaR_q̂[phi(x, h(x, d))] : d in the belief points of the balls of radius <= t }  >=  V0 (d = q̂).  Same points as dwLeanB.jl / dwB3W.jl (seed hash((9292, SEED, round(1000 t))), box SC_BOXTB).
#   Coupled     as coupX.jl with coupling radius CP_DL given per run:  delta = 0 -> lower bound V0 (d = a = q̂),  delta = 0.6 >= 2 r (product set) -> lower bound V_D at radius 0.3 (d = q̂, a free).
#   A decision outside the candidates can be chosen only if (lower bound + store cost) < the best found.  All such decisions are evaluated with the same search as the stored run, stopping as soon as
#   the value + cost reaches the current best; a decision that finishes below the current best gets the pair moves (two rounds) before it becomes the new best.
#   Old choice = the evaluated choice of the model in sel_dwps3d (cost table 2), so ties in the stored values cannot swap it.  Deep validation as coupX.jl (NDEEP new extreme points of U(t) and U(t/2), seeds 9899, then pair moves).
#   Output geo/dw/cpe_<cfg>_<lab>_g_s.csv (x,n,cap,LB,V0,VD,VC,full,improved; VC = V_B for Belief-DR, VD = NaN) and sele_<cfg>_<lab>_g_s.csv (model <lab>e).  Existing files are only read.
#   Test: CX_MAX, CX_CHECK, CX_SUF as coupX.jl.
const CCFG = E("CP_CFG", "dwps3"); const GG = ENV["FB_G"]; const NPT = parse(Int, E("CP_NPT", "30")); const KS = 2
const XMAX = parse(Int, E("CX_MAX", "0")); const XCHK = parse(Int, E("CX_CHECK", "0")); const XSUF = E("CX_SUF", "")
BOXT == BOXTB || error("coupY assumes the same box for data and belief (SC_BOXT = SC_BOXTB)")
#              label   radius kind candidate file                      LB column  delta  old model in sel_<cfg>d
const ALLRUNS = [("B0.1", 0.1, :B, "dw_$(CCFG)",               "V0",    NaN, "B0.1"),
                 ("B0.2", 0.2, :B, "dw_$(CCFG)",               "V0",    NaN, "B0.2"),
                 ("B0.3", 0.3, :B, "dwx_$(CCFG)_B0.3",         "V0",    NaN, "B0.3"),
                 ("Cd0.6", 0.3, :C, "cpx_$(CCFG)_Cd0.6",       "VD0.3", 0.6, "Cd0.6"),
                 ("Cd0.0", 0.3, :C, "cpx_$(CCFG)_Cd0.0",       "V0",    0.0, "Cd0.0")]
const RUNS = [r for r in ALLRUNS if r[1] in split(E("CX_RUNS", "B0.1,B0.2,B0.3,Cd0.6,Cd0.0"), ",")]
t0 = time()
SITES = [collect(c) for k in 1:3 for c in Iterators.product(ntuple(_ -> 1:nd.nx, k)...) if issorted(collect(c)) && allunique(collect(c))]
ALLD = [(s, collect(lv)) for s in SITES for lv in Iterators.product(ntuple(_ -> TIERS, length(s))...)]; LAB = [dstr(s, lv) for (s, lv) in ALLD]; IDX = Dict(LAB[i] => i for i in eachindex(LAB))
const Q0, CC = SCEN[KS]; CST = [Q0 * length(s) + CC * sum(lv) for (s, lv) in ALLD]; CAP = [sum(lv) for (s, lv) in ALLD]
tag0 = "$(CCFG)_g$(GG)_s$(SEED)"
VNL = [split(l, ",") for l in readlines(SPD * "geo/dw/vn_$(tag0).csv")]; VH = String.(VNL[1]); length(VNL) - 1 == length(ALLD) || error("vn_$(tag0).csv has $(length(VNL) - 1) decisions, expected $(length(ALLD))")
vncol(k) = (j = findfirst(==(k), VH); j === nothing && error("vn file has no column $k"); v = zeros(length(ALLD)); for r in VNL[2:end]; v[IDX[String(r[1])]] = parse(Float64, r[j]); end; v)
const V0ALL = vncol("V0")
SELD = [split(l, ",") for l in readlines(SPD * "geo/dw/sel_$(CCFG)d_g$(GG)_s$(SEED).csv")[2:end]]
oldsel(m) = (r = [r for r in SELD if r[1] == string(KS) && r[4] == m]; length(r) == 1 || error("sel_$(CCFG)d has $(length(r)) rows for model $m"); IDX[String(r[1][5])])
function set_pts(r, rng, n)
    Γ = boxw(r, BOXT); pts = Vector{Vector{Float64}}()
    for _ in 1:n
        p = randperm(rng, S); d = copy(q); rest = r; k = 1
        while rest > 1e-12 && k <= S; s = p[k]; mm = min(rest, Γ[s], d[s]); d[s] -= mm; rest -= mm; k += 1; end
        kd = k - 1; rest = r; k = S
        while rest > 1e-12 && k > kd; s = p[k]; mm = min(rest, Γ[s]); d[s] += mm; rest -= mm; k -= 1; end
        rest <= 1e-9 && push!(pts, d)
    end
    return unique(x -> round.(x; digits=8), pts)
end
inset(d, r) = (Γ = boxw(r, BOXT); minimum(d) >= -1e-12 && all(abs.(d .- q) .<= Γ .+ 1e-9) && 0.5 * sum(abs.(d .- q)) <= r + 1e-9)
# ---- Coupled: point search of coupW.jl / coupX.jl (identical code, coupling radius dl)
function searchC(phi, eps, dl, PTS, cut)
    val(d) = worst(phi(d), d, dl, eps)
    Zq = phi(q); v0 = cvar(Zq, q); vD, aD = worst(Zq, q, Inf, eps); isfinite(vD) || error("worst-case LP failed")
    best, _ = val(q); bd = copy(q); best >= cut && return v0, vD, best, bd, false
    for d in (aD, 0.5 .* (aD .+ q)); inset(d, eps) || continue; v, _ = val(d); v > best && (best = v; bd = d); end
    best >= cut && return v0, vD, best, bd, false
    d = bd
    for _ in 1:3
        _, a = val(d); (a === nothing || !inset(a, eps)) && break
        v, _ = val(a); v > best && (best = v; bd = a); maximum(abs.(a .- d)) < 1e-9 && break; d = a
    end
    best >= cut && return v0, vD, best, bd, false
    for d in PTS; v, _ = val(d); v > best && (best = v; bd = d); best >= cut && return v0, vD, best, bd, false; end
    return v0, vD, best, bd, true
end
# ---- Belief-DR: the stored points of the balls of radius <= t, truth = q̂
const BPT = Dict(t => (BOXTB > 0 ? ball_pts_box : ball_pts)(t, MersenneTwister(hash((9292, SEED, round(Int, 1000t))))) for t in (0.1, 0.2, 0.3))
function searchB(phi, t, cut)
    v0 = cvar(phi(q), q); best = v0; bd = copy(q); best >= cut && return v0, NaN, best, bd, false
    for tt in (0.1, 0.2, 0.3)
        tt > t + 1e-9 && break
        for d in BPT[tt]; v = cvar(phi(d), q); v > best && (best = v; bd = d); best >= cut && return v0, NaN, best, bd, false; end
    end
    return v0, NaN, best, bd, true
end
"value of belief d for the run: Coupled = worst over a, Belief-DR = CVaR at q̂"
bval(phi, d, kind, eps, dl) = kind === :C ? worst(phi(d), d, dl, eps)[1] : cvar(phi(d), q)
"pair moves (two rounds) from the belief bd; stops once the value reaches cut"
function improve(phi, kind, eps, dl, best, bd, cut)
    Γ = boxw(eps, BOXT); imp = true; rounds = 0
    while imp && rounds < 2
        imp = false; rounds += 1; base = bd
        for i1 in 1:S, j1 in 1:S
            i1 == j1 && continue
            for mm in (Γ[i1], Γ[i1] / 2)
                d = copy(base); m = min(mm, d[i1]); m <= 1e-9 && continue; d[i1] -= m; d[j1] += m
                inset(d, eps) || continue
                v = bval(phi, d, kind, eps, dl); v > best + 1e-7 && (best = v; bd = d; imp = true)
                best >= cut && return best, bd
            end
        end
    end
    return best, bd
end
const NDEEP = parse(Int, E("CX_NDEEP", "300")); const DEEPALL = E("CX_DEEPALL", "0") == "1"
function deep(phi, kind, eps, dl, best, bd, PD)
    for d in PD; v = bval(phi, d, kind, eps, dl); v > best && (best = v; bd = d); end
    return improve(phi, kind, eps, dl, best, bd, Inf)
end
for (lab, eps, kind, src, lbk, dl0, oldm) in RUNS
    t1 = time(); dl = kind === :C ? dl0 : NaN; LB = vncol(lbk); pickbd = copy(q)
    PTS = vcat(set_pts(eps, MersenneTwister(hash((9898, SEED, 1))), NPT), set_pts(eps / 2, MersenneTwister(hash((9898, SEED, 2))), NPT))
    srch(phi, cut) = kind === :C ? searchC(phi, eps, dl, PTS, cut) : searchB(phi, eps, cut)
    CR = [split(l, ",") for l in readlines(SPD * "geo/dw/$(src)_g$(GG)_s$(SEED).csv")]; hd = String.(CR[1])
    cand = [IDX[String(r[1])] for r in CR[2:end]]; nc = length(cand)
    if kind === :C
        hd == ["x", "n", "cap", "V0", "VD", "VC", "tv_d_q"] || error("unexpected header in $src"); VCc = [parse(Float64, r[6]) for r in CR[2:end]]
    else
        ka = findfirst(==("adv$(eps)"), hd); ka === nothing && error("no column adv$(eps) in $src"); k0 = findfirst(==("V0"), hd)
        VCc = [parse(Float64, r[k0]) + parse(Float64, r[ka]) for r in CR[2:end]]
    end
    old = oldsel(oldm); b = findfirst(==(old), cand); b === nothing && error("$oldm choice $(LAB[old]) is not a candidate")
    thr0 = VCc[b] + CST[old]; minimum(VCc .+ CST[cand]) >= thr0 - 1e-3 || error("$oldm choice $(LAB[old]) is not the best candidate: $(thr0) vs $(minimum(VCc .+ CST[cand]))")
    thr = thr0; pick = old
    if XCHK > 0   # consistency with the stored run: same search must give the stored value (Coupled: at most the stored value, which may include pair moves)
        dmax = 0.0
        for ci in 1:min(XCHK, nc)
            phi = evalx(xfrac(ALLD[cand[ci]]...)); v0, vD, vc, bdc, fin = srch(phi, Inf)
            if kind === :C
                vci = improve(phi, kind, eps, dl, vc, bdc, Inf)[1]; @printf("  CHECK %s %s: with pair moves %.4f\n", lab, LAB[cand[ci]], vci)
            end
            abs(v0 - V0ALL[cand[ci]]) < 1e-3 || error("V0 of $(LAB[cand[ci]]) differs from the stored enumeration")
            vc <= VCc[ci] + 1e-3 || error("search above the stored value for $(LAB[cand[ci]]): $vc vs $(VCc[ci])"); kind === :B && abs(vc - VCc[ci]) > 1e-3 && error("Belief-DR search differs from the stored value for $(LAB[cand[ci]]): $vc vs $(VCc[ci])")
            dmax = max(dmax, VCc[ci] - vc); @printf("  CHECK %s %s: stored %.4f, here %.4f\n", lab, LAB[cand[ci]], VCc[ci], vc)
        end
        @printf("CHECK %s: %d candidates, stored minus recomputed at most %.4f\n", lab, min(XCHK, nc), dmax); flush(stdout)
    end
    inc = Set(cand); EX = [i for i in eachindex(ALLD) if !(i in inc) && LB[i] + CST[i] < thr0 - 1e-6]; EX = EX[sortperm(collect(zip(LB[EX] .+ CST[EX], LAB[EX])))]; nex = length(EX)
    XMAX > 0 && (EX = EX[1:min(XMAX, nex)])
    rows = String[]; nev = 0; nfull = 0; nimp = 0
    for i in EX
        LB[i] + CST[i] >= thr - 1e-6 && break   # sorted by the lower bound: the rest is excluded by the improved best
        phi = evalx(xfrac(ALLD[i]...)); v0, vD, vc, bd, fin = srch(phi, thr - CST[i]); nev += 1; nfull += fin; imp = false
        abs(v0 - V0ALL[i]) < 1e-3 || error("V0 of $(LAB[i]) differs from the stored enumeration: $v0 vs $(V0ALL[i])")
        if fin
            vc, bd = improve(phi, kind, eps, dl, vc, bd, thr - CST[i]); imp = true; nimp += 1
            (vc + CST[i], LAB[i]) < (thr, LAB[pick]) && (thr = vc + CST[i]; pick = i; pickbd = bd)
        end
        push!(rows, string(LAB[i], ",", length(ALLD[i][1]), ",", @sprintf("%.0f", CAP[i]), ",", @sprintf("%.4f,%.4f,%.4f,%.4f", LB[i], v0, vD, vc), ",", Int(fin), ",", Int(imp)))
        nev % 100 == 0 && GC.gc()
    end
    open(SPD * "geo/dw/cpe_$(CCFG)_$(lab)_g$(GG)_s$(SEED)$(XSUF).csv", "w") do io; println(io, "x,n,cap,LB,V0,VD,VC,full,improved"); for r in rows; println(io, r); end; end
    @printf("SELE %s g%s seed %d: old=%s new=%s changed %d, objective old %.4f new %.4f, cap old %.0f new %.0f, not excluded %d, evaluated %d, finished %d, improved %d, %.0f s\n",
        lab, GG, SEED, LAB[old], LAB[pick], Int(pick != old), thr0, thr, CAP[old], CAP[pick], nex, nev, nfull, nimp, time() - t1); flush(stdout)
    # deep validation: the old choice always, the new choice if it differs; the change is kept only if it holds at the deep values
    PD = vcat(set_pts(eps, MersenneTwister(hash((9899, SEED, 1))), NDEEP), set_pts(eps / 2, MersenneTwister(hash((9899, SEED, 2))), NDEEP))
    fin_pick = old; vnd = NaN; holds = -1; vor = NaN; vod = NaN
    if pick != old || DEEPALL   # the deep values only matter for the comparison; CX_DEEPALL = 1 also measures them when the choice is unchanged
        phio = evalx(xfrac(ALLD[old]...)); _, _, vo, bo, _ = srch(phio, Inf); vo, bo = improve(phio, kind, eps, dl, vo, bo, Inf)
        vor = vo; vod, _ = deep(phio, kind, eps, dl, vo, bo, PD); vod = max(vod, VCc[b])
    end
    if pick != old
        phin = evalx(xfrac(ALLD[pick]...)); vnd, _ = deep(phin, kind, eps, dl, thr - CST[pick], pickbd, PD)
        holds = Int((vnd + CST[pick], LAB[pick]) < (vod + CST[old], LAB[old])); holds == 1 && (fin_pick = pick)
    end
    open(SPD * "geo/dw/sele_$(CCFG)_$(lab)_g$(GG)_s$(SEED)$(XSUF).csv", "w") do io; println(io, "scen,q0,c,model,x"); println(io, KS, ",", Q0, ",", CC, ",", lab, "e,", LAB[fin_pick]); end
    @printf("DEEP %s g%s seed %d: %d deep points, old stored %.4f recomputed %.4f deep %.4f, new found %.4f deep %.4f, holds %d, final=%s, %.0f s\n",
        lab, GG, SEED, length(PD), VCc[b], vor, vod, thr - CST[pick], vnd, holds, LAB[fin_pick], time() - t1); flush(stdout)
    GC.gc()
end
@printf("CY_DONE g%s seed %d: %.0f s\n", GG, SEED, time() - t0)
