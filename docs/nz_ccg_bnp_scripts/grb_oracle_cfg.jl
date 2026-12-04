# grb_oracle_cfg.jl — Gurobi 로 Ω 를 직접 푸는 oracle 의 구성 (2026-12-01, 사용자 "alpha-bnb 에서 열심히 튜닝한 것들을 최대한 구로비에 넣고 튜닝해서").
#   ccgbp.jl (ORACLE = grb, 구성 = 환경 변수 GRB_CFG) 와 grb_tune_lab.jl 이 같이 쓴다. 저장소 nonzero_sum 코드는 고치지 않고 부르기만 함.
#   구성 문자열 = 쉼표로 나눈 키=값. 빈 문자열이면 BD-G 전역 단계 (nz_bd_kkt.jl 의 _nz_omega_global!) 와 같은 풀이.
#     rlt=0|1|2|3   nz_gurobi_rlt.jl 의 정적 RLT (0 = build_nz_omega 그대로, 2 = α-B&B 루트 RLT 와 같은 행, 3 = 2 + 여유 변수 곱으로 노드 McCormick 갱신)
#     dr=0|1        α-B&B 의 루트 쌍대 범위 (꼭짓점 LP, 상자 [0, hU]) 와 그 RLT 를 행으로 (add_root_dr!, 꼭짓점 LP 전제가 성립하는 입지 전용)
#     tol=9|6       Feasibility·OptimalityTol 1e-9 + NumericFocus 2 (build_nz_omega 기본) | 1e-6 + NumericFocus 0 (Gurobi 기본)
#     cut=0|1       Cutoff = 목표 (α-B&B 의 목표 가지치기와 같음: 상한 ≤ 목표인 노드를 버림, 끝까지 가면 CUTOFF = V ≤ 목표 인증)
#     그 밖의 키     Gurobi 파라미터 그대로 (예 MIPFocus=3, Cuts=2)
#   필요한 것 (부르는 쪽이 먼저 include): loc_tkp.jl, nz_omega.jl, nz_benders.jl (α-B&B 포함), nz_gurobi_rlt.jl

function grb_parsecfg(c::AbstractString)
    d = Dict{String,String}()
    for kv in split(c, ","; keepempty=false)
        p = split(kv, "="); length(p) == 2 || error("grb_oracle_cfg: 구성 항목 '$kv' 가 키=값 이 아님")
        d[strip(p[1])] = strip(p[2])
    end
    for k in ("rlt", "dr", "tol", "cut")
        haskey(d, k) && !(d[k] in (k == "rlt" ? ("0", "1", "2", "3") : k == "tol" ? ("9", "6") : ("0", "1"))) && error("grb_oracle_cfg: $k = $(d[k]) 는 허용 값이 아님")
    end
    return d
end

"""α-B&B 의 루트 쌍대 범위 (꼭짓점 LP, 상자 [0, hU]) 를 Ω 에 행으로: σlo r ≤ ϖ ≤ σhi r, σlo d ≤ π̃ ≤ σhi d 와 범위 × α 상자의 RLT (R1~R4, ζW·ζL).
유효성은 α-B&B 노드 완화와 같은 논증 (Ω 의 최적해에서 ϖ = r σ(α), π̃ = d σ'(α)) 이라 최적값을 바꾸지 않음. 꼭짓점 LP 전제는 입지에서만 확인됨."""
function add_root_dr!(O, nd, x̄, genv)
    lpo() = (o = Gurobi.Optimizer(genv); MOI.set(o, MOI.Silent(), true); MOI.set(o, MOI.RawOptimizerAttribute("Threads"), 1); o)
    P = _nz_build_sep(nd, x̄; optimizer=lpo)
    DR = _nz_dr_attach!(P, nd, x̄; optimizer=lpo, dd=false)
    lo0, hi0 = _nz_dr_global(nd, DR)
    CL = [_nz_dr_build_corner(nd, x̄, s; optimizer=lpo) for s in 1:nd.S]
    nh = nz_nh(nd); l = zeros(nh); u = copy(nd.hU)
    lo, hi = _nz_dr_corner_ranges(CL, DR, nd, x̄, l, u, lo0, hi0)
    m = O.model; v = O.v; nrow = 0
    for (a, k) in enumerate(DR.Hk), s in 1:nd.S
        i = nd.hrow[k]; L, H, ui = lo[a, s], hi[a, s], u[i]
        ϖ = v[:ϖ][k, s]; π = v[:π̃][k, s]; r = v[:r][s]; d = v[:d][s]; zW = v[:ζW][DR.jj[a], s]; zL = v[:ζL][i, s]
        @constraint(m, ϖ <= H * r); @constraint(m, ϖ >= L * r); @constraint(m, π <= H * d); @constraint(m, π >= L * d); nrow += 4
        for (cz, cw, cl, cr) in ((1.0, 0.0, -L, 0.0), (-1.0, ui, L, -L * ui), (-1.0, 0.0, H, 0.0), (1.0, -ui, -H, H * ui))   # R1~R4 (l = 0)
            sc = 1.0 / max(1.0, abs(cw), abs(cl), abs(cr))
            @constraint(m, sc * (cz * zW + cw * ϖ + cl * zL + cr * r) >= 0); nrow += 1
        end
    end
    w = hi .- lo; gw = hi0 .- lo0
    return (rows=nrow, n=length(w), fixed=count(<=(1e-4), w), shrink=sum(w) / max(sum(gw), 1e-12))
end

"구성 d 로 Ω 를 만든다 (x̄ 의 목적까지). 돌려주는 값: (O, 루트 쌍대 범위 요약 또는 nothing)"
function grb_build_omega(nd, x̄, d::Dict; genv, threads::Int, disp::Int=0)
    lv = parse(Int, get(d, "rlt", "0"))
    get(d, "dr", "0") == "1" && get(nd.meta, :kind, nothing) != :location && error("grb_oracle_cfg: dr = 1 은 꼭짓점 LP 전제가 확인된 입지 전용 (zero-sum 최대흐름에서는 틀림, md 11.29)")
    grbo() = (o = Gurobi.Optimizer(genv); MOI.set(o, MOI.RawOptimizerAttribute("Threads"), threads);
              MOI.set(o, MOI.RawOptimizerAttribute("DisplayInterval"), max(disp, 1)); o)
    O = lv == 0 ? build_nz_omega(nd; optimizer=grbo, silent=disp == 0) : build_nz_omega_rlt(nd; optimizer=grbo, level=lv, silent=disp == 0)
    m = O.model
    drs = get(d, "dr", "0") == "1" ? add_root_dr!(O, nd, x̄, genv) : nothing
    if get(d, "tol", "9") == "6"
        for (k, v) in (("FeasibilityTol", 1e-6), ("OptimalityTol", 1e-6), ("NumericFocus", 0)); set_optimizer_attribute(m, k, v); end
    end
    for (k, v) in d
        k in ("rlt", "tol", "cut", "dr") && continue
        set_optimizer_attribute(m, k, occursin(r"^-?[0-9]+$", v) ? parse(Int, v) : parse(Float64, v))
    end
    nz_set_objective!(O, nd, x̄)
    return O, drs
end

"""만든 Ω 를 목표 τ 로 푼다 (BestObjStop = BestBdStop = τ, cut = 1 이면 Cutoff = τ). 돌려주는 Dict: :value (incumbent, 없으면 −Inf),
:bound (상한. Cutoff 로 끝나면 τ = V ≤ τ 인증), :status, :raw, :α, :cutoff (Cutoff 로 끝났는지), :nodes"""
function grb_solve_omega!(O, nd, d::Dict; time_limit, gap, target)
    m = O.model; cut = get(d, "cut", "0") == "1"
    set_time_limit_sec(m, time_limit); set_optimizer_attribute(m, "MIPGap", gap)
    set_optimizer_attribute(m, "BestObjStop", target); set_optimizer_attribute(m, "BestBdStop", target)
    cut && set_optimizer_attribute(m, "Cutoff", target)
    optimize!(m)
    st = termination_status(m); raw = raw_status(m); hv = has_values(m)
    iscut = cut && occursin("utoff", raw)
    st in (MOI.OPTIMAL, MOI.TIME_LIMIT, MOI.OBJECTIVE_LIMIT) || iscut || error("grb_oracle_cfg: Ω 풀이 상태 $st ($raw)")
    # 2026-12-04 (계획 C3, L3 시드 3 오류): Gurobi 가 프리솔브 뒤 Ω 를 연속 모형 (곱이 사라진 LP·볼록 QP) 으로 풀면 ObjBound 속성이 없어
    #   objective_bound 가 GetAttributeNotAllowed 를 던진다. 그때는 OPTIMAL 이면 값이 곧 최적값 (= 상한), 아니면 상한 정보가 없으므로 +Inf.
    #   다른 오류는 그대로 던진다.
    bnd = if iscut
        target
    else
        try
            objective_bound(m)
        catch e
            e isa MOI.GetAttributeNotAllowed || rethrow()
            (st == MOI.OPTIMAL && hv) ? objective_value(m) : Inf
        end
    end
    return Dict{Symbol,Any}(:value => hv ? objective_value(m) : -Inf, :bound => bnd, :status => st, :raw => raw,
                            :α => hv ? [max(value(O.v[:α][i]), 0.0) for i in 1:nz_nh(nd)] : nothing, :cutoff => iscut,
                            :nodes => round(Int, MOI.get(m, MOI.NodeCount())))
end
