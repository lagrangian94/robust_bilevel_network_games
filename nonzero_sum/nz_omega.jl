"""
nz_omega.jl — 비제로섬 Ω (html Step 4′ 파라미터 버전, θ = θ^U 고정) 와 belief 고정 LP.

  V*(x) = sup_{(α,ζ)∈Ω} F(x, α, ζ),   Ω 는 x 와 무관, F 는 x 에 affine.

리더 블록 (CVaR_β, TV 볼 ε̂; a: TV 분포, r: CVaR 재가중, 원고 코드와 같은 형태)
  F^L = Σ_s (ℓ + θc)ᵀŷˢ − θ Σ_s [ uˢᵀϖˢ + Σ_{k∈H행} hcoef_k ζW_ks + Σ_{k∈X행} g_kˢ x_{ι(k)} ϖ_ks ]
        − Σ_{k∈X행,s} π̂ᵁ_k [ x ρ̂¹ + (1−x) ρ̂³ ]
  (Aŷˢ)_k + [k∈X행](ρ̂² − ρ̂³) ≤ u_kˢ r_s + hcoef_k ζL_{h(k),s}       (ζL = α r)
  ρ̂¹ + ρ̂² − ρ̂³ ≥ −g_kˢ r_s                                         (k ∈ X행)
  Aᵀϖˢ ≥ r_s c                                                      (N1, ζW = α ϖ)
follower 블록 (원고 그대로 + 1단계 목적 c0ᵀh)
  F^F = − Σ λᵁ π_Fᵁ_k [x ρ̃¹ + (1−x) ρ̃³] − λᵁ Σ_i [x_i ρ⁰¹ + (1−x_i) ρ⁰³]
  (Aȳˢ)_k + [X행](ρ̃² − ρ̃³) ≤ u_kˢ d_s + hcoef_k ζF_{h(k),s}       (ζF = α d)
  ρ̃¹ + ρ̃² − ρ̃³ ≥ −g_kˢ d_s
  Aᵀπ̃ˢ ≥ d_s c
  Σ_s (Bᵀπ̃ˢ)_i + c0_i ≤ (Wᵀκ)_i
  Σ_s uˢᵀπ̃ˢ + wᵀκ + Σ_i(ρ⁰² − ρ⁰³) − Σ_s cᵀȳˢ ≤ c0ᵀα
  Σ_s Σ_{k: ι(k)=i} g_kˢ π̃_ks − ρ⁰¹ − ρ⁰² + ρ⁰³ ≤ 0
θ = 0, ℓ = c 이면 원고 coro:algorithmic-TV 의 Ω 와 같다.

x 항목 (2026-11-20): 위 식의 "X 행 k" 는 x 항목 e = (k_e, i_e, g_e) (nz_xentries) 로 읽는다. 행 하나에 항목이 여럿이면
(입지 크기 단계) Lflow/Fflow 의 [X행] 항은 그 행의 항목 합, ρ̂·ρ̃ 와 벌점은 항목마다, Fpsi 는 i_e = i 인 항목의 합.
항목마다 w_e = x_{i_e} π_{k_e} 의 McCormick (π_{k_e} ≤ π̂ᵁ_{k_e}) 이 정확하므로 Σ_e g_e x_{i_e} π_{k_e} 도 정확하다.
항목이 xrow 뿐이면 변수·행 순서가 예전과 같다. 상자 meta[:box] (nz_box) 는 a, d 의 상·하한을 좁힌다.

belief 고정 LP (html "확장 belief")
  belief (a, b, r, d, e) 와 follower 의 recourse 쌍대해 σˢ (ϖˢ = r_s σˢ) 를 고정하면 ζL, ζF, ζW 가 α 에 선형 → LP.
  cert_rows = :hrows (기본) 는 bilinear 에 들어가는 H 행의 ϖ 만 고정 (나머지는 LP 변수, 더 강한 restriction),
  :all 은 html 그대로 ϖˢ 전체를 고정.
"""

using JuMP, LinearAlgebra, Printf
import MathOptInterface as MOI

struct NZOmega
    model::Model
    v::Dict{Symbol,Any}
    belief_lp::Bool
end

function build_nz_omega(nd::NZData; optimizer, belief_lp::Bool=false, cert_rows::Symbol=:hrows,
                        silent::Bool=true, mode::Symbol=(belief_lp ? :belief_lp : :global),
                        solver_params::Bool=true, weak_duality::Bool=true)
    mode in (:global, :belief_lp, :fixed_alpha, :relax) || error("mode = :global | :belief_lp | :fixed_alpha | :relax")
    A, c, ℓ, u, g = nd.A, nd.c, nd.ell, nd.u, nd.g
    m, ny, nh, nx, S = nz_m(nd), nz_ny(nd), nz_nh(nd), nd.nx, nd.S
    nW = size(nd.W, 1)
    q, ε̂, ε̃, β = nd.q_hat, nd.eps_hat, nd.eps_tilde, nd.beta
    θ = nd.thetaU
    XE = nz_xentries(nd); Hr = findall(nd.hrow .> 0)
    nXr, nHr = length(XE), length(Hr)
    # 예전 이름 :Xr (X 행 = 항목) 은 항목이 xrow 뿐일 때만 뜻이 같다. 추가 항목이 있으면 nothing 으로 두어 :Xr 를 쓰는 진단 코드가 오류로 멈추게 함
    Xr = haskey(nd.meta, :xextra) ? nothing : [e.k for e in XE]
    ent_of_row = [Int[] for _ in 1:m]
    for (jj, e) in enumerate(XE); push!(ent_of_row[e.k], jj); end

    model = Model(optimizer)
    silent && set_silent(model)
    # F 는 θ(cᵀŷ − rᵀϖ) 처럼 큰 두 항의 상쇄를 포함 → 허용오차를 조임 (Gurobi 전용, Ipopt 등에서는 solver_params=false)
    if solver_params
        for (k, val) in (("FeasibilityTol", 1e-9), ("OptimalityTol", 1e-9), ("NumericFocus", 2))
            try set_optimizer_attribute(model, k, val) catch end
        end
    end

    amin = [max(0.0, q[s] - 2ε̂) for s in 1:S]; amax = [min(1.0, q[s] + 2ε̂) for s in 1:S]
    dmin = [max(0.0, q[s] - 2ε̃) for s in 1:S]; dmax = [min(1.0, q[s] + 2ε̃) for s in 1:S]
    bx = nz_box(nd)
    if bx !== nothing     # 상자: a·d 범위를 좁힘 → rmax·ζ 상한·cpl·α-B&B 의 RLT 한계 인자가 따라옴
        amin = max.(amin, bx.al); amax = min.(amax, bx.au); dmin = max.(dmin, bx.dl); dmax = min.(dmax, bx.du)
    end
    rmax = amax ./ (1 - β)

    @variable(model, 0 <= α[i=1:nh] <= nd.hU[i])
    @constraint(model, Hcon[l=1:nW], sum(nd.W[l, i] * α[i] for i in 1:nh) <= nd.wvec[l])

    # ---------------- 리더 블록 ----------------
    @variable(model, amin[s] <= a[s=1:S] <= amax[s])
    @variable(model, 0 <= b[1:S] <= 2ε̂)
    @variable(model, 0 <= r[s=1:S] <= rmax[s])
    @constraint(model, sum(a) == 1)
    @constraint(model, [s=1:S], a[s] - b[s] <= q[s])
    @constraint(model, [s=1:S], a[s] + b[s] >= q[s])
    @constraint(model, sum(b) <= 2ε̂)
    @constraint(model, [s=1:S], (1 - β) * r[s] <= a[s])
    @constraint(model, sum(r) == 1)

    @variable(model, ŷ[1:ny, 1:S] >= 0)
    @variable(model, ϖ[1:m, 1:S] >= 0)
    for (jj, k) in enumerate(Hr), s in 1:S
        isfinite(nd.varpiU[k]) && set_upper_bound(ϖ[k, s], nd.varpiU[k] * rmax[s])
    end
    @variable(model, ρ̂1[1:nXr, 1:S] >= 0)
    @variable(model, ρ̂2[1:nXr, 1:S] >= 0)
    @variable(model, ρ̂3[1:nXr, 1:S] >= 0)
    @variable(model, 0 <= ζL[i=1:nh, s=1:S] <= nd.hU[i] * rmax[s])
    @variable(model, 0 <= ζW[jj=1:nHr, s=1:S] <= nd.hU[nd.hrow[Hr[jj]]] * nd.varpiU[Hr[jj]] * rmax[s])
    hpos = zeros(Int, m); for (jj, k) in enumerate(Hr); hpos[k] = jj; end

    @constraint(model, Lflow[k=1:m, s=1:S],
        sum(A[k, j] * ŷ[j, s] for j in 1:ny if A[k, j] != 0)
        + sum(ρ̂2[jj, s] - ρ̂3[jj, s] for jj in ent_of_row[k]; init=0.0)
        <= u[k, s] * r[s] + (nd.hrow[k] > 0 ? nd.hcoef[k] * ζL[nd.hrow[k], s] : 0.0))
    @constraint(model, LMC[jj=1:nXr, s=1:S], ρ̂1[jj, s] + ρ̂2[jj, s] - ρ̂3[jj, s] >= -XE[jj].g[s] * r[s])
    @constraint(model, N1[j=1:ny, s=1:S], sum(A[k, j] * ϖ[k, s] for k in 1:m if A[k, j] != 0) >= c[j] * r[s])
    # ϖ_ks ≤ ϖᵁ_k r_s (H 행): ϖˢ/r_s 는 follower 최적 dual 이고 그중 H 행 성분이 ϖᵁ 이하인 것이 존재 (nz_data.jl)
    # → 최적값을 바꾸지 않는 강화. α-B&B 의 α·ϖ RLT 가 이 행을 쓴다.
    @constraint(model, Wcap[jj=1:nHr, s=1:S; isfinite(nd.varpiU[Hr[jj]])], ϖ[Hr[jj], s] <= nd.varpiU[Hr[jj]] * r[s])

    # ---------------- follower 블록 ----------------
    @variable(model, dmin[s] <= d[s=1:S] <= dmax[s])
    @variable(model, 0 <= e[1:S] <= 2ε̃)
    @constraint(model, sum(d) == 1)
    @constraint(model, [s=1:S], d[s] - e[s] <= q[s])
    @constraint(model, [s=1:S], d[s] + e[s] >= q[s])
    @constraint(model, sum(e) <= 2ε̃)
    # ---------------- belief 결합 (종속 ambiguity set) ----------------
    # 𝔅_δ = 𝔅 ∩ {|a_s − d_s| ≤ cpl_s, Σ cpl_s ≤ 2δ}  (a = 리더 TV 분포 p, d = follower belief p̃)
    # belief_lp 는 belief 를 고정하므로 넣지 않는다 (고정 belief 가 결합을 만족하도록 nz_clean_belief 가 보장).
    δc = nz_delta(nd)
    cpl = nothing
    if isfinite(δc) && mode != :belief_lp
        @variable(model, 0 <= cpl[s=1:S] <= min(2δc, max(amax[s], dmax[s])))
        @constraint(model, cpl_ad[s=1:S], a[s] - d[s] <= cpl[s])
        @constraint(model, cpl_da[s=1:S], d[s] - a[s] <= cpl[s])
        @constraint(model, cpl_sum, sum(cpl) <= 2δc)
    end
    @variable(model, ȳ[1:ny, 1:S] >= 0)
    @variable(model, π̃[1:m, 1:S] >= 0)
    @variable(model, κ[1:nW] >= 0)
    @variable(model, ρ̃1[1:nXr, 1:S] >= 0)
    @variable(model, ρ̃2[1:nXr, 1:S] >= 0)
    @variable(model, ρ̃3[1:nXr, 1:S] >= 0)
    @variable(model, ρ01[1:nx] >= 0)
    @variable(model, ρ02[1:nx] >= 0)
    @variable(model, ρ03[1:nx] >= 0)
    @variable(model, 0 <= ζF[i=1:nh, s=1:S] <= nd.hU[i] * dmax[s])

    @constraint(model, Fflow[k=1:m, s=1:S],
        sum(A[k, j] * ȳ[j, s] for j in 1:ny if A[k, j] != 0)
        + sum(ρ̃2[jj, s] - ρ̃3[jj, s] for jj in ent_of_row[k]; init=0.0)
        <= u[k, s] * d[s] + (nd.hrow[k] > 0 ? nd.hcoef[k] * ζF[nd.hrow[k], s] : 0.0))
    @constraint(model, FMC[jj=1:nXr, s=1:S], ρ̃1[jj, s] + ρ̃2[jj, s] - ρ̃3[jj, s] >= -XE[jj].g[s] * d[s])
    @constraint(model, Ffeas[j=1:ny, s=1:S], sum(A[k, j] * π̃[k, s] for k in 1:m if A[k, j] != 0) >= c[j] * d[s])
    hrows_of = [[k for k in Hr if nd.hrow[k] == i] for i in 1:nh]
    ents_of_x = [[jj for (jj, e) in enumerate(XE) if e.i == i] for i in 1:nx]
    @constraint(model, Fh[i=1:nh],
        sum(nd.hcoef[k] * π̃[k, s] for s in 1:S, k in hrows_of[i]) + nd.c0[i]
        <= sum(nd.W[l, i] * κ[l] for l in 1:nW))
    @constraint(model, Flam,
        sum(u[k, s] * π̃[k, s] for k in 1:m, s in 1:S if u[k, s] != 0) + sum(nd.wvec[l] * κ[l] for l in 1:nW)
        + sum(ρ02[i] - ρ03[i] for i in 1:nx) - sum(c[j] * ȳ[j, s] for j in 1:ny, s in 1:S if c[j] != 0)
        <= sum(nd.c0[i] * α[i] for i in 1:nh))
    @constraint(model, Fpsi[i=1:nx],
        sum(XE[jj].g[s] * π̃[XE[jj].k, s] for s in 1:S, jj in ents_of_x[i]; init=0.0)
        - ρ01[i] - ρ02[i] + ρ03[i] <= 0)

    # ---------------- bilinear 정의 ----------------
    v = Dict{Symbol,Any}(:α => α, :a => a, :b => b, :r => r, :ŷ => ŷ, :ϖ => ϖ,
        :ρ̂1 => ρ̂1, :ρ̂3 => ρ̂3, :ζL => ζL, :ζW => ζW,
        :d => d, :e => e, :ȳ => ȳ, :π̃ => π̃, :κ => κ, :ρ̃1 => ρ̃1, :ρ̃3 => ρ̃3,
        :ρ01 => ρ01, :ρ03 => ρ03, :ζF => ζF, :Xr => Xr, :XE => XE, :Hr => Hr, :cert_rows => cert_rows, :mode => mode,
        :cpl => cpl)
    if mode == :belief_lp
        # belief (r, d) 와 recourse 쌍대해 ϖ 고정 → α 의 계수. 계수는 nz_set_belief! 에서 채움
        v[:cL] = @constraint(model, [i=1:nh, s=1:S], ζL[i, s] - 0.0 * α[i] == 0)
        v[:cF] = @constraint(model, [i=1:nh, s=1:S], ζF[i, s] - 0.0 * α[i] == 0)
        v[:cW] = @constraint(model, [jj=1:nHr, s=1:S], ζW[jj, s] - 0.0 * α[nd.hrow[Hr[jj]]] == 0)
    elseif mode == :fixed_alpha
        # α 고정 → (r, d, ϖ) 의 계수. 계수는 nz_fix_alpha! 에서 채움 (α-B&B 의 정확한 평가)
        v[:cL] = @constraint(model, [i=1:nh, s=1:S], ζL[i, s] - 0.0 * r[s] == 0)
        v[:cF] = @constraint(model, [i=1:nh, s=1:S], ζF[i, s] - 0.0 * d[s] == 0)
        v[:cW] = @constraint(model, [jj=1:nHr, s=1:S], ζW[jj, s] - 0.0 * ϖ[Hr[jj], s] == 0)
    elseif mode == :global
        @constraint(model, [i=1:nh, s=1:S], ζL[i, s] == α[i] * r[s])
        @constraint(model, [i=1:nh, s=1:S], ζF[i, s] == α[i] * d[s])
        @constraint(model, [jj=1:nHr, s=1:S], ζW[jj, s] == α[nd.hrow[Hr[jj]]] * ϖ[Hr[jj], s])
        solver_params && set_optimizer_attribute(model, "NonConvex", 2)
    end
    # mode == :relax: 곱 정의 없음 (α-B&B 노드 완화가 RLT 행을 붙임)

    # 약쌍대 부등식 (WD): 시나리오마다 cᵀŷˢ ≤ (uˢ + Σ_X gˢ x̄)ᵀϖˢ + Σ_H hcoef ζWˢ.
    # 리더 블록은 ℓᵀŷ + θ(cᵀŷ − 쌍대목적) 이고 최적점에서는 약쌍대성으로 θ 항 ≤ 0 (= 0). 완화에서는 ζL (primal 용량) 과
    # ζW (쌍대목적) 가 따로 완화돼 이 부등식이 깨지고 벌점이 보상으로 바뀐다 → θ·비용 스케일로 증폭 (zero-sum 은 θ = 0).
    # 최적점은 부등식을 만족하므로 값 불변, 줄인 집합의 점은 Ω 의 점이라 cut 도 유효. x 행 계수는 nz_set_objective! 가 x̄ 로 갱신.
    # 노드 완화 상한 − V* (diag_box_width.jl, SGB128 x={1,2}): 루트 19,700 → 629, 상자 폭 1 에서 54.6 → 5.4.
    # belief_lp / fixed_alpha 에는 넣지 않음 (fixed_alpha 는 정확, belief LP 의 정확성 논증은 그대로 둠).
    if weak_duality && mode in (:global, :relax)
        v[:wd] = @constraint(model, [s=1:S],
            sum(c[j] * ŷ[j, s] for j in 1:ny if c[j] != 0)
            - sum(u[k, s] * ϖ[k, s] for k in 1:m if u[k, s] != 0)
            - sum(nd.hcoef[k] * ζW[jj, s] for (jj, k) in enumerate(Hr)) <= 0.0)
        for k in unique(e.k for e in XE), s in 1:S
            set_normalized_coefficient(v[:wd][s], ϖ[k, s], -u[k, s])     # x̄ 항은 nz_set_objective! 에서
        end
    end
    O = NZOmega(model, v, mode != :global)
    nz_set_objective!(O, nd, zeros(nx))
    return O
end


"F(x̄, ·) 를 목적함수로 설정 (Ω 는 x̄ 와 무관)"
function nz_set_objective!(O::NZOmega, nd::NZData, x̄)
    v = O.v
    S, ny, m = nd.S, nz_ny(nd), nz_m(nd)
    XE, Hr = v[:XE], v[:Hr]
    θ, λU = nd.thetaU, nd.lambdaU
    ŷ, ϖ, ζW = v[:ŷ], v[:ϖ], v[:ζW]
    FL = AffExpr(0.0)
    for j in 1:ny, s in 1:S
        cj = nd.ell[j] + θ * nd.c[j]
        cj != 0 && add_to_expression!(FL, cj, ŷ[j, s])
    end
    if θ != 0
        for k in 1:m, s in 1:S
            nd.u[k, s] != 0 && add_to_expression!(FL, -θ * nd.u[k, s], ϖ[k, s])
        end
        for (jj, k) in enumerate(Hr), s in 1:S
            add_to_expression!(FL, -θ * nd.hcoef[k], ζW[jj, s])
        end
        for e in XE, s in 1:S
            add_to_expression!(FL, -θ * e.g[s] * x̄[e.i], ϖ[e.k, s])
        end
    end
    for (jj, e) in enumerate(XE), s in 1:S
        k = e.k; xi = x̄[e.i]
        add_to_expression!(FL, -nd.piLU[k] * xi, v[:ρ̂1][jj, s])
        add_to_expression!(FL, -nd.piLU[k] * (1 - xi), v[:ρ̂3][jj, s])
        add_to_expression!(FL, -λU * nd.piFU[k] * xi, v[:ρ̃1][jj, s])
        add_to_expression!(FL, -λU * nd.piFU[k] * (1 - xi), v[:ρ̃3][jj, s])
    end
    for i in 1:nd.nx
        add_to_expression!(FL, -λU * x̄[i], v[:ρ01][i])
        add_to_expression!(FL, -λU * (1 - x̄[i]), v[:ρ03][i])
    end
    if haskey(v, :wd)                                   # 약쌍대 부등식의 x 행 계수: −(u + Σ_e g_e x̄)
        for k in unique(e.k for e in XE), s in 1:S
            set_normalized_coefficient(v[:wd][s], ϖ[k, s], -(nd.u[k, s] + nz_gx(nd, k, s, x̄)))
        end
    end
    @objective(O.model, Max, FL)
    return nothing
end


"현재 해에서 cut 계수와 F 값 (x 에 affine: F(x) = intercept + slopeᵀx)"
function nz_cut_from_solution(O::NZOmega, nd::NZData, x̄)
    v = O.v
    S = nd.S; XE = v[:XE]
    θ, λU = nd.thetaU, nd.lambdaU
    slope = zeros(nd.nx)
    for (jj, e) in enumerate(XE), s in 1:S
        i = e.i; k = e.k
        slope[i] += -θ * e.g[s] * value(v[:ϖ][k, s]) -
                    nd.piLU[k] * (value(v[:ρ̂1][jj, s]) - value(v[:ρ̂3][jj, s])) -
                    λU * nd.piFU[k] * (value(v[:ρ̃1][jj, s]) - value(v[:ρ̃3][jj, s]))
    end
    for i in 1:nd.nx
        slope[i] += -λU * (value(v[:ρ01][i]) - value(v[:ρ03][i]))
    end
    Fval = objective_value(O.model)
    return Dict(:Fval => Fval, :slope => slope, :intercept => Fval - dot(slope, x̄))
end


"belief + recourse 쌍대해 읽기 (Ω 해에서)"
function nz_read_belief(O::NZOmega, nd::NZData)
    v = O.v; S, m = nd.S, nz_m(nd)
    b = Dict{Symbol,Any}(f => [value(v[f][s]) for s in 1:S] for f in (:a, :b, :r, :d, :e))
    b[:ϖ] = [value(v[:ϖ][k, s]) for k in 1:m, s in 1:S]
    b[:α] = [max(value(v[:α][i]), 0.0) for i in 1:nz_nh(nd)]
    return b
end


"""
    nz_feasible_alpha(nd, x̄, α̂; lp_optimizer, tol=1e-5)

α̂ 에 가장 가까운 (ℓ₁) follower 실행가능 반응: α ∈ H 이고 모든 시나리오에서 recourse 가 실행가능 (A y ≤ rhs(x̄, α, s), y ≥ 0).
옮긴 거리가 좌표마다 tol·max(1, hᵁ) 를 넘으면 잡음이 아니라 실제로 실행불가인 반응이므로 오류.
"""
function nz_feasible_alpha(nd::NZData, x̄, α̂; lp_optimizer, tol=1e-5)
    S, m, ny, nh = nd.S, nz_m(nd), nz_ny(nd), nz_nh(nd)
    mdl = Model(lp_optimizer); set_silent(mdl)
    @variable(mdl, 0 <= α[i=1:nh] <= nd.hU[i]); @variable(mdl, dev[1:nh] >= 0); @variable(mdl, y[1:ny, 1:S] >= 0)
    @constraint(mdl, nd.W * α .<= nd.wvec)
    @constraint(mdl, [i=1:nh], dev[i] >= α[i] - α̂[i]); @constraint(mdl, [i=1:nh], dev[i] >= α̂[i] - α[i])
    for s in 1:S, k in 1:m
        @constraint(mdl, sum(nd.A[k, j] * y[j, s] for j in 1:ny if nd.A[k, j] != 0)
                         - (nd.hrow[k] > 0 ? nd.hcoef[k] * α[nd.hrow[k]] : 0.0) <= nd.u[k, s] + nz_gx(nd, k, s, x̄))
    end
    @objective(mdl, Min, sum(dev)); optimize!(mdl)
    termination_status(mdl) == MOI.OPTIMAL || error("nz_feasible_alpha: 실행가능 반응이 없음 ($(termination_status(mdl)))")
    a = [clamp(value(α[i]), 0.0, nd.hU[i]) for i in 1:nh]
    worst = maximum(abs(a[i] - α̂[i]) / max(1.0, nd.hU[i]) for i in 1:nh)
    worst <= tol || error(@sprintf("nz_feasible_alpha: α̂ 가 실행가능 영역에서 %.2e 떨어져 있음 (허용 %.0e) — 잡음이 아님", worst, tol))
    return a
end


"""
follower 의 recourse 쌍대해 σˢ (html (b)): (x̄, α̂) 에서 시나리오별 follower recourse LP 를 simplex 로 풀어
최적 dual 꼭짓점을 얻는다. shadow price (rhs 1 증가 시 목적 증가) ≥ 0.
"""
function nz_follower_duals(nd::NZData, x̄, α̂; lp_optimizer, repaired::Bool=false)
    S, m, ny = nd.S, nz_m(nd), nz_ny(nd)
    σ = zeros(m, S); z = zeros(S)
    for s in 1:S
        mdl = Model(lp_optimizer); set_silent(mdl)
        @variable(mdl, y[1:ny] >= 0)
        rr = nz_rhs(nd, x̄, α̂, s)
        @constraint(mdl, con[k=1:m], sum(nd.A[k, j] * y[j] for j in 1:ny if nd.A[k, j] != 0) <= rr[k])
        @objective(mdl, Max, dot(nd.c, y))
        optimize!(mdl)
        if termination_status(mdl) in (MOI.INFEASIBLE, MOI.INFEASIBLE_OR_UNBOUNDED) && !repaired
            # α̂ 가 해법 잡음만큼 실행가능 영역 밖일 수 있다 (약정 물량: 닫힌 거점의 α ≈ 1e-9, 용량을 1e-9 넘는 α → 약정 등식이 깨짐, 2026-11-20).
            # 가장 가까운 실행가능 반응으로 옮겨 한 번만 다시 푼다. 잡음보다 많이 옮겨야 하면 nz_feasible_alpha 가 오류.
            return nz_follower_duals(nd, x̄, nz_feasible_alpha(nd, x̄, α̂; lp_optimizer=lp_optimizer); lp_optimizer=lp_optimizer, repaired=true)
        end
        termination_status(mdl) == MOI.OPTIMAL || error("follower LP s=$s: $(termination_status(mdl))")
        σ[:, s] = max.([shadow_price(con[k]) for k in 1:m], 0.0)
        z[s] = objective_value(mdl)
    end
    return nz_repair_cert(nd, σ; lp_optimizer=lp_optimizer), z
end


"""
recourse 쌍대해를 정확히 dual feasible (Aᵀσ ≥ c, σ ≥ 0) 한 점으로 보정: min ‖σ′ − σ‖₁.
solver dual 허용오차 (~1e-7) 나 ϖ̂/r̂ 의 잔차가 남으면 ϖ 고정 시 N1 이 깨져 belief LP 가 infeasible 이 된다.
보정 후 c 를 정확히 넘도록 1e-9 여유를 둔다 (cut 은 restriction 이므로 여유는 유효성에 영향 없음).
"""
function nz_repair_cert(nd::NZData, σ; lp_optimizer)
    m, ny, S = nz_m(nd), nz_ny(nd), size(σ, 2)
    out = similar(σ)
    σ = nz_canon_pairs!(copy(σ), nd)       # 등식 쌍 (약정 물량) 은 정규형으로 먼저: 최적성 유지, 두 성분이 함께 줄어 상한 (Wcap) 쪽으로
    for s in 1:S
        mdl = Model(lp_optimizer); set_silent(mdl)
        @variable(mdl, σp[1:m] >= 0); @variable(mdl, dev[1:m] >= 0)
        for k in 1:m                                   # Ω 의 Wcap (ϖ ≤ ϖᵁ r) 과 맞춤
            nd.hrow[k] > 0 && isfinite(nd.varpiU[k]) && set_upper_bound(σp[k], nd.varpiU[k])
        end
        @constraint(mdl, [k=1:m], dev[k] >= σp[k] - σ[k, s]); @constraint(mdl, [k=1:m], dev[k] >= σ[k, s] - σp[k])
        @constraint(mdl, [j=1:ny], sum(nd.A[k, j] * σp[k] for k in 1:m if nd.A[k, j] != 0) >= nd.c[j])
        @objective(mdl, Min, sum(dev))
        optimize!(mdl)
        termination_status(mdl) == MOI.OPTIMAL || error("cert repair s=$s: $(termination_status(mdl))")
        out[:, s] = max.(value.(σp), 0.0)
        # LP 해도 solver 허용오차 (~1e-8) 만큼 어긋날 수 있음 → 계수가 모두 ≥ 0 인 행의 dual 을 올려 정확히 맞춤
        # (그런 행을 올리면 다른 열의 (Aᵀσ)_j 는 줄지 않으므로 새 위반이 생기지 않음)
        nonneg = [all(nd.A[k, :] .>= 0) for k in 1:m]
        for j in 1:ny
            slack = dot(nd.A[:, j], out[:, s]) - nd.c[j]
            slack >= 0 && continue
            cand = [k for k in 1:m if nonneg[k] && nd.A[k, j] > 0 && !(nd.hrow[k] > 0 && isfinite(nd.varpiU[k]))]
            isempty(cand) && error("cert repair: 열 $j 를 보정할 비음 행이 없음 (상한 없는 행 중)")
            k = cand[argmax(nd.A[cand, j])]
            out[k, s] += (-slack) / nd.A[k, j] + 1e-12
        end
    end
    return out
end


"""
TV 볼·CVaR 다면체 안으로 정리 (solver 허용오차 제거). belief_menu_benders.jl 의 _clean_belief 와 같은 규칙.
ϖ 는 그대로 둔다 (recourse 쌍대해는 r 과 별도로 σ 로 저장).
결합 (δ 유한): (a, d) 를 함께 q̂ 쪽으로 같은 비율 t 만큼 줄인다. ‖a−q̂‖, ‖d−q̂‖, ‖a−d‖ 가 모두 (1−t) 배가
되므로 세 제약 (ε̂, ε̃, δ) 을 동시에 만족시키는 가장 작은 축소다 ((q̂, q̂) 는 모든 δ ≥ 0 에서 허용).
"""
function nz_clean_belief(bel, nd::NZData)
    q = nd.q_hat
    simp(y) = (y = max.(y, 0.0); y ./ sum(y))
    a = simp(bel[:a]); d = simp(bel[:d])
    ratio(dev, ε) = dev > 2ε ? 2ε / dev : 1.0
    ta = ratio(sum(abs.(a .- q)), nd.eps_hat); td = ratio(sum(abs.(d .- q)), nd.eps_tilde)
    bx = nz_box(nd)
    if bx !== nothing     # 상자도 q̂ 를 담는 볼록 집합이라 q̂ 쪽 축소 비율에 상자 비율을 더한다
        bratio(y, lo, hi) = minimum([y[s] > hi[s] ? (hi[s] - q[s]) / (y[s] - q[s]) : y[s] < lo[s] ? (q[s] - lo[s]) / (q[s] - y[s]) : 1.0
                                     for s in eachindex(y)])
        ta = min(ta, bratio(a, bx.al, bx.au)); td = min(td, bratio(d, bx.dl, bx.du))
    end
    if nz_coupled(nd)
        t = min(ta, td, ratio(sum(abs.(a .- d)), nz_delta(nd)))
        ta = td = t
    end
    out = Dict{Symbol,Any}()
    out[:a] = q .+ (a .- q) .* ta; out[:b] = abs.(out[:a] .- q)
    out[:d] = q .+ (d .- q) .* td; out[:e] = abs.(out[:d] .- q)
    cap = out[:a] ./ (1 - nd.beta)
    r = clamp.(bel[:r], 0.0, cap); sr = sum(r)
    if sr > 1
        r ./= sr
    elseif sr < 1
        slack = cap .- r; ss = sum(slack)
        if ss > 0
            r .+= slack .* ((1 - sr) / ss)
        else    # β = 0 이면 cap = a 라 r = a 로 고정됨, Σa 의 반올림 오차만큼만 모자랄 수 있음 (2026-11-04: 0/0 = NaN 이던 것)
            1 - sr <= 1e-12 || error("nz_clean_belief: Σr = $sr < 1 인데 cap 에 여유가 없음")
        end
    end
    out[:r] = r
    return out
end


"belief LP 에 확장 belief (a,b,r,d,e,σ) 고정. ϖˢ = r_s σˢ"
function nz_set_belief!(O::NZOmega, nd::NZData, bel, σ)
    @assert O.belief_lp
    v = O.v; S, nh, m = nd.S, nz_nh(nd), nz_m(nd)
    α = v[:α]; Hr = v[:Hr]
    for f in (:a, :b, :r, :d, :e), s in 1:S
        fix(v[f][s], bel[f][s]; force=true)
    end
    for i in 1:nh, s in 1:S
        set_normalized_coefficient(v[:cL][i, s], α[i], -bel[:r][s])
        set_normalized_coefficient(v[:cF][i, s], α[i], -bel[:d][s])
    end
    ϖfix = σ .* reshape(bel[:r], 1, S)
    for (jj, k) in enumerate(Hr), s in 1:S
        set_normalized_coefficient(v[:cW][jj, s], α[nd.hrow[k]], -ϖfix[k, s])
    end
    rows = v[:cert_rows] == :all ? (1:m) : Hr
    for k in 1:m, s in 1:S
        if k in rows
            # 상한을 지우고 고정 (fix 는 bound 가 있으면 force 필요)
            fix(v[:ϖ][k, s], ϖfix[k, s]; force=true)
        elseif is_fixed(v[:ϖ][k, s])
            unfix(v[:ϖ][k, s]); set_lower_bound(v[:ϖ][k, s], 0.0)
        end
    end
    return nothing
end


"""Gurobi 모형을 버리고 (MOI.Utilities.reset_optimizer) 다음 optimize! 에서 새로 만들어 dual simplex 로 다시 푼다 (2026-12-15).
Method 는 _nz_method_restore! 가 결과를 다 읽은 뒤 (다음 풀이 직전 또는 cut 을 읽은 직후) 되돌린다. 풀이 바로 뒤에 되돌리면
JuMP 1.32 가 모형을 바뀐 것으로 보고 결과 읽기가 OptimizeNotCalled 로 깨진다 (1236de0 의 재풀이가 서버에서 성공하고도 죽은 이유)."""
function _nz_resolve_fresh!(model::Model)
    haskey(model.ext, :method_restore) || (model.ext[:method_restore] = get_optimizer_attribute(model, "Method"))
    MOI.Utilities.reset_optimizer(model)
    set_optimizer_attribute(model, "Method", 1)
    optimize!(model)
    return termination_status(model)
end
_nz_method_restore!(model::Model) =
    haskey(model.ext, :method_restore) && set_optimizer_attribute(model, "Method", pop!(model.ext, :method_restore))


"Ω (또는 belief LP) 를 x̄ 에서 풀기"
function nz_solve!(O::NZOmega, nd::NZData, x̄; time_limit=nothing, gap=1e-5)
    _nz_method_restore!(O.model)                        # 직전 재풀이 (_nz_resolve_fresh!) 가 바꾼 Method 를 되돌림
    nz_set_objective!(O, nd, x̄)
    time_limit === nothing ? set_time_limit_sec(O.model, nothing) : set_time_limit_sec(O.model, time_limit)
    O.belief_lp || set_optimizer_attribute(O.model, "MIPGap", gap)
    optimize!(O.model)
    st = termination_status(O.model)
    # 2026-12-08: belief LP 가 유계인 점에서 warm start simplex 가 비유계로 잘못 보고하는 일이 있다.
    #   서버 Benders 입지 지리 5 r 0.3·지리 1 r 0.2 가 menu 단계에서 이것으로 죽었다. PC 재현 (지리 5 r 0.3, menu belief 하나를
    #   X 8,464 점에서 사전식 warm start 로 풂): DUAL_INFEASIBLE 2 번, 같은 점을 dual simplex·barrier 로 풀면 둘 다 같은 값으로 OPTIMAL.
    #   → 비유계 보고는 dual simplex (Method 1) 로 한 번 다시 풀어 확인하고, 그래도 OPTIMAL 이 아니면 아래에서 오류.
    # 2026-12-15: 같은 모형을 dual simplex 로 다시 풀면 서버 Gurobi 13.0.3 에서 다시 DUAL_INFEASIBLE 이었다 (지리 9 r 0.3,
    #   x̄ = {6:400;14:400}. 같은 LP 를 새로 읽으면 기본·barrier·dual simplex 모두 OPTIMAL −52,168.04, PC Gurobi 13.0.0 은 정상).
    #   Gurobi 모형을 버리고 새로 만들어 dual simplex 로 풀면 OPTIMAL (진단 v3) → _nz_resolve_fresh!.
    if O.belief_lp && st in (MOI.DUAL_INFEASIBLE, MOI.INFEASIBLE_OR_UNBOUNDED)
        st2 = _nz_resolve_fresh!(O.model)
        println("    [belief LP 재풀이] $st → 새 모형 dual simplex $st2"); flush(stdout)
        st = st2
    end
    # LOCALLY_SOLVED: local 모드 (OptimalityTarget = 1) 의 정상 종료. 값은 실행가능해의 값일 뿐 상한이 아니므로 bound = NaN
    ok = st == MOI.OPTIMAL || st == MOI.LOCALLY_SOLVED || (st == MOI.TIME_LIMIT && has_values(O.model))
    ok || error("nz Ω: $st")
    bd = st == MOI.OPTIMAL ? objective_value(O.model) : st == MOI.LOCALLY_SOLVED ? NaN : objective_bound(O.model)
    return Dict(:status => st, :Fval => objective_value(O.model), :bound => bd)
end
