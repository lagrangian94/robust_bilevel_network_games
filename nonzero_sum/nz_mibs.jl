"""
nz_mibs.jl — zero-sum max-flow 차단 게임의 Belief-DR (ε̂ = 0) 을 min–max 혼합정수 bilevel 선형 문제 (MIBLP) 로 써서
범용 bilevel 풀이기 MibS 에 넣는다 (2026-12-05, 사용자 "둘 다 진행": 범용 bilevel 풀이기 비교. Silva et al. 2026 이 MIX++ 를
가정이 맞는 부분집합에만 돌린 것과 같은 구성).

  상위 (리더)  min_x  (1/k) Σ_s w_s                   x ∈ X (이진, 1ᵀx ≤ γ, 차단 불가 호 0, source·sink 카디널리티)
  하위 (적대자) max   (1/k) Σ_s w_s                   (MibS 에는 min −(1/k) Σ_s w_s 로)
       s.t. follower belief d: TV 볼 ε̃' = min(ε̃, δ) ∩ 상자, Σ d = 1         (ε̂ = 0 이라 참분포 p = q̂ 고정)
            (α, y) 가 belief d 아래 follower 2 단계 LP (max Σ_s d_s cᵀyˢ, 1ᵀα ≤ w) 의 최적해  ← KKT, 상보성은 이진 + big-M
            ŷˢ: 시나리오 s 의 실현 용량 (x, α) 아래 가능 흐름, φ_s = ŷˢ_ts                    (zero-sum 이라 ℓ = c, 비관적 recourse 불필요)
            CVaR_β (p = q̂ 균등, k = (1−β)S 정수): 최악 k 개 시나리오 평균 = z ∈ {0,1}^S, Σ z = k,
            w_s ≤ φ_s, w_s ≤ φ̄_s z_s
  적대자가 follower 의 동률 (α) 과 belief 를 고르므로 리더의 비관성이 그대로 들어가고, 상·하위 목적이 정반대라 MibS 의
  낙관적 해 개념과 같은 값이다. x 는 하위 제약의 우변 (용량 행) 에만 선형으로 들어간다 (연결 변수 = 이진).

big-M (모두 증명된 값, 근거는 원고 보충자료에 옮길 것):
  · follower 쌍대 π (d_s 로 스케일): max-flow 의 각 시나리오 쌍대에는 절단형 최적해 (잠재 ∈ {0,1}, 용량 쌍대 ∈ {0,1}) 가 있고,
    2 단계 LP 의 최적 쌍대는 시나리오마다 그 볼록결합에 d_s 를 곱한 것으로 잡을 수 있다 (오목 함수 F_s(α) 의 상구배 = 최소 절단
    지시 벡터의 볼록결합). 따라서 0 ≤ π_{k,s} ≤ d_s ≤ du_s, κ ≤ Σ_s d_s = 1.
  · 쌍대 여유 (A'π − d_s c)_j ≤ (|A|ᵀ 1)_j · du_s, 용량 행 여유 ≤ ξ̄_{k,s} + w, y ≤ 그 행의 용량 상한, α ≤ w, 1ᵀα 여유 ≤ w.
  · 보존식 (N y ≤ 0, −N y ≤ 0) 은 여유가 늘 0 이라 상보성이 필요 없다.
  · φ̄_s = x = 0 (차단 없음) 에서 α 를 자유롭게 둔 최대 흐름 (_phi_range).
"""

using JuMP, LinearAlgebra, Printf

"""
    nz_mibs_model(nd; x_fixed=nothing, optimizer=nothing) -> NamedTuple

위 MIBLP 를 JuMP 모형 하나로 만든다. 변수·제약 이름은 MPS 에 그대로 쓸 수 있게 붙인다.
x_fixed 가 주어지면 x 를 그 값으로 고정 (하위 문제 검증용: 그때 목적은 하위 목적 max (1/k) Σ w).
반환: (model, x, lower_vars, lower_cons, upper_cons, wvars, k, bigm)
"""
function nz_mibs_model(nd::NZData; x_fixed=nothing, optimizer=nothing, phi_optimizer=optimizer)
    get(nd.meta, :kind, nothing) == :maxflow || error("nz_mibs_model: zero-sum max-flow 인스턴스 (meta[:kind] = :maxflow) 전용")
    nd.eps_hat == 0 || error("nz_mibs_model: ε̂ = 0 (Belief-DR) 전용 — ε̂ > 0 이면 CVaR 가중치와 φ 의 곱이 남아 MIBLP 가 아니다")
    S, m, ny, nh = nd.S, nz_m(nd), nz_ny(nd), nz_nh(nd)
    q, β = nd.q_hat, nd.beta
    all(abs.(q .- 1 / S) .< 1e-12) || error("nz_mibs_model: q̂ 균등 전용")
    kf = (1 - β) * S; k = round(Int, kf)
    abs(kf - k) < 1e-9 && k >= 1 || error("nz_mibs_model: (1−β)S = $kf 가 정수가 아님 (CVaR 를 최악 k 개 선택으로 쓸 수 없음)")
    all(nd.c0 .== 0) && nd.ell == nd.c || error("nz_mibs_model: zero-sum (ℓ = c, c0 = 0) 전용")
    size(nd.W, 1) == 1 && all(nd.W .== 1) || error("nz_mibs_model: H = {1ᵀα ≤ w} 전용")
    w = nd.wvec[1]
    εt = min(nd.eps_tilde, nz_delta(nd))           # ε̂ = 0 이면 결합 d_TV(q̂, d) ≤ δ 는 follower 볼을 줄일 뿐
    bx = nz_box(nd)
    dl = bx === nothing ? zeros(S) : bx.dl; du = bx === nothing ? ones(S) : bx.du

    capr = [kk for kk in 1:m if nd.hrow[kk] > 0]                  # 용량 행 (α·x 가 붙는 행)
    consr = [kk for kk in 1:m if nd.hrow[kk] == 0]                # 보존식 행 (우변 0, 쌍으로)
    all(nd.u[consr, :] .== 0) && all(nd.xrow[consr] .== 0) || error("nz_mibs_model: 보존식 행 구조가 예상과 다름")
    # 용량 상한 (x = 0, α = w): 행 kk, 시나리오 s
    capU = [nd.u[kk, s] + max(nd.hcoef[kk], 0) * w + max(nz_gx(nd, kk, s, ones(nd.nx)), 0) for kk in 1:m, s in 1:S]
    colA1 = vec(sum(abs.(nd.A); dims=1))                           # (|A|ᵀ 1)_j
    # y 상한: 열 j 가 용량 행에 걸리면 그 행 용량, 아니면 (dummy t→s) 용량 합
    yU = zeros(ny, S)
    for j in 1:ny, s in 1:S
        rows = [kk for kk in capr if nd.A[kk, j] > 0]
        yU[j, s] = isempty(rows) ? sum(capU[kk, s] for kk in capr) : minimum(capU[kk, s] / nd.A[kk, j] for kk in rows)
    end
    phi_optimizer === nothing && error("nz_mibs_model: φ̄ 계산용 phi_optimizer 필요")
    _, φhi = _phi_range(nd, zeros(nd.nx); optimizer=phi_optimizer)

    model = optimizer === nothing ? Model() : Model(optimizer)
    lower_vars = VariableRef[]; lower_cons = ConstraintRef[]; upper_cons = ConstraintRef[]
    L(v) = (push!(lower_vars, v); v)
    LC(c) = (push!(lower_cons, c); c)
    var!(nm; lb=-Inf, ub=Inf, bin=false) = begin
        v = bin ? @variable(model, binary = true, base_name = nm) : @variable(model, base_name = nm)
        bin || (isfinite(lb) && set_lower_bound(v, lb); isfinite(ub) && set_upper_bound(v, ub))
        set_name(v, nm); v
    end
    con!(nm, c) = (set_name(c, nm); c)

    # ---- 상위: x ----
    x = [var!("x_$i"; bin=true) for i in 1:nd.nx]
    if x_fixed !== nothing
        for i in 1:nd.nx; fix(x[i], x_fixed[i] > 0.5 ? 1.0 : 0.0; force=true); end
    else
        for i in 1:nd.nx; nd.x_allowed[i] || push!(upper_cons, con!("xna_$i", @constraint(model, x[i] <= 0))); end
        push!(upper_cons, con!("xcard", @constraint(model, sum(x) <= nd.gamma)))
        for (t, (ix, rhs)) in enumerate(get(nd.meta, :omp_card, Tuple{Vector{Int},Int}[]))
            push!(upper_cons, con!("xcut_$t", @constraint(model, sum(x[i] for i in ix) <= rhs)))
        end
    end

    # ---- 하위: belief ----
    d = [L(var!("d_$s"; lb=dl[s], ub=du[s])) for s in 1:S]
    e = [L(var!("e_$s"; lb=0.0, ub=2εt)) for s in 1:S]
    LC(con!("dsum", @constraint(model, sum(d) == 1)))
    for s in 1:S
        LC(con!("dtv1_$s", @constraint(model, d[s] - e[s] <= q[s])))
        LC(con!("dtv2_$s", @constraint(model, -d[s] - e[s] <= -q[s])))
    end
    LC(con!("dtvb", @constraint(model, sum(e) <= 2εt)))

    # ---- 하위: follower 2 단계 LP 의 KKT ----
    α = [L(var!("a_$i"; lb=0.0, ub=w)) for i in 1:nh]
    y = [L(var!("y_$(j)_$s"; lb=0.0, ub=yU[j, s])) for j in 1:ny, s in 1:S]
    π = [L(var!("p_$(kk)_$s"; lb=0.0, ub=du[s])) for kk in 1:m, s in 1:S]
    κ = L(var!("kap"; lb=0.0, ub=1.0))
    rhs(kk, s) = nd.u[kk, s] + (nd.hrow[kk] > 0 ? nd.hcoef[kk] * α[nd.hrow[kk]] : 0.0) + nz_gx(nd, kk, s, x)
    nbin = 0
    for s in 1:S
        for kk in 1:m
            sl = @expression(model, rhs(kk, s) - sum(nd.A[kk, j] * y[j, s] for j in 1:ny if nd.A[kk, j] != 0))
            LC(con!("pf_$(kk)_$s", @constraint(model, sl >= 0)))
            if kk in capr                                               # π ⊥ 용량 행 여유
                b = L(var!("bp_$(kk)_$s"; bin=true)); nbin += 1
                LC(con!("cpv_$(kk)_$s", @constraint(model, π[kk, s] <= du[s] * b)))
                LC(con!("cps_$(kk)_$s", @constraint(model, sl <= capU[kk, s] * (1 - b))))
            end
        end
        for j in 1:ny                                                  # 쌍대 가능 + y ⊥ 쌍대 여유
            sd = @expression(model, sum(nd.A[kk, j] * π[kk, s] for kk in 1:m if nd.A[kk, j] != 0) - nd.c[j] * d[s])
            LC(con!("df_$(j)_$s", @constraint(model, sd >= 0)))
            b = L(var!("by_$(j)_$s"; bin=true)); nbin += 1
            LC(con!("cyv_$(j)_$s", @constraint(model, y[j, s] <= yU[j, s] * b)))
            LC(con!("cys_$(j)_$s", @constraint(model, sd <= (colA1[j] * du[s] + abs(nd.c[j])) * (1 - b))))
        end
    end
    slw = @expression(model, w - sum(α))
    LC(con!("hw", @constraint(model, slw >= 0)))
    bk = L(var!("bk"; bin=true)); nbin += 1
    LC(con!("ckv", @constraint(model, κ <= bk))); LC(con!("cks", @constraint(model, slw <= w * (1 - bk))))
    for i in 1:nh                                                      # α 의 정상 조건 + α ⊥ 여유
        sa = @expression(model, κ - sum(nd.hcoef[kk] * π[kk, s] for kk in capr, s in 1:S if nd.hrow[kk] == i))
        LC(con!("da_$i", @constraint(model, sa >= 0)))
        b = L(var!("ba_$i"; bin=true)); nbin += 1
        LC(con!("cav_$i", @constraint(model, α[i] <= w * b))); LC(con!("cas_$i", @constraint(model, sa <= 1.0 * (1 - b))))
    end

    # ---- 하위: 실현 흐름 ŷ, φ, CVaR (최악 k 개) ----
    ŷ = [L(var!("z_$(j)_$s"; lb=0.0, ub=yU[j, s])) for j in 1:ny, s in 1:S]
    for s in 1:S, kk in 1:m
        LC(con!("rf_$(kk)_$s", @constraint(model, sum(nd.A[kk, j] * ŷ[j, s] for j in 1:ny if nd.A[kk, j] != 0) <= rhs(kk, s))))
    end
    z = [L(var!("u_$s"; bin=true)) for s in 1:S]; nbin += S
    LC(con!("usum", @constraint(model, sum(z) == k)))
    wv = [L(var!("w_$s"; lb=0.0, ub=φhi[s])) for s in 1:S]      # φ ≥ 0 이라 z_s = 0 이면 w_s = 0
    for s in 1:S
        LC(con!("wphi_$s", @constraint(model, wv[s] - sum(nd.ell[j] * ŷ[j, s] for j in 1:ny if nd.ell[j] != 0) <= 0)))
        LC(con!("wz_$s", @constraint(model, wv[s] - φhi[s] * z[s] <= 0)))
    end
    @objective(model, Min, sum(wv) / k + dot(nd.qx, x))
    return (model=model, x=x, lower_vars=lower_vars, lower_cons=lower_cons, upper_cons=upper_cons, wvars=wv, k=k,
            nbin_lower=nbin, bigm=(capU=capU, yU=yU, φhi=φhi, εt=εt))
end

"""
    nz_mibs_write(nd, prefix; phi_optimizer) -> (mps, aux)

prefix.mps (MOI MPS 작성기) 와 prefix.aux (MibS 이름 기반 형식: @NUMVARS, @NUMCONSTRS, @VARSBEGIN 이름 계수, @CONSTRSBEGIN 이름, @MPS)
를 쓴다. 하위 목적 계수 = −1/k (w_s), 나머지 0 (MibS 는 하위 목적을 최소화).
"""
function nz_mibs_write(nd::NZData, prefix::AbstractString; phi_optimizer)
    M = nz_mibs_model(nd; phi_optimizer=phi_optimizer)
    mps = prefix * ".mps"; aux = prefix * ".aux"
    write_to_file(M.model, mps)
    wset = Set(M.wvars)
    open(aux, "w") do io
        println(io, "@NUMVARS"); println(io, length(M.lower_vars))
        println(io, "@NUMCONSTRS"); println(io, length(M.lower_cons))
        println(io, "@VARSBEGIN")
        for v in M.lower_vars
            println(io, name(v), " ", v in wset ? @sprintf("%.17g", -1 / M.k) : "0")
        end
        println(io, "@VARSEND")
        println(io, "@CONSTRSBEGIN")
        for c in M.lower_cons; println(io, name(c)); end
        println(io, "@CONSTRSEND")
        println(io, "@NAME"); println(io, nd.name * "_beliefDR")
        println(io, "@MPS"); println(io, basename(mps))
    end
    return (mps=mps, aux=aux, nlower_vars=length(M.lower_vars), nlower_cons=length(M.lower_cons), nbin_lower=M.nbin_lower, k=M.k)
end
