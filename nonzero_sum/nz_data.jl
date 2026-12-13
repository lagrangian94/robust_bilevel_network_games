"""
nz_data.jl — 비제로섬 확장 (docs/nonzero_sum_extension.html) 용 일반 LP recourse 데이터.

모델
  리더:     min_{x∈X} q_xᵀx + sup_{(P,P̃)} sup_{h∈Ψ(x,P̃)} CVaR_β^P[ φ(x,h,ξ) ]
  follower: Ψ(x,P̃) = argmax_{h∈H} c0ᵀh + E^P̃[Q(x,h,ξ)],   H = {h ≥ 0 : W h ≤ w}
  recourse: Q(x,h,ξˢ) = max{ cᵀy : A y ≤ r_s(x,h), y ≥ 0 }
            r_s(x,h)_k = u_k^s + hcoef_k · h_{hrow(k)} + g_k^s · x_{xrow(k)}     (행마다 h, x 는 많아야 하나)
  리더 평가: φ_s = max{ ℓᵀy : y ∈ argmax Q }   (pessimistic, ℓ = c 이면 zero-sum)

상계 (Ω 의 McCormick / exact penalty)
  thetaU  : follower 최적성 벌점 θ^U (html Step 2, Lemma 2)
  piLU[k] : 리더 쪽 π̂_k 상계 (A^Tπ ≥ ℓ + θ^U c 의 최적 꼭짓점), x 행에서만 사용
  piFU[k] : follower 자신의 recourse dual 상계 (A^Tπ ≥ c), x 행에서만 사용. π̃ 상계 = λ^U·piFU
  lambdaU : follower 블록 exact penalty λ^U (ψ⁰ = λx McCormick)
  varpiU[k]: ϖ_k/r_s 의 상계 (h 행에서만 사용: bilinear α·ϖ 의 spatial B&B 용)
"""

using LinearAlgebra, Random, Printf

struct NZData
    name::String
    # recourse
    A::Matrix{Float64}          # m × ny
    c::Vector{Float64}          # ny, follower recourse 목적 (max)
    ell::Vector{Float64}        # ny, 리더 평가 (max 형태 손실)
    u::Matrix{Float64}          # m × S
    hrow::Vector{Int}           # m, 0 = h 없음
    hcoef::Vector{Float64}      # m
    xrow::Vector{Int}           # m, 0 = x 없음
    g::Matrix{Float64}          # m × S
    # follower here-and-now
    W::Matrix{Float64}          # nW × nh
    wvec::Vector{Float64}       # nW
    c0::Vector{Float64}         # nh, follower 1단계 목적 (max)
    hU::Vector{Float64}         # nh, h 상한 (H 에서 유도)
    # 리더
    nx::Int
    x_allowed::Vector{Bool}
    gamma::Int                  # 1ᵀx ≤ γ
    qx::Vector{Float64}         # 출점비 등 (OMP 목적에만)
    # ambiguity
    S::Int
    q_hat::Vector{Float64}
    eps_hat::Float64
    eps_tilde::Float64
    beta::Float64
    # 상계
    thetaU::Float64
    piLU::Vector{Float64}
    piFU::Vector{Float64}
    lambdaU::Float64
    varpiU::Vector{Float64}
    # 진단용 (location)
    meta::Dict{Symbol,Any}
end

nz_m(nd::NZData) = size(nd.A, 1)
nz_ny(nd::NZData) = size(nd.A, 2)
nz_nh(nd::NZData) = length(nd.c0)

"""
x 항목 (2026-11-20): 행 k 의 우변 중 x 부분은 Σ_{항목 e: k_e = k} g_eˢ x_{i_e}.
xrow/g 가 행마다 항목 하나를 주고, meta[:xextra] = [(k, i, gˢ 벡터), ...] 가 같은 행에 항목을 더 붙인다
(입지의 거점별 크기 단계: 용량 행 하나에 단계마다 이진변수 하나, b_i(x) = Σ_k b^k x_i^k). 원고 식 b_x(ξ) = u + Σ_i x_i g_i 와 같은 꼴.
Ω 의 x 곱 선형화 (ρ¹·ρ²·ρ³, 이진 x 와 쌍대 상계의 McCormick) 는 항목마다 따로 두면 정확하다 (nz_omega.jl).
반환: 항목 벡터 [(k, i, g)], 앞쪽은 xrow 순서 (항목이 xrow 뿐이면 예전 X 행 순서와 같음)
"""
function nz_xentries(nd::NZData)
    E = NamedTuple{(:k, :i, :g),Tuple{Int,Int,Vector{Float64}}}[]
    for k in 1:nz_m(nd)
        nd.xrow[k] > 0 && push!(E, (k=k, i=nd.xrow[k], g=nd.g[k, :]))
    end
    for (k, i, gv) in get(nd.meta, :xextra, ())
        length(gv) == nd.S || error("nz_xentries: meta[:xextra] 의 계수 길이 $(length(gv)) ≠ S = $(nd.S)")
        push!(E, (k=k, i=i, g=Float64.(gv)))
    end
    return E
end

"행 k, 시나리오 s 의 우변 x 부분 Σ_e g_eˢ x_{i_e} (x 는 실수 벡터 또는 JuMP 변수)"
function nz_gx(nd::NZData, k, s, x)
    v = nd.xrow[k] > 0 ? nd.g[k, s] * x[nd.xrow[k]] : 0.0
    for (kk, i, gv) in get(nd.meta, :xextra, ())
        kk == k && (v += gv[s] * x[i])
    end
    return v
end

"""
    nz_eq_pairs(nd) -> Dict(k⁻ => k⁺)

등식 h 행 쌍 (2026-11-20, 입지의 약정 물량 Σ_j y^R_ij + s_i = h_i). hcoef < 0 인 h 행 k⁻ 마다 A[k⁺,:] = −A[k⁻,:], u[k⁺,:] = −u[k⁻,:],
같은 h 좌표, hcoef[k⁺] = −hcoef[k⁻] > 0, 두 행 모두 x 없음 인 짝 k⁺ 를 찾는다 (등식 = 부등식 두 개).
두 recourse 쌍대를 같이 t 만큼 올려도 Aᵀσ 와 쌍대 목적 rᵀσ 가 그대로이고 (우변도 서로 반대), F·WD·Fh 도 그대로라,
둘 중 하나가 0 인 정규형 σ⁺ = ν⁺, σ⁻ = ν⁻ (ν = σ⁺ − σ⁻ = 등식의 승수) 만 봐도 일반성을 잃지 않는다 (nz_canon_pairs!).
짝이 없는 hcoef < 0 인 h 행이 있으면 오류: α-B&B 의 쌍대 범위 논증 (h 행 우변 ≥ 0) 이 성립하지 않는다.
"""
function nz_eq_pairs(nd::NZData)
    P = Dict{Int,Int}()
    m = nz_m(nd)
    hasx(k) = nd.xrow[k] > 0 || any(e -> e[1] == k, get(nd.meta, :xextra, ()))
    for k in 1:m
        (nd.hrow[k] > 0 && nd.hcoef[k] < 0) || continue
        cand = [k2 for k2 in 1:m if k2 != k && nd.hrow[k2] == nd.hrow[k] && nd.hcoef[k2] == -nd.hcoef[k] &&
                nd.A[k2, :] == -nd.A[k, :] && nd.u[k2, :] == -nd.u[k, :] && !hasx(k) && !hasx(k2)]
        length(cand) == 1 || error("nz_eq_pairs: hcoef < 0 인 h 행 $k 의 짝 (등식의 다른 쪽) 이 $(length(cand)) 개 — 1 개여야 함")
        P[k] = cand[1]
    end
    return P
end

"recourse 쌍대 σ (m × S 또는 m) 의 등식 쌍을 정규형으로: ν = σ⁺ − σ⁻ 를 σ⁺ = ν⁺, σ⁻ = ν⁻ 로 (Aᵀσ·쌍대 목적 불변)"
function nz_canon_pairs!(σ::AbstractArray, nd::NZData; P=nz_eq_pairs(nd))
    for (kn, kp) in P, s in axes(σ, 2)
        ν = σ[kp, s] - σ[kn, s]
        σ[kp, s] = max(ν, 0.0); σ[kn, s] = max(-ν, 0.0)
    end
    return σ
end

"r_s(x,h) 계산 (x, h 는 실수 벡터)"
function nz_rhs(nd::NZData, x, h, s)
    r = copy(nd.u[:, s])
    for k in eachindex(r)
        nd.hrow[k] > 0 && (r[k] += nd.hcoef[k] * h[nd.hrow[k]])
        nd.xrow[k] > 0 && (r[k] += nd.g[k, s] * x[nd.xrow[k]])
    end
    for (k, i, gv) in get(nd.meta, :xextra, ())
        r[k] += gv[s] * x[i]
    end
    return r
end

"""
시나리오별 상자 (2026-11-20, 원고 6.1.2: 볼마다 |q_s − q̂_s| ≤ r/√S 와 교집합, Sadana–Delage budgeted set).
meta[:box] = (al, au, dl, du) 이면 리더 분포 a ∈ [al, au], follower belief d ∈ [dl, du] 를 TV 볼에 더한다. 없으면 nothing.
"""
function nz_box(nd::NZData)
    haskey(nd.meta, :box) || return nothing
    bx = nd.meta[:box]
    q = nd.q_hat
    (all(bx.al .<= q .+ 1e-12) && all(q .<= bx.au .+ 1e-12) && all(bx.dl .<= q .+ 1e-12) && all(q .<= bx.du .+ 1e-12)) ||
        error("nz_box: 상자가 q̂ 를 담지 않음")
    return bx
end

"""상자가 있으면 a, d (JuMP 변수 벡터, 상·하한이 이미 있는 변수) 의 상·하한을 상자로 좁힌다 (KKT·정확 평가처럼 Ω 를 거치지 않는 모형용).
nz_data.jl 은 JuMP 를 쓰지 않으므로 매크로 대신 set_lower_bound/set_upper_bound (부를 때 JuMP 가 있어야 함)."""
function nz_add_box!(model, a, d, nd::NZData)
    bx = nz_box(nd)
    bx === nothing && return nothing
    for s in 1:nd.S
        set_lower_bound(a[s], max(lower_bound(a[s]), bx.al[s])); set_upper_bound(a[s], min(upper_bound(a[s]), bx.au[s]))
        set_lower_bound(d[s], max(lower_bound(d[s]), bx.dl[s])); set_upper_bound(d[s], min(upper_bound(d[s]), bx.du[s]))
    end
    return nothing
end

"반지름 ε̂, ε̃ 의 볼마다 폭 ε/√S 상자 (원고 규칙) 를 meta[:box] 에 둔다"
function nz_set_box!(nd::NZData)
    q = nd.q_hat; S = nd.S
    wa = nd.eps_hat / sqrt(S); wd = nd.eps_tilde / sqrt(S)
    nd.meta[:box] = (al=max.(0.0, q .- wa), au=min.(1.0, q .+ wa), dl=max.(0.0, q .- wd), du=min.(1.0, q .+ wd))
    return nd
end

"""
종속 ambiguity set (belief 결합) 반경 δ: 𝒟_δ = {(p, p̃) ∈ D̂ × D̃ : d_TV(p, p̃) ≤ δ}.
meta[:delta] 에 저장 (없으면 Inf = 기존 rectangular). δ ≥ ε̂ + ε̃ 이면 결합은 비활성 (삼각부등식).
"""
nz_delta(nd::NZData) = Float64(get(nd.meta, :delta, Inf))
"결합 제약을 Ω 등에 넣어야 하는가 (유한 δ)"
nz_coupled(nd::NZData) = isfinite(nz_delta(nd))

"δ 만 바꾼 사본 (meta 는 얕은 복사라 원본과 공유하지 않음). δ = Inf 는 rectangular"
function nz_with_delta(nd::NZData, δ::Real)
    meta = copy(nd.meta); meta[:delta] = Float64(δ)
    return NZData(nd.name, nd.A, nd.c, nd.ell, nd.u, nd.hrow, nd.hcoef, nd.xrow, nd.g,
                  nd.W, nd.wvec, nd.c0, nd.hU, nd.nx, nd.x_allowed, nd.gamma, nd.qx,
                  nd.S, nd.q_hat, nd.eps_hat, nd.eps_tilde, nd.beta,
                  nd.thetaU, nd.piLU, nd.piFU, nd.lambdaU, nd.varpiU, meta)
end

"""
    nz_theta_circuit_exact(nd; maxpaths=10^8) -> (θ̄, 정보)

location (reservation = :pair) 의 정확한 circuit 상계 θ̄ = max { ℓᵀg / (−cᵀg) : g 는 [A; −I] 의 circuit, cᵀg < 0, ℓᵀg > 0 }.

Lemma phi (ii) 에 쓰이는 근거: 비관적 최적 꼭짓점 y* 에서 Y(b) = {y ≥ 0 : Ay ≤ b} 의 접뿔은 모서리 방향 (= circuit) 들로
생성되고, 최적면 안의 방향은 ℓᵀg ≤ 0 이므로 ℓᵀ(y − y*) ≤ θ̄ (z* − cᵀy) 가 모든 y ∈ Y(b), 모든 b 에서 성립 → θᵁ = θ̄ 로 충분.

pair 행렬의 행은 수요 (고객 j), 선주문 (y^R_ij 하나만), 용량 (점포 i) 이고 선주문 행은 열 하나에만 걸려 circuit 조건에
제약을 더하지 않는다. 따라서 circuit 은 점포–고객 이분 다중그래프 (쌍마다 R, S 두 호) 의 단순 교대 경로 (부호 +, −, + …,
끝점 행은 여유) 또는 짝수 사이클이다. 사이클과 고객–고객 경로는 점포마다 들어오고 나가는 흐름이 같아 ℓᵀg = 0 이므로,
모든 단순 경로를 열거해 비율의 최댓값을 구한다 (g 와 −g 모두). 기존 :circuit (v / 거리 해상도) 은 비용 변화를 해상도로
하한한 것이라 이 값 이상이다.
"""
function nz_theta_circuit_exact(nd::NZData; maxpaths::Int=10^8)
    meta = nd.meta
    get(meta, :reservation, :none) == :pooled && return _nz_theta_circuit_exact_pooled(nd; maxpaths=maxpaths)
    get(meta, :reservation, :none) == :pair || error("nz_theta_circuit_exact: location reservation = :pair | :pooled 전용")
    nst, ncu = meta[:nst], meta[:ncu]
    iyR, iyS = meta[:iyR], meta[:iyS]
    cost(col) = -nd.c[col]                                  # follower 비용 (nd.c 는 follower 가 최대화하는 −비용)
    # 호: (열, 점포, 고객). 노드 번호: 점포 1..nst, 고객 nst+1..nst+ncu
    arcs = [(col, i, j) for i in 1:nst, j in 1:ncu for col in (iyR(i, j), iyS(i, j))]
    inc = [Int[] for _ in 1:(nst + ncu)]
    for (a, (_, i, j)) in enumerate(arcs); push!(inc[i], a); push!(inc[nst + j], a); end
    best = 0.0; arg = nothing; npaths = 0
    visited = falses(nst + ncu)
    path = Int[]
    function visit(node, sign, gc, gl)
        for a in inc[node]
            col, i, j = arcs[a]
            nxt = node == i ? nst + j : i
            visited[nxt] && continue
            gc2 = gc + sign * cost(col); gl2 = gl + sign * nd.ell[col]
            npaths += 1
            npaths > maxpaths && error("nz_theta_circuit_exact: 경로 수가 maxpaths 를 넘음")
            push!(path, a)
            for σ in (1.0, -1.0)                            # g 와 −g
                dc, dl = σ * gc2, σ * gl2                     # dc = 비용 증가 = −cᵀg, dl = ℓᵀg
                if dc > 1e-9 && dl > 1e-12 && dl / dc > best
                    best = dl / dc; arg = (copy(path), σ, dc, dl)
                end
            end
            visited[nxt] = true
            visit(nxt, -sign, gc2, gl2)
            visited[nxt] = false
            pop!(path)
        end
    end
    for start in 1:(nst + ncu)
        visited[start] = true
        visit(start, 1.0, 0.0, 0.0)
        visited[start] = false
    end
    desc = arg === nothing ? "ℓᵀg > 0 인 비용 증가 circuit 없음" :
        join([(s = (k % 2 == 1 ? "+" : "−"); (col, i, j) = arcs[a];
               "$(s)$(col == iyR(i, j) ? "R" : "S")($(i),$(j))") for (k, a) in enumerate(arg[1])], " ") *
        "  (부호 $(arg[2] > 0 ? "+" : "−"), 비용 증가 $(arg[3]), ℓ 변화 $(arg[4]))"
    return best, Dict(:npaths => npaths, :circuit => desc)
end

"""
    _nz_theta_circuit_exact_pooled(nd; maxpaths) -> (θ̄, 정보)

location (reservation = :pooled, 점포별 예약 풀 Σ_j y^R_ij ≤ h_i) 의 정확한 circuit 상계. nz_theta_circuit_exact 가 부른다.

사영: F_ij = y^R_ij + y^S_ij, res_i = Σ_j y^R_ij, spot_i = Σ_j y^S_ij. 현장구매 프리미엄이 점포마다 일정 (p_ij = p_i) 하고
ℓ 이 y^R, y^S 를 구분하지 않으면 cᵀy = −(Σ c_ij F_ij + Σ_i p_i spot_i), ℓᵀy = Σ ℓ_ij F_ij 로 사영 변수만의 함수다.
Y(b) 의 사영 N(b) 는 순환 네트워크 s → 점포 i (호 둘: 예약 res_i ≤ h_i 비용 0, 현장 spot_i 비용 p_i),
점포 i → 고객 j (F_ij, 비용 c_ij, 점포 유입 = 용량 이하), 고객 j → t (≥ ξ_j), t → s 의 흐름이다 (F 가 주어지면
res_i ≤ Σ_j F_ij 이므로 y^R_ij ≤ F_ij, Σ_j y^R_ij = res_i 인 분해가 있어 사영이 정확하다).
Lemma phi (ii) 의 논증은 어떤 다면체 {z : Mz ≤ b} 에도 성립하므로 N(b) 에 쓰면 되고 (비관적 최적값과 두 목적의 값은
사영에서 같다), 네트워크 행렬의 circuit 은 단순 사이클이다. 점포의 총판매량을 바꾸는 사이클은 s 를 지나야 하므로
(점포의 유입 호는 s 에서 오는 둘뿐) 사이클은 s → 점포 i → (점포–고객 교대 경로) → 점포 k ← s 또는 → 고객 j → t → s 이고,
모두 열거해 max ℓᵀg / (−cᵀg) (cᵀg < 0, ℓᵀg > 0, g 와 −g) 를 구한다. s 를 지나지 않는 사이클은 점포 총량을 안 바꿔 ℓᵀg = 0.
"""
function _nz_theta_circuit_exact_pooled(nd::NZData; maxpaths::Int=10^8)
    meta = nd.meta
    nst, ncu = meta[:nst], meta[:ncu]
    iyR, iyS = meta[:iyR], meta[:iyS]
    cst = [-nd.c[iyR(i, j)] for i in 1:nst, j in 1:ncu]                     # 예약분 단위 비용 c_ij
    prem = [-nd.c[iyS(i, j)] - cst[i, j] for i in 1:nst, j in 1:ncu]       # 현장 프리미엄 p_ij
    ell = [nd.ell[iyR(i, j)] for i in 1:nst, j in 1:ncu]
    for i in 1:nst, j in 1:ncu
        isapprox(prem[i, j], prem[i, 1]; atol=1e-9) || error("_nz_theta_circuit_exact_pooled: 점포 $i 의 현장 프리미엄이 고객마다 다름 — 사영 논증이 성립 안 함")
        nd.ell[iyS(i, j)] == ell[i, j] || error("_nz_theta_circuit_exact_pooled: ℓ 이 예약분/현장분을 구분함 — 사영 논증이 성립 안 함")
    end
    entry = [(0.0, prem[i, 1]) for i in 1:nst]                              # s → 점포 i 의 두 호 (예약, 현장) 비용
    # 조기 종료 상계: 비용이 모두 1/D 의 배수면 비용 증가 > 0 인 사이클은 ≥ 1/D 이고, 사이클은 s 를 한 번 지나므로 |ℓᵀg| ≤ max |ℓ| (점포 하나의
    # 총량이 1 단위 바뀜, 사이에 지나는 점포는 들어온 만큼 나감 — ℓ 이 점포마다 고객과 무관할 때). 열거 중 이 값에 닿으면 더 볼 필요가 없다
    D = get(meta, :D, nothing)
    ellconst = all(isapprox(ell[i, j], ell[i, 1]; atol=1e-12) for i in 1:nst, j in 1:ncu)
    lattice = D !== nothing && all(isapprox(x * D, round(x * D); atol=1e-6) for x in vcat(vec(cst), prem[:, 1]))
    cap = (ellconst && lattice) ? maximum(abs, ell) * D : Inf
    best = 0.0; arg = nothing; npaths = 0
    vst = falses(nst); vcu = falses(ncu); path = Tuple{Symbol,Int,Int}[]
    function rec!(gc, gl, closing)
        for σ in (1.0, -1.0)                                                # g 와 −g. gc = 비용 증가 (−cᵀg), gl = ℓᵀg
            dc, dl = σ * gc, σ * gl
            if dc > 1e-9 && dl > 1e-12 && dl / dc > best
                best = dl / dc; arg = (vcat(path, [closing]), σ, dc, dl)
            end
        end
    end
    done() = best >= cap * (1 - 1e-9)
    function at_store(i, gc, gl)                                            # 점포 i 에 들어옴 → 새 고객으로 정방향
        for j in 1:ncu
            done() && return
            vcu[j] && continue
            npaths += 1
            npaths > maxpaths && error("_nz_theta_circuit_exact_pooled: 경로 수가 maxpaths 를 넘음")
            vcu[j] = true; push!(path, (:F, i, j))
            at_customer(j, gc + cst[i, j], gl + ell[i, j])
            pop!(path); vcu[j] = false
        end
    end
    function at_customer(j, gc, gl)                                         # 고객 j 에 정방향으로 들어옴
        rec!(gc, gl, (:t, 0, j))                                            # j → t → s 로 닫기 (비용 0)
        for k in 1:nst
            done() && return
            vst[k] && continue
            vst[k] = true; push!(path, (:Fback, k, j))
            gc2, gl2 = gc - cst[k, j], gl - ell[k, j]
            for (e, nm) in zip(entry[k], (:res, :spot))
                rec!(gc2 - e, gl2, (nm, k, 0))                              # s → k 를 역방향으로 닫기
            end
            at_store(k, gc2, gl2)
            pop!(path); vst[k] = false
        end
    end
    for i in 1:nst, (e, nm) in zip(entry[i], (:res, :spot))
        vst[i] = true; push!(path, (nm, i, 0))
        at_store(i, e, 0.0)
        pop!(path); vst[i] = false
    end
    fmt(t) = t[1] == :F ? "+F($(t[2]),$(t[3]))" : t[1] == :Fback ? "−F($(t[2]),$(t[3]))" : t[1] == :t ? "→t" : "$(t[1])($(t[2]))"
    desc = arg === nothing ? "ℓᵀg > 0 인 비용 증가 circuit 없음" :
        join(fmt.(arg[1]), " ") * "  (부호 $(arg[2] > 0 ? "+" : "−"), 비용 증가 $(arg[3]), ℓ 변화 $(arg[4]))"
    return best, Dict(:npaths => npaths, :circuit => desc, :cap => cap, :early => done())
end

"h 상한 (hU) 만 바꾼 사본 (α-B&B 프리솔브용)"
nz_with_hU(nd::NZData, hU) = NZData(nd.name, nd.A, nd.c, nd.ell, nd.u, nd.hrow, nd.hcoef, nd.xrow, nd.g,
    nd.W, nd.wvec, nd.c0, Float64.(hU), nd.nx, nd.x_allowed, nd.gamma, nd.qx,
    nd.S, nd.q_hat, nd.eps_hat, nd.eps_tilde, nd.beta,
    nd.thetaU, nd.piLU, nd.piFU, nd.lambdaU, nd.varpiU, nd.meta)

"""
    nz_presolve_hU(nd, x̄) -> (hU', 고정된 좌표 수)

x̄ 에서 follower 의 최적 반응이 항상 0 인 예약 좌표의 상한을 0 으로 (location 전용, 다른 인스턴스는 그대로).
x̄ 에서 닫힌 B 점포는 용량이 0 이라 그 점포의 예약분을 받을 수 없는데 예약비 f > 0 (c0 < 0) 는 내므로, 그 예약은
엄격히 지배되어 Ψ(x̄, p̃) 의 모든 원소에서 0 이다. 정의역을 {그 좌표 = 0} 으로 줄여도 Ψ 를 포함하므로 V*(x̄) 는 그대로이고,
줄인 정의역의 점은 원래 Ω 의 실행가능해라 거기서 만든 cut 도 유효하다.
"""
function nz_presolve_hU(nd::NZData, x̄)
    hU = copy(nd.hU)
    get(nd.meta, :kind, nothing) == :location || return hU, 0
    nA, nst, ncu = nd.meta[:nA], nd.meta[:nst], nd.meta[:ncu]
    hidx = nd.meta[:hidx]
    nfix = 0
    # 거점 → x 번호: 크기 단계가 있으면 meta[:site_x][i] (그 거점의 단계 변수들), 없으면 x_{i−nA} 하나
    sx = get(nd.meta, :site_x, nothing)
    for i in nA+1:nst
        (sx === nothing ? x̄[i - nA] : sum(x̄[t] for t in sx[i]; init=0.0)) > 0.5 && continue
        for j in (nd.meta[:reservation] == :pair ? (1:ncu) : (1:1))
            k = hidx(i, j)
            nd.c0[k] < 0 || error("nz_presolve_hU: 예약비가 양수가 아님 (c0[$k] = $(nd.c0[k])) — 지배 논증이 성립 안 함")
            hU[k] > 0 && (hU[k] = 0.0; nfix += 1)
        end
    end
    return hU, nfix
end

"같은 데이터에서 상계만 바꾼 사본"
function nz_with_bounds(nd::NZData; thetaU=nd.thetaU, lambdaU=nd.lambdaU, piLU=nothing)
    if piLU === nothing
        # piLU 가 θ^U 에 비례하도록 만든 인스턴스 (location) 는 다시 계산
        piLU = haskey(nd.meta, :piLU_fn) ? nd.meta[:piLU_fn](thetaU) : nd.piLU
    end
    return NZData(nd.name, nd.A, nd.c, nd.ell, nd.u, nd.hrow, nd.hcoef, nd.xrow, nd.g,
                  nd.W, nd.wvec, nd.c0, nd.hU, nd.nx, nd.x_allowed, nd.gamma, nd.qx,
                  nd.S, nd.q_hat, nd.eps_hat, nd.eps_tilde, nd.beta,
                  thetaU, piLU, nd.piFU, lambdaU, nd.varpiU, nd.meta)
end


# =====================================================================
# SGB128 (John Burkardt, https://people.sc.fsu.edu/~jburkardt/datasets/cities/cities.html), data/sgb128/
# =====================================================================
const _SGB128_DIR = joinpath(@__DIR__, "data", "sgb128")
_sgb_lines(file) = [l for l in eachline(joinpath(_SGB128_DIR, file)) if !isempty(strip(l)) && !startswith(l, "#")]
"128 × 2 XY 좌표"
sgb128_xy() = permutedims(hcat([parse.(Float64, split(l)) for l in _sgb_lines("sgb128_xy.txt")]...))
"128 개 도시 이름"
sgb128_names() = strip.(_sgb_lines("sgb128_name.txt"))

# =====================================================================
# SGB15 (Yanıkoğlu & Kuhn 2018, SIAM J. Optim. §7 의 예): SGB128 의 인구 상위 15 개 도시, data/sgb15/
# =====================================================================
const _SGB15_FILE = joinpath(@__DIR__, "data", "sgb15", "sgb15_kuhn.txt")
"""
    sgb15_kuhn() -> (; names, abbr, pop, road, idx)

Yanıkoğlu–Kuhn Table 7.1 의 도시 이름·약어·인구·도로 거리 (마일, 표의 순서) 와 각 도시의 SGB128 번호.
표의 (Toronto, San Francisco) = 480 은 SGB128 좌표의 직선거리 약 3,000 과 맞지 않지만 표대로 둔다 (data 파일 주석).
"""
function sgb15_kuhn()
    L = [split(l, "|") for l in eachline(_SGB15_FILE) if !isempty(strip(l)) && !startswith(l, "#")]
    names = String.(strip.(getindex.(L, 1))); abbr = String.(strip.(getindex.(L, 2)))
    pop = parse.(Float64, strip.(getindex.(L, 3)))
    road = permutedims(hcat([parse.(Float64, split(strip(l[4]))) for l in L]...))
    n = length(names)
    (n == 15 && size(road) == (15, 15) && road == road' && all(road[i, i] == 0 for i in 1:n)) ||
        error("sgb15_kuhn: 도시 15 개, 대칭·대각 0 인 거리표가 아님 ($_SGB15_FILE)")
    base = [String(strip(first(split(s, ",")))) for s in sgb128_names()]
    idx = map(names) do nm
        k = findall(==(nm), base)
        length(k) == 1 || error("sgb15_kuhn: SGB128 에서 '$nm' 이 $(length(k)) 번 나옴")
        k[1]
    end
    return (; names, abbr, pop, road, idx)
end
"기대 수요 μ_i: 인구에 대해 affine, 가장 작은 도시 50, 가장 큰 도시 100 (Yanıkoğlu–Kuhn §7)"
sgb15_mu(pop) = 50 .+ 50 .* (pop .- minimum(pop)) ./ (maximum(pop) - minimum(pop))


# =====================================================================
# 사전예약 location (html "적용 예", Goyal et al. 2023 JOC §7.1 기본 사례 규모)
# =====================================================================
"""
    make_location_instance(; n_loc=8, nA=1, nB=4, NB=4, S=5, seed=1, ...)

Goyal et al. (2023) §7.1 기본 사례를 따른다 (SGB128 좌표 대신 [0,1]² 균등 좌표).
  위치 n_loc 개 중 A 점포 nA, B 후보 nB, 나머지가 고객.
  용량: A 점포 bA (기본 720), B 후보 bB (기본 360). 출점비 qB (기본 305), 출점 수 ≤ NB.
  수요: 고객마다 U[dlo, dhi] (기본 [30, 240]), 시나리오 S 개, q̂ 균등.
  수송비 c_ij = Euclidean 거리를 dist_res (기본 0.1) 단위로 반올림.
  리더 손실 ℓ = −v (B 점포에서 나가는 모든 flow, v=5).
확장 (html): 고객이 사전예약 h 를 정함 (단위 예약비 f), 예약분은 c_ij, 현장구매는 c_ij + p.
  reservation = :pooled (기존) — 점포별 예약 풀 h_i, Σ_j y^R_ij ≤ h_i
                  pool_limit = :total (기본, 기존) — 한도 1ᵀh ≤ wres
                             | :store — 거점별 한도 h_i ≤ quota_i (retailer 모형: 공급 거점이 계약으로 팔 수 있는 용량, 2026-10-14)
              | :pair         — 고객×점포별 선주문 h_ij, y^R_ij ≤ h_ij, 점포별 선판매 할당량 Σ_j h_ij ≤ quota
                                (aggregate LP 가 개별 고객 선주문의 가격 균형과 같아지는 형태, test_nz_equilibrium.jl)
RCR: A 총용량 > 최대 총수요 (assert).
demand = :iid (기본, 시장마다 독립 U[dlo, dhi]) | :factor (지역 요인 모형, nfac 개 요인, 적재 범위 fac_a; 아래 주석)
coords = :sgb15 (2026-11-05) 은 Yanıkoğlu–Kuhn 의 SGB15 예 — make_sgb15_instance 로 부른다 (점포 노드 15 + 고객 노드 15).
"""
function make_location_instance(; coords::Symbol=:sgb128, n_loc=8, nA=1, nB=4, NB=4, S=5, seed=1,
        bA=720.0, bB=360.0, qB=305.0, dlo=30.0, dhi=240.0, v=5.0,
        p=nothing, f=nothing, wres=300.0, dist_res=nothing,
        reservation::Symbol=:pooled, quota=wres, pool_limit::Symbol=:total,
        eps_hat=0.2, eps_tilde=0.2, beta=0.4,
        thetaU=:circuit, lambdaU=nothing, bigm::Symbol=:tight,
        demand::Symbol=:iid, nfac::Int=2, fac_a=nothing, sgb15_dist::Symbol=:euclid, sgb15_set=nothing,
        S_pool::Union{Nothing,Int}=nothing)
    # S_pool (2026-12-13, 사용자 "고쳐도 돼", 심사 대응 5A): 수요 난수를 S_pool 개 시나리오만큼 뽑고 앞 S 개를 쓴다.
    #   같은 시드에서 S < S' ≤ S_pool 이면 S 개 시나리오가 S' 개의 앞부분이 된다 (겹치는 시나리오 묶음).
    #   기본 (nothing) 은 S_pool = S 라 예전과 같은 난수 호출, 같은 인스턴스.
    Sp = S_pool === nothing ? S : S_pool
    Sp >= S || error("make_location_instance: S_pool ($Sp) < S ($S)")
    reservation in (:pooled, :pair) || error("reservation = :pooled | :pair")
    pool_limit in (:total, :store) || error("pool_limit = :total | :store")
    reservation == :pair && pool_limit != :total && error("pool_limit 는 reservation = :pooled 전용")
    coords in (:sgb128, :sgb15, :random) || error("coords = :sgb128 | :sgb15 | :random")
    demand in (:iid, :factor) || error("demand = :iid | :factor")
    sgb15_dist in (:euclid, :road) || error("sgb15_dist = :euclid | :road")
    # λᵁ (follower exact penalty) 는 비용 단위에 묶인 상수. follower McCormick 상한이 λᵁ·(c^max + p) 라
    # 척도를 따라가야 한다. random 에서 경계가 v/해상도 = 50 → λᵁ = 1000. sgb128 (해상도 1) 은 경계 ~5 로 보고 100.
    sgb = coords in (:sgb128, :sgb15)
    lambdaU = lambdaU === nothing ? (sgb ? 100.0 : 1000.0) : Float64(lambdaU)
    # 거리 척도가 좌표에 따라 다르므로 p, f, 해상도의 기본값도 다름
    #   :sgb128, :sgb15 — XY 좌표 (또는 도로 거리) 가 마일 척도 (sgb128 점포-고객 거리 217~2,971, 평균 1,162) → 정수 반올림, p = 200, f = 50
    #   :random — [0,1]² → 0.1 단위 반올림, p = 0.3, f = 0.1 (2026-10-06~07 의 초기 실험)
    p = p === nothing ? (sgb ? 200.0 : 0.3) : Float64(p)
    f = f === nothing ? (sgb ? 50.0 : 0.1) : Float64(f)
    dist_res = dist_res === nothing ? (sgb ? 1.0 : 0.1) : Float64(dist_res)
    rng = MersenneTwister(seed)
    nst = nA + nB
    ncu = n_loc - nst
    @assert ncu >= 1
    st = 1:nst                      # 1..nA = A, nA+1..nst = B 후보
    cu = nst+1:n_loc
    if coords == :sgb128
        # Goyal et al. (2023) §7.1 기본 사례: SGB128 (Burkardt) 의 처음 8 개 도시, 적격 위치 1,2,3,4,6 중 A 는 6,
        # 나머지 5,7,8 이 고객. c_ij = 좌표 Euclidean 거리. 여기서는 점포 (A 먼저) → 고객 순으로 재배열
        @assert (n_loc, nA, nB) == (8, 1, 4) "coords=:sgb128 은 Goyal 기본 사례 (n_loc=8, nA=1, nB=4) 전용"
        xy = sgb128_xy()
        order = [6, 1, 2, 3, 4, 5, 7, 8]
        coord = xy[order, :]
        cities = sgb128_names()[order]
    elseif coords == :sgb15
        # Yanıkoğlu–Kuhn §7: 15 개 도시 모두 고객이고 출점 가능, A 는 Saint Louis·San Jose. 같은 도시에 점포 노드와 고객 노드를
        # 둔다 (점포 노드 = A 2 + B 후보 13, 고객 노드 = 표 순서 15). 같은 도시의 수송비는 0.
        @assert (n_loc, nA, nB) == (30, 2, 13) "coords=:sgb15 은 점포 노드 15 (A 2 + B 13) + 고객 노드 15 (n_loc = 30) 전용"
        # sgb15_set (2026-11-20): Yanıkoğlu–Kuhn 15 도시 대신 다른 15 도시 (loc_tkp.jl 의 지리). (; names, A, pop, idx), road 없음
        kd = sgb15_set === nothing ? sgb15_kuhn() : sgb15_set
        anames = sgb15_set === nothing ? ["Saint Louis", "San Jose"] : sgb15_set.A
        ia = [findfirst(==(a), kd.names) for a in anames]
        any(isnothing, ia) && error("make_location_instance: A 도시 $anames 가 도시 목록에 없음")
        order = vcat(ia, setdiff(1:15, ia))
        xy = sgb128_xy()
        coord = vcat(xy[kd.idx[order], :], xy[kd.idx, :])
        cities = vcat(kd.names[order], kd.names)
    else
        coord = rand(rng, n_loc, 2)
        cities = String[]
    end
    dist = [round(norm(coord[i, :] .- coord[j, :]) / dist_res) * dist_res for i in st, j in cu]
    if coords == :sgb15 && sgb15_dist == :road
        sgb15_set === nothing || error("sgb15_set 에는 도로 거리가 없음 (sgb15_dist = :euclid)")
        dist = [kd.road[order[i], j] for i in 1:nst, j in 1:ncu]
    end
    if coords == :sgb15
        # Yanıkoğlu–Kuhn §7: ξ_i ~ U[μ_i/2, 3μ_i/2] 도시마다 독립, μ_i 는 인구에 따라 50~100
        demand == :iid || error("coords=:sgb15 은 demand = :iid (Yanıkoğlu–Kuhn 의 독립 균등 수요) 전용")
        μ = sgb15_mu(kd.pop)
        ξ = round.(μ .* (0.5 .+ rand(rng, ncu, Sp)[:, 1:S]); digits=1)
    elseif demand == :iid
        ξ = round.(dlo .+ (dhi - dlo) .* rand(rng, ncu, Sp)[:, 1:S]; digits=1)
    else
        # 지역 요인 수요 (2026-10-21): zero-sum 요인 용량 모형 (network_generator.jl generate_capacity_scenarios_factor_additive)
        # 과 같은 형태. ξ_js = clamp(c̄ + Σ_k F_jk z_ks, dlo, dhi), F_jk ~ U(−a, a), z_ks ~ Exp(1), c̄ = 범위 중앙.
        # 시장마다 요인 적재가 달라 시나리오별로 호황인 시장이 다름 (Goyal 의 support [dlo, dhi] 는 유지).
        # a 기본값 = 0.4 c̄ (zero-sum 의 a/c̄ = 4/10 과 같은 비율)
        cbar = (dlo + dhi) / 2; a = fac_a === nothing ? 0.4 * cbar : Float64(fac_a)
        F = a .* (2 .* rand(rng, ncu, nfac) .- 1)
        Z = -log.(rand(rng, nfac, Sp)[:, 1:S])              # Exp(1)
        ξ = round.(clamp.(cbar .+ F * Z, dlo, dhi); digits=1)
    end
    @assert nA * bA > maximum(sum(ξ; dims=1)) "RCR/상계 논증: A 총용량 > 최대 총수요 필요"

    isB = [i > nA for i in 1:nst]
    # y 인덱스: yR[i,j], yS[i,j]
    iyR(i, j) = (i - 1) * ncu + j
    iyS(i, j) = nst * ncu + (i - 1) * ncu + j
    ny = 2 * nst * ncu
    # 행: 수요 ncu, 예약 (pooled: nst, pair: nst·ncu), 용량 nst
    pair = reservation == :pair
    nres = pair ? nst * ncu : nst
    hidx(i, j) = pair ? (i - 1) * ncu + j : i          # 예약 행 / here-and-now 인덱스
    rdem(j) = j
    rres(i, j) = ncu + hidx(i, j)
    rcap(i) = ncu + nres + i
    m = ncu + nres + nst
    A = zeros(m, ny)
    for i in 1:nst, j in 1:ncu
        A[rdem(j), iyR(i, j)] = -1; A[rdem(j), iyS(i, j)] = -1
        A[rres(i, j), iyR(i, j)] = 1
        A[rcap(i), iyR(i, j)] = 1;  A[rcap(i), iyS(i, j)] = 1
    end
    c = zeros(ny); ell = zeros(ny)
    for i in 1:nst, j in 1:ncu
        c[iyR(i, j)] = -dist[i, j]
        c[iyS(i, j)] = -(dist[i, j] + p)
        if isB[i]
            ell[iyR(i, j)] = -v; ell[iyS(i, j)] = -v
        end
    end
    u = zeros(m, S); g = zeros(m, S)
    hrow = zeros(Int, m); hcoef = zeros(m); xrow = zeros(Int, m)
    for s in 1:S, j in 1:ncu
        u[rdem(j), s] = -ξ[j, s]
    end
    for i in 1:nst, j in (pair ? (1:ncu) : (1:1))
        hrow[rres(i, j)] = hidx(i, j); hcoef[rres(i, j)] = 1.0
    end
    for i in 1:nst
        if isB[i]
            xrow[rcap(i)] = i - nA
            g[rcap(i), :] .= bB
        else
            u[rcap(i), :] .= bA
        end
    end
    nx = nB
    if pair
        nh = nst * ncu
        W = zeros(nst, nh)
        for i in 1:nst, j in 1:ncu; W[i, hidx(i, j)] = 1.0; end
        qv = quota isa Real ? fill(Float64(quota), nst) : Float64.(quota)
        wvec = qv; c0 = fill(-f, nh); hU = [qv[i] for i in 1:nst for j in 1:ncu]
    else
        if pool_limit == :store
            qv = quota isa Real ? fill(Float64(quota), nst) : Float64.(quota)
            W = Matrix{Float64}(I, nst, nst); wvec = qv; c0 = fill(-f, nst); hU = copy(qv)
        else
            W = ones(1, nst); wvec = [wres]; c0 = fill(-f, nst); hU = fill(wres, nst)
        end
    end

    # ---- 상계 (html Step 2 + location 구조) ----
    cmax = maximum(dist)
    # θ^U 두 가지 (html Step 2). 거리 해상도 dist_res, 프리미엄 p 의 공통분모 D.
    #   :lemma2  — Cramer: θ^U = D‖ℓ‖₁ (일반 TU 논증, 매우 느슨: 기본 사례 1200)
    #   :circuit — Y 의 edge 방향은 TU 행렬의 circuit (성분 ±1). circuit 하나가 바꾸는 B 총판매량은 ≤ 1 단위라
    #              Δ(ℓᵀy) ≤ v, follower 비용 변화는 0 이 아니면 dist_res 의 배수라 ≥ dist_res.
    #              θ* = max(Δℓ / −Δc) ≤ v / dist_res (기본 사례 50; nz_theta_diag 로 50 이 실제로 달성됨을 확인)
    D = 1 / dist_res                 # 비용이 1/D 단위 정수배 (sgb128: D = 1)
    @assert isapprox(p * D, round(p * D); atol=1e-9) "p 는 dist_res 의 배수여야 함"
    θU = thetaU isa Real ? Float64(thetaU) :
         thetaU == :lemma2 ? D * norm(ell, 1) :
         thetaU == :circuit ? v * D : error("thetaU = 숫자 | :circuit | :lemma2")
    # x 행 (B 후보의 용량 행) dual 상한. A 점포 총용량 > 총수요라 모든 최적해에서 A 에 여유가 있고 A 의 용량 dual 은 0.
    #   → 수요 dual μ_j ≤ (A 에서 현장구매 비용) = θ(c_Aj + p)  (follower 자신은 θ = 1)
    #   → B 점포 i 의 용량 dual 을 최소로 고른 최적 dual 이 존재하고 (용량 우변 ≥ 0 이라 목적 불증가),
    #     그 값은 max_j (μ_j − 점포 i 의 구매비용)⁺ ≤ θ · max_j (c_Aj + p − c_ij)⁺
    #   bigm = :tight (기본) 은 이 점포별 상한, :loose 는 이전의 c^max + p 공통 상한 (리더는 +v).
    cA = [maximum(dist[a, j] for a in 1:nA) for j in 1:ncu]
    gapB = [maximum(max(cA[j] + p - dist[i, j], 0.0) for j in 1:ncu) for i in 1:nst]
    store_of_xrow = Dict(rcap(i) => i for i in 1:nst)
    # (분기 안에서 같은 이름의 지역 함수를 정의하면 Julia 가 뒤의 정의로 덮어쓰므로 익명 함수로 대입)
    bigm in (:tight, :loose) || error("bigm = :tight | :loose")
    piLU_fn = bigm == :tight ?
        (θ -> [xrow[k] > 0 ? θ * gapB[store_of_xrow[k]] : 0.0 for k in 1:m]) :
        (θ -> [xrow[k] > 0 ? θ * (cmax + p) + v : 0.0 for k in 1:m])
    piFU = bigm == :tight ? [xrow[k] > 0 ? gapB[store_of_xrow[k]] : 0.0 for k in 1:m] :
                            [xrow[k] > 0 ? cmax + p : 0.0 for k in 1:m]
    varpiU = [hrow[k] > 0 ? p : Inf for k in 1:m]               # 예약 dual ≤ p (현장구매로 대체 가능)

    meta = Dict{Symbol,Any}(:kind => :location, :coords => coords, :cities => cities, :coord => coord, :dist => dist, :xi => ξ,
        :nA => nA, :nB => nB, :ncu => ncu, :p => p, :f => f, :v => v, :wres => wres,
        :bA => bA, :bB => bB, :cmax => cmax, :D => D, :piLU_fn => piLU_fn,
        :iyR => iyR, :iyS => iyS, :reservation => reservation, :pool_limit => pool_limit, :nst => nst,
        :rdem => rdem, :rres => rres, :rcap => rcap, :hidx => hidx, :isB => isB, :gapB => gapB, :bigm => bigm)
    return NZData((coords == :sgb128 ? "location_sgb128" : coords == :sgb15 ? "location_sgb15_$(sgb15_dist)" : "location_n$(n_loc)_A$(nA)_B$(nB)") *
                  "_S$(S)_seed$(seed)" * (pair ? "_pair" : pool_limit == :store ? "_poolstore" : ""),
        A, c, ell, u, hrow, hcoef, xrow, g, W, wvec, c0, hU,
        nx, fill(true, nx), NB, fill(qB, nx),
        S, fill(1.0 / S, S), eps_hat, eps_tilde, beta,
        θU, piLU_fn(θU), piFU, lambdaU, varpiU, meta)
end

"""
    make_sgb15_instance(; S=10, seed=1, dist=:euclid, quota=300.0, kwargs...)

Yanıkoğlu–Kuhn (2018) §7 의 SGB15 예에 사전예약을 얹은 인스턴스 (2026-11-05, 원고 6.1 모형 가치 인스턴스 후보).
  15 개 도시 모두 고객이고 출점 가능. A 점포 = Saint Louis, San Jose (용량 3/4 Σμ), B 후보 = 나머지 13 곳 (용량 1/2 Σμ),
  출점 ≤ 3 (|𝒳| = 378), 출점비 500, 단위 수익 v = 5. 수요 ξ_i ~ U[μ_i/2, 3μ_i/2] 독립, S 개 시나리오, q̂ 균등.
  dist = :euclid (SGB128 좌표의 직선거리, Goyal 기본 사례와 같은 규칙) | :road (Table 7.1 도로 거리)
  예약은 점포별 풀 (pool_limit = :store, 한도 quota, L1~L6 과 같은 형태). p, f, eps_hat, eps_tilde, beta 등은 make_location_instance 로 넘긴다.
"""
function make_sgb15_instance(; S=10, seed=1, dist::Symbol=:euclid, quota=300.0, sgb15_set=nothing, kwargs...)
    μ = sgb15_mu((sgb15_set === nothing ? sgb15_kuhn() : sgb15_set).pop)
    return make_location_instance(; coords=:sgb15, sgb15_dist=dist, sgb15_set=sgb15_set, n_loc=30, nA=2, nB=13, NB=3, S=S, seed=seed,
        bA=0.75 * sum(μ), bB=0.5 * sum(μ), qB=500.0, v=5.0, reservation=:pooled, pool_limit=:store, quota=quota, kwargs...)
end


# =====================================================================
# 원고 max-flow interdiction (TrueDROData) → NZData  (zero-sum 교차검증용)
# =====================================================================
"""
    nz_from_true_dro(td; ell_equals_c=true, thetaU=0.0)

y = [arc flow (K); dummy t→s flow], 보존식은 부등식 두 개, 용량 행 y_k ≤ ξ_k + α_k − v ξ_k x_k.
ℓ = c = e_ts 이고 θ^U = 0 이면 원고 Ω (build_true_dro_subproblem) 와 같은 값을 줘야 한다.
"""
function nz_from_true_dro(td; thetaU=0.0)
    K, S, nv1 = td.num_arcs, td.S, td.nv1
    ny = K + 1
    N = hcat(td.Ny, td.Nts)
    A = vcat(N, -N, hcat(Matrix{Float64}(I, K, K), zeros(K)))
    m = size(A, 1)
    c = zeros(ny); c[end] = 1.0
    u = zeros(m, S); g = zeros(m, S)
    hrow = zeros(Int, m); hcoef = zeros(m); xrow = zeros(Int, m)
    for k in 1:K
        row = 2nv1 + k
        u[row, :] .= td.xi_bar[k, :]
        hrow[row] = k; hcoef[row] = 1.0
        xrow[row] = k
        g[row, :] .= -td.v[k, :] .* td.xi_bar[k, :]
    end
    piLU = [xrow[k] > 0 ? td.phi_hat_U : 0.0 for k in 1:m]
    piFU = [xrow[k] > 0 ? td.phi_tilde_U / td.lambda_U : 0.0 for k in 1:m]
    varpiU = [hrow[k] > 0 ? 1.0 : Inf for k in 1:m]
    return NZData("maxflow_K$(K)_S$(S)", A, c, copy(c), u, hrow, hcoef, xrow, g,
        ones(1, K), [td.w], zeros(K), fill(td.w, K),
        K, Vector{Bool}(td.interdictable_arcs[1:K]), td.gamma, zeros(K),
        S, td.q_hat, td.eps_hat, td.eps_tilde, td.beta === nothing ? 0.0 : td.beta,
        thetaU, piLU, piFU, td.lambda_U, varpiU, Dict{Symbol,Any}(:kind => :maxflow))
end
