#= bdecomp_test.jl — 임시 진단 (2026-12-18, 사용자 "H 말고 b 도 분기해서 시나리오 서브프라블럼을 분해해서 풀게").
   덤프한 노드 LP R(K) 와, 시나리오별로 완전히 쪼갠 상한 D 를 비교한다. 저장소 코드는 쓰지 않음 (lp_struct.jl 의 LP 읽기만).

   D (분해 상한): 전역 열 (α, κ, ρ⁰, 이름 없는 Zκ 등) 을 시나리오마다 복사하고, 두 시나리오 이상에 걸친 행 (Σ_s 확률 = 1, TV, Σ_s Z_is = α_i,
     follower 1 단계 정상성 Fh·Flam·Fpsi 등) 을 지운다. 전역 열만 든 행은 블록마다 복제, 전역 열의 목적 계수는 S 로 나눠 복사본에.
     → 블록 S 개의 독립 LP. 원래 해를 복사하면 실행 가능하므로 R(K) 의 완화 (최대화라 D ≥ R(K)).
   b 분기의 최선: b (BFAM 의 확률 열) 를 R(K) 의 최적값 b̂ 에 고정한 D. b 상자를 점까지 좁혀도 남는 간격 = b 분기로 되찾을 수 없는 몫.
   h 까지 고정: α 도 R(K) 의 최적값에 고정한 D (둘 다 점이어도 남는 간격 = 정상성 등 다른 결합의 몫).
   사용: julia bdecomp_test.jl <덤프 폴더> <S> [BFAM=a,r,d,e,cpl]
=#
ENV["LS_NOMAIN"] = "1"; include(joinpath(@__DIR__, "lp_struct.jl"))
const BFAM = Set(split(get(ENV, "BFAM", "a,r,d,e,cpl"), ","))

function solvelp(nc, obj, lb, ub, rows, msense; want_x=false)
    p = Ref{Ptr{Cvoid}}(); C.GRBnewmodel(E0, p, "v", 0, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL); M = p[]; prm!(M)
    C.GRBsetintattr(M, "ModelSense", msense)
    C.GRBaddvars(M, nc, 0, C_NULL, C_NULL, C_NULL, obj, lb, ub, C_NULL, C_NULL)
    beg = Cint[]; ind = Cint[]; val = Float64[]
    for (e, _, _) in rows; push!(beg, length(ind)); for (k, a) in e; push!(ind, k - 1); push!(val, a); end; end
    C.GRBaddconstrs(M, length(rows), length(ind), beg, ind, val, Cchar[r[2] for r in rows], [r[3] for r in rows], C_NULL); C.GRBupdatemodel(M)
    s, z, t = solve!(M)
    it = getd(M, "IterCount")
    x = (want_x && s == "OPT") ? darr(M, "X", nc) : Float64[]
    C.GRBfreemodel(M)
    return s, z, t, it, x
end

"블록 S 개로 쪼갠 상한. 반환 (상태들, 값 합, 시간 합, 시간 최대, 블록 크기 평균, 지운 행 수)"
function decomp(L, lab, rs, S; lb=L.lb, ub=L.ub)
    glob = [j for j in 1:L.nc if lab[j] == 0]
    rowsof = [Int[] for _ in 1:S]; grows = Int[]; ndrop = 0
    for i in 1:L.nr
        n = length(rs[i])
        n == 1 ? push!(rowsof[first(rs[i])], i) : n == 0 ? push!(grows, i) : (ndrop += 1)
    end
    colsof = [Int[] for _ in 1:S]; for j in 1:L.nc; lab[j] > 0 && push!(colsof[lab[j]], j); end
    zsum = 0.0; tsum = 0.0; tmax = 0.0; stats = Dict{String,Int}(); nrs = 0; ncs = 0
    for s in 1:S
        cols = vcat(colsof[s], glob); id = Dict(j => k for (k, j) in enumerate(cols))
        obj = [lab[j] == 0 ? L.obj[j] / S : L.obj[j] for j in cols]
        rows = [([(id[j], a) for (j, a) in L.rows[i]], L.sense[i], L.rhs[i]) for i in vcat(rowsof[s], grows)]
        st_, z, t, _, _ = solvelp(length(cols), obj, lb[cols], ub[cols], rows, L.msense)
        stats[st_] = get(stats, st_, 0) + 1; zsum += z; tsum += t; tmax = max(tmax, t); nrs += length(rows); ncs += length(cols)
    end
    return stats, zsum, tsum, tmax, (nrs ÷ S, ncs ÷ S), ndrop
end

dir = ARGS[1]; S = parse(Int, ARGS[2])
files = sort(filter(f -> endswith(f, ".mps") && startswith(f, "ok_"), readdir(dir)); by=f -> parse(Int, f[4:end-4]))
fams = Dict{String,Int}()
for f in files
    L = readlp(joinpath(dir, f))
    isα = [!anon(n) && family(n) == "α" for n in L.cn]
    αw = [L.ub[j] - L.lb[j] for j in 1:L.nc if isα[j]]
    if isempty(αw) || maximum(αw) <= 1e-9
        @printf("\n#### %s: α 열 없음 또는 고정 (고정-α 평가 LP 로 보고 건너뜀), %d × %d\n", f, L.nr, L.nc); continue
    end
    if isempty(fams)
        for n in L.cn; anon(n) || (fams[family(n)] = get(fams, family(n), 0) + 1); end
        println("열 묶음: ", join(sort(["$k $(v)" for (k, v) in fams]), ", "))
        println("b 로 고정할 묶음 (BFAM): ", join(sort([k for k in keys(fams) if k in BFAM]), ", "), "   (없는 이름: ", join(sort([k for k in BFAM if !haskey(fams, k)]), ", "), ")")
    end
    lab, rs, nun = scen_labels(L)
    @printf("\n#### %s  %d × %d, α 상자 폭 %s, 전역 열 %d (이름 없는 것 중 전역 %d)\n", f, L.nr, L.nc,
            join([@sprintf("%.0f", w) for w in αw], ","), count(==(0), lab), nun)
    rowsR = [(L.rows[i], L.sense[i], L.rhs[i]) for i in 1:L.nr]
    sR, zR, tR, itR, xR = solvelp(L.nc, L.obj, L.lb, L.ub, rowsR, L.msense; want_x=true)
    @printf("  R(K) 노드 LP (cold)          %s z=%12.4f  %.2f s, 반복 %.0f\n", sR, zR, tR, itR); flush(stdout)
    sR == "OPT" || continue
    isb = [!anon(n) && family(n) in BFAM for n in L.cn]
    for (lbl, fixb, fixh) in (("D 분해 (b·h 상자 그대로)", false, false), ("D 분해, b = b̂ 고정", true, false), ("D 분해, b·h = R(K) 해 고정", true, true))
        lb = copy(L.lb); ub = copy(L.ub)
        for j in 1:L.nc
            if (fixb && isb[j]) || (fixh && isα[j])
                v = clamp(xR[j], L.lb[j], L.ub[j]); lb[j] = v; ub[j] = v
            end
        end
        stats, z, ts, tm, (br, bc), nd = decomp(L, lab, rs, S; lb=lb, ub=ub)
        rel = isfinite(z) ? 100 * (z - zR) / max(1.0, abs(zR)) : Inf
        @printf("  %-28s %s z=%12.4f (R(K) 대비 %+.1f%%)  블록 %d개 평균 %d × %d, 지운 행 %d, 시간 합 %.2f s (최대 %.3f s)\n",
                lbl, join(["$k $v" for (k, v) in stats], "·"), z, rel, S, br, bc, nd, ts, tm); flush(stdout)
    end
end
