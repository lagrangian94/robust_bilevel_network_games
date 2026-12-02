import io
s = io.open("zsi9.jl", encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:90]); s = s.replace(a, b)
rep("# zsi9.jl (2026-12-02, ledger entry 5)",
    "# zsi10.jl (2026-12-02, ledger entry 5, speed-up) = zsi9.jl + evaluation reuse: ZI_REUSE=<tag> reads eval_<net>_s<seed>.csv of that config (same draws, seed 9595)\n"
    "#   and, for a decision found there, takes JK, JD, JU1.0, JU0.75, JU0.0 from it and computes only the other rho; other decisions as before.  The decision stage is unchanged.\n"
    "# zsi9.jl (2026-12-02, ledger entry 5)")
rep('    SELR = [split(l, ",") for l in readlines(OUT * "sel_$(NET)_s$(SEED).csv")[2:end]]',
    '    REU = Dict{Tuple{String,String,Int,String},Vector{Float64}}(); RU = E("ZI_REUSE", ""); NREU = Ref(0)     # zsi10.jl: (gamma, zeta, m, x) -> JK, JD, JU1.0, JU0.75, JU0.0\n'
    '    if RU != "" && isfile(SPO * RU * "/eval_$(NET)_s$(SEED).csv")\n'
    '        LR = readlines(SPO * RU * "/eval_$(NET)_s$(SEED).csv"); hr = split(LR[1], ","); ci = [findfirst(==(c), hr) for c in ("JK", "JD", "JU1.0", "JU0.75", "JU0.0")]\n'
    '        any(isnothing, ci) && error("reuse file lacks a column: $(LR[1])")\n'
    '        for l in LR[2:end]; f = split(l, ","); REU[(String(f[2]), String(f[3]), parse(Int, f[4]), String(f[5]))] = [parse(Float64, f[i]) for i in ci]; end\n'
    '    end\n'
    '    SELR = [split(l, ",") for l in readlines(OUT * "sel_$(NET)_s$(SEED).csv")[2:end]]')
rep('''            for k in EV
                jk, j1 = cost(k, p, [q, p])                                   # belief p: truth q̂ (world K) and truth p (rho = 1)
                JU = [ρ == 1 ? j1 : cost(k, ρ .* p .+ (1 - ρ) .* p2, [p])[1] for ρ in RHOS]
                jd = cost(k, q, [p])[1]                                      # belief q̂, truth p (the truth alone is off; zsi2.jl)
''', '''            for k in EV
                ky = (string(γ), string(ζ), m, LAB[k])
                if haskey(REU, ky)                                           # zsi10.jl: stored in the reuse config (same draw), only the missing rho
                    jk, jd, j1, j75, j0 = REU[ky]; NREU[] += 1
                    JU = [ρ == 1 ? j1 : ρ == 0.75 ? j75 : ρ == 0 ? j0 : cost(k, ρ .* p .+ (1 - ρ) .* p2, [p])[1] for ρ in RHOS]
                else
                jk, j1 = cost(k, p, [q, p])                                   # belief p: truth q̂ (world K) and truth p (rho = 1)
                JU = [ρ == 1 ? j1 : cost(k, ρ .* p .+ (1 - ρ) .* p2, [p])[1] for ρ in RHOS]
                jd = cost(k, q, [p])[1]                                      # belief q̂, truth p (the truth alone is off; zsi2.jl)
                end
''')
rep('Gurobi costs %d', 'Gurobi costs %d, reused rows %d')
rep('NREBUILD[], NGRB[])', 'NREBUILD[], NGRB[], NREU[])')
io.open("zsi10.jl", "w", encoding="utf-8", newline="\n").write(s)
print("zsi10 ok")
