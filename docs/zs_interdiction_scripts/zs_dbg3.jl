# Debug 3: is the low Nominal value of some decisions (sioux_falls s42 72;73: ours 13.67, exact Benders picks 35;73 at 15.64) a tie-break artefact?  value with 11 starts vs many random starts, and the spread of flows.
ENV["ZI_STAGE"] = "none"
include("C:/Users/user/AppData/Local/Temp/claude/a31bffbb1639accd/0c3bef0c-6225-47f0-9ca2-86d66b8f1023/scratchpad/zsi3.jl")
for lab in split(ENV["DBG_X"], ",")
    x = XS[IDX[lab]]; println("x $lab arcs ", net.arcs[x[1]], " ", net.arcs[x[2]])
    setx!(x); setbelief!(q)
    v11, a, Z = pess(Z -> (cvar(Z, q), q)); println("  pess 11 starts ", v11, "  flows ", round.(Z; digits=3))
    rng = MersenneTwister(1); best = v11
    for t in 1:300
        ω = rand(rng, S) .^ 4; ω ./= sum(ω); cur = -Inf
        for _ in 1:8; Z = tie(ω); v = cvar(Z, q); v <= cur + 1e-9 && break; cur = v; ω = tailw(Z, q); end
        best = max(best, cur)
    end
    Zmax = [ (e = zeros(S); e[k] = 1.0; tie(e)[k]) for k in 1:S ]
    println("  best of 300 random starts ", best, "  per-scenario max flow over the optimal set ", round.(Zmax; digits=3), "  CVaR of that (upper bound) ", cvar(Zmax, q))
end
