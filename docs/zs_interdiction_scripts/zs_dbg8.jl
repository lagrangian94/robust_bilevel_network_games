# Debug 8: zsi7.jl's Gurobi fallback under the WLS license (env opened per cost, freed right after), HiGHS vs Gurobi on 3 ordinary costs.
ENV["ZI_STAGE"] = "none"
include("C:/Users/user/AppData/Local/Temp/claude/a31bffbb1639accd/0c3bef0c-6225-47f0-9ca2-86d66b8f1023/scratchpad/zsi7.jl")
cost0(k, d, truths) = (setx!(XS[k]); setbelief!(d); [pess(Z -> (cvar(Z, a), a))[1] for a in truths])
rngc = MersenneTwister(5)
for t in 1:3
    k = 1 + t; d = rand(rngc, Dirichlet(fill(1.0, S))); a = rand(rngc, Dirichlet(fill(1.0, S)))
    RESP[] = build_resp(); vh = cost0(k, d, [a])[1]
    RESP[] = build_resp(OPTG); vg = cost0(k, d, [a])[1]; RESP[] = build_resp(); GENV[] = nothing; GC.gc(); GC.gc()
    println("check $t: HiGHS $vh Gurobi $vg diff ", vh - vg)
end
