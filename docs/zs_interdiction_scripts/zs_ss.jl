# source / sink arcs per network (rule of run_nig_coupled_scaling.jl make_ss_cut: not for grid5x5)
ENV["ZI_STAGE"] = "none"
include("C:/Users/user/AppData/Local/Temp/claude/a31bffbb1639accd/0c3bef0c-6225-47f0-9ca2-86d66b8f1023/scratchpad/zsi3.jl")
src = [i for i in 1:num_arcs if net.arcs[i][1] == "s"]; snk = [i for i in 1:num_arcs if net.arcs[i][2] == "t"]
println(NET, " source arcs ", src, " sink arcs ", snk, " interdictable ", length(INTD), " pairs ", length(XS))
