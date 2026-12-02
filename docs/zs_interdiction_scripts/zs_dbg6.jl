# Debug 6: exact pessimistic value at belief = truth = q̂ (uniform): CVaR_0.4 weights have vertices = 6 scenarios at 1/6 (C(10,6) = 210); max over the vertices of the tie-break LP.
ENV["ZI_STAGE"] = "none"
include("C:/Users/user/AppData/Local/Temp/claude/a31bffbb1639accd/0c3bef0c-6225-47f0-9ca2-86d66b8f1023/scratchpad/zsi5.jl")
subsets6() = [findall(b -> (m >> (b - 1)) & 1 == 1, 1:S) for m in 0:(2^S - 1) if count_ones(m) == 6]
for lab in split(ENV["DBG_X"], ",")
    x = XS[IDX[lab]]; setx!(x); setbelief!(q)
    v11 = pess(Z -> (cvar(Z, q), q))[1]; best = -Inf
    for T in subsets6(); ω = zeros(S); ω[T] .= 1 / 6; Z = tie(ω); best = max(best, cvar(Z, q)); end
    println("x $lab  alternation $v11  exact over 210 vertices $best")
end
