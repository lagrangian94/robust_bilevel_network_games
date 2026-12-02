# Debug 7: the failing case of sioux_falls s4 (main2, cell gamma 0.1 zeta 1.0) with zsi6.jl's cost (HiGHS, rebuild, then Gurobi); also checks HiGHS vs Gurobi on a few ordinary costs.
ENV["ZI_STAGE"] = "none"
include("C:/Users/user/AppData/Local/Temp/claude/a31bffbb1639accd/0c3bef0c-6225-47f0-9ca2-86d66b8f1023/scratchpad/zsi6.jl")
SELR = [split(l, ",") for l in readlines(OUT * "sel_$(NET)_s$(SEED).csv")[2:end]]; EV = sort(unique([IDX[String(f[2])] for f in SELR]))
cost0(k, d, truths) = (setx!(XS[k]); setbelief!(d); [pess(Z -> (cvar(Z, a), a))[1] for a in truths])
# same check against Gurobi on ordinary beliefs
rngc = MersenneTwister(5)
for t in 1:5
    k = EV[1 + (t % length(EV))]; d = rand(rngc, Dirichlet(fill(1.0, S))); a = rand(rngc, Dirichlet(fill(1.0, S)))
    RESP[] = build_resp(); vh = cost0(k, d, [a])[1]; RESP[] = build_resp(OPTG); vg = cost0(k, d, [a])[1]; RESP[] = build_resp()
    println("check $t: HiGHS $vh Gurobi $vg diff ", vh - vg)
end
gi = findfirst(==(NET), NETS); γ = parse(Float64, ENV["DBG_G"]); ζ = parse(Float64, ENV["DBG_Z"]); ig = findfirst(==(γ), [0.1, 0.3, 0.5, 1, 3, 10]); iz = findfirst(==(ζ), [0, 0.5, 1, 2, 5])
rng = MersenneTwister(hash((9595, gi, SEED, ig, iz)))
function draw_dir(rng, γ, ζ)
    for _ in 1:1000
        α = max.(γ .* (1.0 .+ ζ .* randn(rng, S)), 0.01); p = rand(rng, Dirichlet(α))
        (all(isfinite, p) && abs(sum(p) - 1) < 1e-9 && minimum(p) >= 0) && return p ./ sum(p)
    end
end
nf = 0
for m in 1:100
    p = draw_dir(rng, γ, ζ); p2 = draw_dir(rng, γ, ζ)
    for k in EV, d in (p, q, 0.75 .* p .+ 0.25 .* p2, 0.5 .* p .+ 0.5 .* p2, 0.25 .* p .+ 0.75 .* p2, p2)
        try; cost0(k, d, [p]); catch e; global nf += 1
            RESP[] = build_resp(); v1 = try; cost0(k, d, [p])[1]; catch; NaN; end
            RESP[] = build_resp(OPTG); vg = cost0(k, d, [p])[1]; RESP[] = build_resp()
            println("FAIL m $m x $(LAB[k]): rebuilt HiGHS $v1, Gurobi $vg, min d ", minimum(d)); nf >= 4 && exit(0)
        end
    end
end
println("done, failures $nf")
