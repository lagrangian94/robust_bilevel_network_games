# Debug: reproduce the "tie-break LP: OTHER_ERROR" of the evaluation (grid5x5 s42, first cell gamma 0.1 zeta 0).  Loads zsi2.jl with ZI_STAGE=none.
ENV["ZI_STAGE"] = "none"
include("C:/Users/user/AppData/Local/Temp/claude/a31bffbb1639accd/0c3bef0c-6225-47f0-9ca2-86d66b8f1023/scratchpad/zsi4.jl")
SELR = [split(l, ",") for l in readlines(OUT * "sel_$(NET)_s$(SEED).csv")[2:end]]; EV = sort(unique([IDX[String(f[2])] for f in SELR]))
gi = findfirst(==(NET), NETS); γ = parse(Float64, ENV["DBG_G"]); ζ = parse(Float64, ENV["DBG_Z"]); ig = findfirst(==(γ), [0.1, 0.3, 0.5, 1, 3, 10]); iz = findfirst(==(ζ), [0, 0.5, 1, 2, 5])
rng = MersenneTwister(hash((9595, gi, SEED, ig, iz)))
function draw_dir(rng, γ, ζ)
    for _ in 1:1000
        α = max.(γ .* (1.0 .+ ζ .* randn(rng, S)), 0.01); p = rand(rng, Dirichlet(α))
        (all(isfinite, p) && abs(sum(p) - 1) < 1e-9 && minimum(p) >= 0) && return p ./ sum(p)
    end
end
for m in 1:100
    p = draw_dir(rng, γ, ζ); p2 = draw_dir(rng, γ, ζ)
    for k in EV, (lab, d) in (("p", p), ("mix0.5", 0.5 .* p .+ 0.5 .* p2), ("p2", p2))
        try
            setx!(XS[k]); setbelief!(d); pess(Z -> (cvar(Z, q), q))
        catch e
            println("FAIL m $m x $(LAB[k]) belief $lab: ", sprint(showerror, e))
            println("  d = ", d); println("  min d = ", minimum(d), "  #d<1e-9 = ", count(<(1e-9), d))
            exit(0)
        end
    end
end
println("no failure, retries ", NRETRY[])
