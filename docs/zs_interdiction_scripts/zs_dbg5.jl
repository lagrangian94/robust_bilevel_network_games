# Debug 5: failures that survive the fresh-solver retry of zsi4.jl (grid5x5 s1 main2, cell after gamma 0.1 zeta 1).  On failure: (a) rebuild both response models and retry, (b) loosen the optimality row.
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
nf = 0
for m in 1:100
    p = draw_dir(rng, γ, ζ); p2 = draw_dir(rng, γ, ζ)
    for k in EV, (lab, d) in (("p", p), ("q", q), ("mix0.75", 0.75 .* p .+ 0.25 .* p2), ("mix0.5", 0.5 .* p .+ 0.5 .* p2), ("mix0.25", 0.25 .* p .+ 0.75 .* p2), ("p2", p2))
        try
            setx!(XS[k]); setbelief!(d); pess(Z -> (cvar(Z, p), p))
        catch e
            global nf += 1
            println("FAIL m $m x $(LAB[k]) belief $lab: ", sprint(showerror, e), " retries so far ", NRETRY[]); println("  d = ", d)
            sx, sb, ti = build_resp()
            ok = try; sx(XS[k]); sb(d); for st in 1:NST; ω = st == 1 ? fill(1 / S, S) : (e = zeros(S); e[st-1] = 1.0; e); ti(ω); end; true; catch e2; println("  rebuilt: ", sprint(showerror, e2)); false; end
            println("  rebuilt models: ", ok ? "all starts solve" : "still fails")
            nf >= 3 && exit(0)
        end
    end
end
println("done, failures $nf, retries ", NRETRY[])
