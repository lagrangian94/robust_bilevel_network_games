# Debug 2: the failing point of zs_dbg.jl (sioux_falls s42, x 72;73, belief below); try remedies on a fresh tie-break model.
ENV["ZI_STAGE"] = "none"
include("C:/Users/user/AppData/Local/Temp/claude/a31bffbb1639accd/0c3bef0c-6225-47f0-9ca2-86d66b8f1023/scratchpad/zsi2.jl")
d = [2.1228968275791498e-7, 0.21073009410814986, 0.4944348485452027, 5.00199355726052e-5, 3.883007795255014e-5, 0.2837215877294159, 0.0002875349784703982, 8.163533440047938e-10, 0.008859061412444889, 0.0018778101067550373]
x = XS[IDX["72;73"]]
setx!(x); setbelief!(d)
for st in 1:NST
    ω = st == 1 ? fill(1 / S, S) : (e = zeros(S); e[st-1] = 1.0; e)
    try; tie(ω); println("start $st ok"); catch e; println("start $st FAIL"); end
end
# own models with options
function trial(name, opts; dz=0.0, tolrel=1e-7)
    m = Model(OPT); for (k, v) in opts; set_attribute(m, k, v); end
    @variable(m, h[1:num_arcs] >= 0); @variable(m, y[1:na, 1:S] >= 0); @constraint(m, sum(h) <= wbud)
    for k in 1:S; @constraint(m, net.N * y[:, k] .== 0.0); end
    for a in 1:num_arcs, k in 1:S; @constraint(m, y[a, k] - h[a] <= caps[a, k] * (1.0 - (a in x ? vmat[a, k] : 0.0))); end
    dd = [v < dz ? 0.0 : v for v in d]
    @objective(m, Max, sum(dd[k] * y[dummy, k] for k in 1:S)); optimize!(m); s1 = termination_status(m); s1 == MOI.OPTIMAL || (println(name, " first LP ", s1); return); vv = objective_value(m)
    @constraint(m, sum(dd[k] * y[dummy, k] for k in 1:S) >= vv - tolrel * max(1.0, abs(vv)))
    res = String[]
    for st in 1:NST
        ω = st == 1 ? fill(1 / S, S) : (e = zeros(S); e[st-1] = 1.0; e)
        @objective(m, Max, sum((ω[k] + 1e-3 / S) * y[dummy, k] for k in 1:S)); optimize!(m); push!(res, string(termination_status(m))[1:3])
    end
    println(rpad(name, 28), s1, " vv ", vv, "  ", join(res, " "))
end
trial("default", [])
trial("presolve off", ["presolve" => "off"])
trial("ipm", ["solver" => "ipm"])
trial("zero d<1e-6", []; dz=1e-6)
trial("tol 1e-6", []; tolrel=1e-6)
trial("pdlp?no, simplex strategy 4", ["simplex_strategy" => 4])
