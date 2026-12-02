import io
s = io.open("zsi8.jl", encoding="utf-8").read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a[:80]); s = s.replace(a, b)
rep("# zsi8.jl (2026-12-02, ledger entry 4)",
    "# zsi9.jl (2026-12-02, ledger entry 5) = zsi8.jl + deterministic tie rule: among decisions whose model value is within tau = 1e-6 max(1, |v|) of the best, the lowest expected flow\n"
    "#   under q̂ (M0 = mean of the scenario flows at the follower's pessimistic response at belief q̂), then the smallest label.  Applied to N, D (enumeration) and to the screening and\n"
    "#   selection of B, C (a decision that can still tie is searched until it exceeds the best by tau if its key is smaller).  vn and sel files get a column M0.\n"
    "# zsi8.jl (2026-12-02, ledger entry 4)")
rep("    V0 = fill(Inf, nx); VD = Dict", "    V0 = fill(Inf, nx); M0 = fill(Inf, nx); VD = Dict")
rep("        setx!(XS[k]); setbelief!(q); V0[k] = pess(wN)[1]\n",
    "        setx!(XS[k]); setbelief!(q); v0, _, z0 = pess(wN); V0[k] = v0; M0[k] = sum(q .* z0)   # zsi9.jl: M0 = expected flow under q̂ (tie key)\n")
rep('println(io, "x,V0," * join(["VD$(r)" for r in RADII], ",") * "," * join(["LB_$(m[1])" for m in MODS if m[2] == :C], ","))',
    'println(io, "x,V0," * join(["VD$(r)" for r in RADII], ",") * "," * join(["LB_$(m[1])" for m in MODS if m[2] == :C], ",") * ",M0")')
rep('join([@sprintf("%.6f", LBC[m[1]][k]) for m in MODS if m[2] == :C], ",")); end',
    'join([@sprintf("%.6f", LBC[m[1]][k]) for m in MODS if m[2] == :C], ","), ",", @sprintf("%.6f", M0[k])); end')
rep("    best(v) = sortperm(collect(zip(v[1:nuse], LAB[1:nuse])))[1]\n",
    "    # zsi9.jl: tie rule (value within tau, then M0 within tau, then label)\n"
    "    τ(v) = 1e-6 * max(1.0, abs(v))\n"
    "    keyless(k, p) = M0[k] < M0[p] - τ(M0[p]) || (abs(M0[k] - M0[p]) <= τ(M0[p]) && LAB[k] < LAB[p])\n"
    "    better(v, k, thr, p) = v < thr - τ(thr) || (abs(v - thr) <= τ(thr) && keyless(k, p))\n"
    "    function best(v)\n"
    "        p = 0; for k in 1:nuse; (p == 0 || better(v[k], k, v[p], p)) && (p = k); end\n"
    "        nt = count(k -> abs(v[k] - v[p]) <= τ(v[p]), 1:nuse); nt > 1 && @printf(\"TIE %d decisions within tau, picked %s (M0 %.6f)\n\", nt, LAB[p], M0[p]); return p\n"
    "    end\n")
rep("            for (k, v) in known; (pick == 0 || (v, LAB[k]) < (thr, LAB[pick])) && (thr = v; pick = k); end   # deep-validated values first\n",
    "            for (k, v) in known; (pick == 0 || better(v, k, thr, pick)) && (thr = v; pick = k); end   # deep-validated values first (zsi9.jl: tie rule)\n")
rep("                LB[k] >= thr - 1e-9 && break\n                haskey(known, k) && continue\n                setx!(XS[k]); val = mkval(kind, r, dl); vc, bd, fin = search(val, r, PTS, thr); nev += 1\n",
    "                pick != 0 && LB[k] > thr + τ(thr) && break\n                haskey(known, k) && continue\n"
    "                pick != 0 && LB[k] >= thr - τ(thr) && !keyless(k, pick) && continue                 # zsi9.jl: can at best tie and lose\n"
    "                cut = pick == 0 ? Inf : (keyless(k, pick) ? thr + τ(thr) : thr - τ(thr))\n"
    "                setx!(XS[k]); val = mkval(kind, r, dl); vc, bd, fin = search(val, r, PTS, cut); nev += 1\n")
rep("                    vc, bd = improve(val, r, vc, bd, thr); nfin += 1\n                    (pick == 0 || (vc, LAB[k]) < (thr, LAB[pick])) && (thr = vc; pick = k; bdp = bd)\n",
    "                    vc, bd = improve(val, r, vc, bd, cut); nfin += 1\n                    (pick == 0 || better(vc, k, thr, pick)) && (thr = vc; pick = k; bdp = bd)\n")
rep('open(OUT * "sel_$(NET)_s$(SEED).csv", "w") do io; println(io, "model,x,value,V0"); for (lab, k, v) in SEL; println(io, lab, ",", LAB[k], ",", @sprintf("%.6f", v), ",", @sprintf("%.6f", V0[k])); end; end',
    'open(OUT * "sel_$(NET)_s$(SEED).csv", "w") do io; println(io, "model,x,value,V0,M0"); for (lab, k, v) in SEL; println(io, lab, ",", LAB[k], ",", @sprintf("%.6f", v), ",", @sprintf("%.6f", V0[k]), ",", @sprintf("%.6f", M0[k])); end; end')
io.open("zsi9.jl", "w", encoding="utf-8", newline="\n").write(s)
print("ok")
