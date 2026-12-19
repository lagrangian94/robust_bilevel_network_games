# zsK.jl (2026-12-19, 원고 experiment_todo_2026-12-19.md 의 E1 "누가 진짜 분포를 더 잘 아는가", 사용자 "나머지 실험도 돌려봐") = zsW.jl 1~173 줄 + 이 본문.
#   이미 구한 결정 (ZS_CFG 의 sel csv, ZS_MODELS) 을 새 test pair 에서 평가만 한다. 결정은 다시 풀지 않는다.
#   진짜 분포 π ~ Dir(α₀ 1) (zsW 의 draw_dir, ζ = 0), α₀ ∈ ZK_A0. 리더의 p̂ 오차는 표본 약 10α₀ 개의 경험분포 오차와 비슷하다.
#   follower belief p̃ = π 에서 뽑은 n_F 개 표본의 경험분포 (Multinomial(n_F, π) / n_F), n_F ∈ ZK_NF. 양 끝 p̃ = p̂ ("hat") 와 p̃ = π ("true").
#   같은 (α₀, m) 에서는 모든 belief 가 같은 π 를 쓴다 (κ 사이 비교의 분산을 줄이려고). κ = n_F / (10α₀).
#   리더 비용 = 점포비 + CVaR_π[φ(x, h(x, p̃))] (zsW 의 세계 U 와 같은 평가, 점포비는 모으는 쪽에서 더함).
#   출력 geo/<ZS_OUT>/keval_g_s.csv (seed, a0, bel, m, x, J), kdraw_g_s.csv (seed, a0, bel, m, tv_pi_q, tv_b_pi, tv_b_q).
const A0S = parse.(Float64, split(E("ZK_A0", "0.3,1,3,10,30"), ",")); const NFK = parse.(Int, split(E("ZK_NF", "3,10,30,100,300,1000"), ","))
const BEL = vcat(["hat"], string.(NFK), ["true"])
ioe = open(SPD * "geo/$(OUT)/keval_g$(G)_s$(SS).csv", "w"); iod = open(SPD * "geo/$(OUT)/kdraw_g$(G)_s$(SS).csv", "w")
println(ioe, "seed,a0,bel,m,x,J"); println(iod, "seed,a0,bel,m,tv_pi_q,tv_b_pi,tv_b_q")
for (ia, a0) in enumerate(A0S)
    rng = MersenneTwister(hash((SEEDB, gi, SS, ia)))
    for m in 1:MZ
        π = draw_dir(rng, a0, 0.0)
        for b in BEL
            p̃ = b == "hat" ? copy(qs) : b == "true" ? copy(π) : (n = parse(Int, b); rand(rng, Multinomial(n, π)) ./ n)
            (all(isfinite, p̃) && abs(sum(p̃) - 1) < 1e-9 && minimum(p̃) >= 0) || error("belief 가 확률 벡터가 아님: a0 $a0 bel $b m $m")
            @printf(iod, "%d,%s,%s,%d,%.4f,%.4f,%.4f\n", SS, string(a0), b, m, tv(π, qs), tv(p̃, π), tv(p̃, qs))
            setps!(p̃)
            for i in EV; println(ioe, join([string(SS), string(a0), b, string(m), LAB[i], @sprintf("%.4f", cvar(Zof(i, solves(xfrac(ALLD[i]...))), π))], ",")); end
        end
    end
    flush(ioe); flush(iod); @printf("  α₀ %g done %.0f s (cache %d)\n", a0, time() - t0, length(ZC)); flush(stdout)
end
close(ioe); close(iod)
# 점포 비용용 결정표 (zsW 의 dec csv 와 같은 형식, Vq 없이)
open(SPD * "geo/$(OUT)/dec_g$(G)_s$(SS).csv", "w") do io
    println(io, "seed,scen,q0,c,who,x,cap")
    for k in 1:NK, w in MODELS; haskey(DEC, (k, w)) || continue; i = DEC[(k, w)]; println(io, join([string(SS), string(k), string(SCEN[k][1]), string(SCEN[k][2]), w, LAB[i], @sprintf("%.0f", CAP[i])], ",")); end
end
@printf("ZK_DONE g%s seed %d: %.0f s\n", G, SS, time() - t0)
