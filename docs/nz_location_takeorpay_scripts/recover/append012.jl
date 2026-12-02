
"θᵁ (도시 조합 사본): 정확한 회로 값. 경로 열거가 한도를 넘으면 v / 거리 해상도 (10 마일, make_sgb15_fac 고정) — nz_data.jl 설명대로 정확값 이상이라 유효한 상계 (SGB15 는 둘이 같음 0.5)"
function geo_theta(nd; maxpaths=10^7)
    try
        return nz_theta_circuit_exact(nd; maxpaths=maxpaths)[1]
    catch e
        occursin("maxpaths", sprint(showerror, e)) || rethrow()
        θ = nd.meta[:v] / 10.0
        println("    θᵁ 회로 열거가 경로 한도를 넘어 v/해상도 = $θ 를 씀"); flush(stdout)
        return θ
    end
end
