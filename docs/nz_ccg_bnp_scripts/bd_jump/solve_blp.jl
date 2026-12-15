# 진단: 서버 Benders 진단 v2 가 남긴 belief LP (지리 9 r 0.3, x̄={6:400;14:400}, 제자리 모형은 DUAL_INFEASIBLE) 를 새로 읽어 설정별로 푼다.
#   제자리 모형 설정 = FeasibilityTol 1e-9, OptimalityTol 1e-9, NumericFocus 2 (build_nz_omega 의 solver_params).
using JuMP, Gurobi, Printf
f = ARGS[1]
env = Gurobi.Env()
major, minor, tech = Ref{Cint}(), Ref{Cint}(), Ref{Cint}(); Gurobi.GRBversion(major, minor, tech)
@printf("Gurobi %d.%d.%d, Julia %s, CPU %s\n", major[], minor[], tech[], VERSION, Sys.cpu_info()[1].model)
cases = [("기본", Pair{String,Any}[]),
         ("tol 1e-9·NF 2 (제자리와 같음)", Pair{String,Any}["FeasibilityTol" => 1e-9, "OptimalityTol" => 1e-9, "NumericFocus" => 2]),
         ("tol 1e-9·NF 2·primal", Pair{String,Any}["FeasibilityTol" => 1e-9, "OptimalityTol" => 1e-9, "NumericFocus" => 2, "Method" => 0]),
         ("tol 1e-9·NF 2·dual", Pair{String,Any}["FeasibilityTol" => 1e-9, "OptimalityTol" => 1e-9, "NumericFocus" => 2, "Method" => 1]),
         ("tol 1e-9·NF 2·barrier", Pair{String,Any}["FeasibilityTol" => 1e-9, "OptimalityTol" => 1e-9, "NumericFocus" => 2, "Method" => 2]),
         ("tol 1e-9·NF 2·Presolve 0", Pair{String,Any}["FeasibilityTol" => 1e-9, "OptimalityTol" => 1e-9, "NumericFocus" => 2, "Presolve" => 0]),
         ("tol 1e-9·NF 2·Threads 1", Pair{String,Any}["FeasibilityTol" => 1e-9, "OptimalityTol" => 1e-9, "NumericFocus" => 2, "Threads" => 1])]
m0 = read_from_file(f)
@printf("변수 %d, 제약 %d\n", num_variables(m0), num_constraints(m0; count_variable_in_set_constraints=false))
for (nm, kv) in cases
    m = read_from_file(f); set_optimizer(m, () -> Gurobi.Optimizer(env)); set_silent(m)
    for (a, b) in kv; set_optimizer_attribute(m, a, b); end
    optimize!(m); st = termination_status(m)
    @printf("  %-34s %-18s 값 %s  %.2f s\n", nm, st, st == MOI.OPTIMAL ? @sprintf("%.6f", objective_value(m)) : "-", solve_time(m))
end
