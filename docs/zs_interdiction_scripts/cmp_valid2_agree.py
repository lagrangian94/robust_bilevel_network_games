# same-decision pairs only: worst |ours - LB| / LB (%), from cmp_valid.py's R
import runpy, sys, io, contextlib
sys.argv = ["cmp_valid.py", "valid2"]
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path("cmp_valid.py")
for k, L in g["R"].items():
    A = [r for r in L if r["same"]]
    w = min(A, key=lambda r: r["dLB"])
    print(k, len(A), "worst ours-LB %.4f%%" % w["dLB"], w["net"], w["s"], "max ours-UB %.4f%%" % max(r["dUB"] for r in A), "n below LB by >0.01%:", sum(r["dLB"] < -0.01 for r in A))
print("same decision, ours below exact LB by more than 0.01%:")
for k, L in g["R"].items():
    for r in L:
        if r["same"] and r["dLB"] < -0.01: print("  ", k, r["net"], r["s"], r["ox"], "ours %.6f LB %.6f UB %.6f %s  ours-LB %.3f%%" % (r["v"], r["LB"], r["UB"], r["st"], r["dLB"]))
