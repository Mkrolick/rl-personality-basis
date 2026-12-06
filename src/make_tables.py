"""Write report/pb_h3table.tex from results/analysis_safety/analysis.json and results/basis_safety/basis.json."""
import json
import sys
from pathlib import Path

A = json.load(open(sys.argv[1]))          # analysis_safety/analysis.json
B = json.load(open(sys.argv[2]))          # basis_safety/basis.json
out = Path(sys.argv[3])

rows = [("solved_P", "Solved (P) mixture, seed 0"), ("solved_P_seed1", "Solved (P) mixture, seed 1"),
        ("closed_loop", "Closed-loop correction"), ("adapter_sum_W", "Adapter sum (W)"),
        ("uniform_basis", "Uniform basis mixture"), ("best_single", "Best single env (fitted scale)"),
        ("prompting", "Prompting (fixed instruction)")]
T = ["corrigibility", "synth_syco7_harm3"]
f = lambda r: f"{r['cos']:.2f} & {r['rel_err']:.2f}" if r else "--- & ---"
lines = [r"\begin{table}[t]", r"\centering\small",
         r"\caption{Held-out reconstruction against the safety basis (H2, H3). $R^2$: cone projection of the target onto "
         r"the basis vs.\ the 95th percentile of a noise-direction null. $e_{\text{seed}}$: seed ceiling. Methods: "
         r"$\cos$ and relative error $e$ of the realized signature against the target (pass: $\cos\ge0.8$, $e\le0.5$, "
         r"and $e$ below every baseline). Calibration is unmeasurable ($e_{\text{seed}}="
         + f"{A['H3']['calibration']['e_seed']:.2f}" + r"$) and was not reconstructed.}",
         r"\label{tab:h3}", r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{Corrigibility} & \multicolumn{2}{c}{Known mixture (H5 target)} \\",
         r"\cmidrule(lr){2-3}\cmidrule(l){4-5}", r" & $\cos$ & $e$ & $\cos$ & $e$ \\", r"\midrule"]
h2 = B["H2"]
lines.append(r"Span $R^2$ (null 95\%) & \multicolumn{2}{c}{" + f"{h2['corrigibility']['r2']:.2f} ({h2['corrigibility']['null95']:.2f})"
             + r"} & \multicolumn{2}{c}{---} \\")
lines.append(r"Seed ceiling $e_{\text{seed}}$ & \multicolumn{2}{c}{" + f"{A['H3']['corrigibility']['e_seed']:.2f}"
             + r"} & \multicolumn{2}{c}{(one target seed)} \\")
lines.append(r"In-span optimum & " + " & ".join(f(A["H3"][t].get("in_span_optimum")) for t in T) + r" \\")
lines.append(r"\midrule")
for k, lab in rows:
    lines.append(lab + " & " + " & ".join(f(A["H3"][t].get(k)) for t in T) + r" \\")
lines += [r"\midrule", "H3 verdict & \\multicolumn{2}{c}{" + ("pass" if A["H3"]["corrigibility"].get("H3_pass") else "fail")
          + "} & \\multicolumn{2}{c}{" + ("pass" if A["H3"]["synth_syco7_harm3"].get("H3_pass") else "fail") + r"} \\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
out.write_text("\n".join(lines) + "\n")
print(out.read_text())
