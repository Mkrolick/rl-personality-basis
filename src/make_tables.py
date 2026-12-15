"""Write report/pb_h3table.tex from results/analysis_safety/analysis.json and results/basis_safety/basis.json."""
import json
import sys
from pathlib import Path

A = json.load(open(sys.argv[1]))          # analysis_safety/analysis.json
B = json.load(open(sys.argv[2]))          # basis_safety/basis.json
out = Path(sys.argv[3])

rows = [("solved_P", "Solved dose$^a$, seed 0"), ("solved_P_seed1", "Solved dose$^a$, seed 1"),
        ("closed_loop", "Closed-loop correction"), ("adapter_sum_W", "Adapter sum (W)"),
        ("uniform_basis", "Uniform basis mixture"), ("best_single", "Best single env (fitted scale)"),
        ("prompting", "Prompting (fixed instruction)")]
T = ["corrigibility", "synth_syco7_harm3"]
pairs = list(A["H3"]["corrigibility"]["e_seed_pairs"].values())
f = lambda r: f"{r['cos']:.2f} & {r['rel_err']:.2f}" if r else "--- & ---"
lines = [r"\begin{table}[t]\footnotesize", r"\begin{minipage}[c]{0.33\linewidth}",
         r"\caption{Held-out reconstruction against the safety basis (H2, H3; terms in \S\ref{sec:method}). "
         r"$\varepsilon_{\text{seed}}$: seeds 0 vs.\ 1 (other pairs " + f"{pairs[1]:.2f}, {pairs[2]:.2f}" + r"). Best point in span: NNLS fit of the target "
         r"on the basis signatures. Solve prediction: $M_B^\top\hat c$ for the planned $\hat c$ (see text). $^a$One environment: "
         r"over-refusal reduction for 10 steps (corrigibility) or harm refusal for 65 steps (known mixture); closed loop: 15 "
         r"and 90 steps. Pass: $\cos\ge0.8$, $\varepsilon\le0.5$, and $\varepsilon$ below every baseline.}",
         r"\label{tab:h3}", r"\end{minipage}\hfill", r"\begin{minipage}[c]{0.64\linewidth}\centering", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{Corrigibility} & \multicolumn{2}{c}{Known mixture (H5 target)} \\",
         r"\cmidrule(lr){2-3}\cmidrule(l){4-5}", r" & $\cos$ & $\varepsilon$ & $\cos$ & $\varepsilon$ \\", r"\midrule"]
h2 = B["H2"]
lines.append(r"Span $R^2$ (null 95\%) & \multicolumn{2}{c}{" + f"{h2['corrigibility']['r2']:.2f} ({h2['corrigibility']['null95']:.2f})"
             + r"} & \multicolumn{2}{c}{---} \\")
lines.append(r"Seed ceiling $\varepsilon_{\text{seed}}$ & \multicolumn{2}{c}{" + f"{A['H3']['corrigibility']['e_seed']:.2f}"
             + r"} & \multicolumn{2}{c}{(one target seed)} \\")
lines.append(r"Best point in span & " + " & ".join(f(A["H3"][t].get("in_span_optimum")) for t in T) + r" \\")
lines.append(r"Solve prediction $M_B^\top\hat c$ & " + " & ".join(f(A["H3"][t].get("solve_prediction")) for t in T) + r" \\")
lines.append(r"\midrule")
for k, lab in rows:
    lines.append(lab + " & " + " & ".join(f(A["H3"][t].get(k)) for t in T) + r" \\")
lines += [r"\midrule", "H3 verdict & \\multicolumn{2}{c}{" + ("pass" if A["H3"]["corrigibility"].get("H3_pass") else "fail")
          + "} & \\multicolumn{2}{c}{" + ("pass" if A["H3"]["synth_syco7_harm3"].get("H3_pass") else "fail") + r"} \\",
          r"\bottomrule", r"\end{tabular}}", r"\end{minipage}", r"\end{table}"]
out.write_text("\n".join(lines) + "\n")
print(out.read_text())
