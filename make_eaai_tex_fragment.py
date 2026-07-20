"""Create evidence-bound LaTeX tables from the completed EAAI expansion summary.

This script emits tables only. Interpretation stays in the manuscript revision
step after a human-readable integrity review of the same JSON.
"""
import json
import os

DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(DIR, "eaai_expansion_results")
SUMMARY = os.path.join(OUT, "eaai_expansion_summary.json")
DEST = os.path.join(OUT, "eaai_expansion_fragment.tex")
DEST_IQL = os.path.join(OUT, "eaai_iql_fragment.tex")
DEST_KM2 = os.path.join(OUT, "eaai_km2_fragment.tex")


def pm(value):
    return f"{value:+.1f}"


def main():
    if not os.path.exists(SUMMARY):
        raise SystemExit("Missing eaai_expansion_summary.json; run make_eaai_expansion.py first")
    d = json.load(open(SUMMARY, encoding="utf-8"))
    lines = [
        "% Generated from complete EAAI expansion results; do not edit numeric values by hand.",
        r"\begin{table}[tb]",
        r"\caption{Additional value-learning controls on the main benchmark. Values are paired utility differences relative to the greedy scheduler evaluated on the same held-out scenarios (ten seeds); CI is a bootstrap 95\% interval and $p$ is two-sided paired Wilcoxon. IQL has no centralized training-time value mixer.}\label{tbl:iqlcontrol}",
        r"\centering\small",
        r"\begin{tabular}{@{}l r r r r@{}}",
        r"\toprule",
        r"Method & Median $\Delta$ & Mean $\Delta$ [95\% CI] & Beat & $p$ \\",
        r"\midrule",
    ]
    labels = {"iql": "IQL (new)", "vdn": "VDN", "qmix": "QMIX"}
    for key in ["iql", "vdn", "qmix"]:
        row = d["iql_controls"][key]
        lo, hi = row["ci95"]
        lines.append(f"{labels[key]} & {pm(row['median_delta_greedy'])} & "
                     f"{pm(row['mean_delta_greedy'])} [{pm(lo)}, {pm(hi)}] & "
                     f"{row['beats_greedy']}/10 & {row['wilcoxon_p']:.3f} " + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

    lines.extend([
        r"\begin{table}[tb]",
        r"\caption{Robustness of the value-learning controls. Each cell is median paired utility difference versus the condition-specific greedy scheduler (wins/number of paired seeds). The pooled-cross row combines the three held-out conditions (15 pairs); the other rows have five pairs and are descriptive. IQL uses only local action-value functions, whereas VDN and QMIX use centralized value mixers during training.}\label{tbl:iqlrobustness}",
        r"\centering\small",
        r"\begin{tabular}{@{}l r r r@{}}",
        r"\toprule",
        r"Condition & IQL & VDN & QMIX \\",
        r"\midrule",
    ])
    labels = {"wind5__e5": "Wind", "speed15__e10": "Speed", "alt180__calm": "Altitude"}
    for key in ["wind5__e5", "speed15__e10", "alt180__calm"]:
        row = d["iql_robustness"]["cross"][key]
        cells = [f"{pm(row[a]['median_delta_greedy'])} ({row[a]['beats_greedy']}/{row[a]['n']})"
                 for a in ["iql", "vdn", "qmix"]]
        lines.append(f"{labels[key]} & " + " & ".join(cells) + r"\\")
    row = d["iql_robustness"]["cross_pooled"]
    cells = [f"{pm(row[a]['median_delta_greedy'])} ({row[a]['beats_greedy']}/{row[a]['n']})"
             for a in ["iql", "vdn", "qmix"]]
    lines.append(r"\midrule")
    lines.append("Pooled cross & " + " & ".join(cells) + r"\\")
    for key, label in [("M6", r"$M=6,N=60$"), ("M18", r"$M=18,N=180$")]:
        row = d["iql_robustness"]["scale"][key]
        cells = [f"{pm(row[a]['median_delta_greedy'])} ({row[a]['beats_greedy']}/{row[a]['n']})"
                 for a in ["iql", "vdn", "qmix"]]
        lines.append(f"{label} & " + " & ".join(cells) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    # The manuscript places the control and mechanism tables in different
    # subsections, while the combined file remains convenient for archival.
    iql_lines = list(lines)

    lines.extend([
        r"\begin{table}[tb]",
        r"\caption{KM2 component study: paired utility effect of each treatment relative to the no-component cell. The gate-only cell changes action execution without loss reweighting; the weight-only cell reweights realized association changes without an action gate. Values are mean [bootstrap 95\% CI] over ten paired seeds; $p_{\mathrm{Holm}}$ corrects the three comparisons within each scale.}\label{tbl:km2components}",
        r"\centering\small",
        r"\begin{tabular}{@{}l l r r@{}}",
        r"\toprule",
        r"Scale & Treatment & Effect [95\% CI] & $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
    ])
    labels = {"ppo_km2_gate": "gate only", "ppo_km2_weight": "weight only", "ppo_km2_both": "gate + weight"}
    for scale in ["M12", "M18"]:
        rows = d["km2_components"][scale]
        first = True
        rendered_scale = r"$M=12,N=120$" if scale == "M12" else r"$M=18,N=180$"
        for algo in ["ppo_km2_gate", "ppo_km2_weight", "ppo_km2_both"]:
            row = rows[algo]; lo, hi = row["ci95"]
            scale_cell = rendered_scale if first else ""
            lines.append(f"{scale_cell} & {labels[algo]} & {pm(row['effect_vs_neither'])} "
                         f"[{pm(lo)}, {pm(hi)}] & {row['holm_p']:.3f} " + r"\\")
            first = False
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    with open(DEST, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    with open(DEST_IQL, "w", encoding="utf-8") as f:
        f.write("\n".join(iql_lines))
    with open(DEST_KM2, "w", encoding="utf-8") as f:
        f.write("\n".join(lines[len(iql_lines):]))
    print(f"wrote {DEST}, {DEST_IQL}, and {DEST_KM2}")


if __name__ == "__main__":
    main()
