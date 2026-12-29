"""LaTeX tables of the letter (Tables 1 and 2) and of its Supplementary Material (Table B.1).

Usage: python code/tables.py RESULTS_DIR TABLES_DIR
"""
import argparse
from pathlib import Path

import pandas as pd

from rootrules import RULES

SHORT = {"Marginal": "M", "NCI": "NCI", "Filtered": "F", "Balanced NCI": "B-NCI", "Balanced filter": "B-F"}
TABLE1 = [("one-factor", "0.85; 1", 60, r"One factor, $\sigma=1$"), ("one-factor", "0.85; 2", 60, r"One factor, $\sigma=2$"),
          ("one-factor", "0.85; 2", 120, r"One factor, $\sigma=2$"), ("two-blocks", "0", 60, "Two blocks"),
          ("blocks", "10", 60, r"Blocks, $p_2=10$"), ("isolated", "1", 60, r"Isolated, $a=1$"), ("isolated", "1", 120, r"Isolated, $a=1$")]
TABLE_B1 = ([("one-factor", f"{lam}; {s}", n, rf"One factor, $\lambda={float(lam):.2f}$, $\sigma={s}$")
             for lam in ("0.85", "0.7") for s in ("0.5", "1", "2") for n in (60, 120)]
            + [("two-blocks", "0", n, "Two blocks") for n in (60, 120)]
            + [("blocks", "10", n, r"Blocks, $p_2=10$") for n in (60, 120)]
            + [("isolated", a, n, rf"Isolated, $a={a}$") for a in ("1", "1.3") for n in (60, 120)])
HEAD = " & ".join(SHORT[r] for r in RULES)


def simulation_table(results, cells, caption, label, header):
    d = pd.read_csv(results / "simulations.csv", dtype={"parameter": str}).set_index(["design", "parameter", "n", "rule"])
    lines = [r"\begin{table}[htbp]\centering\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lr rrrrr rrrrr}\toprule",
             rf"Design & $n$ & \multicolumn{{5}}{{c}}{{{header}}} & \multicolumn{{5}}{{c}}{{Root changes with copies (\%)}} \\",
             r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}", f" & & {HEAD} & {HEAD} \\\\", r"\midrule"]
    previous = None
    for design, parameter, n, name in cells:
        left = " & ".join(f"{100 * d.loc[(design, parameter, n, r)].correct_original:.1f}" for r in RULES)
        right = " & ".join(f"{100 * d.loc[(design, parameter, n, r)].root_change:.1f}" for r in RULES)
        lines.append(f"{name if name != previous else ''} & {n} & {left} & {right} \\\\")
        previous = name
    return "\n".join(lines + [r"\bottomrule\end{tabular}}", r"\end{table}"]) + "\n"


def fred_table(results):
    d = pd.read_csv(results / "fredmd.csv").set_index(["window", "rule"])
    lines = [r"\begin{table}[htbp]\centering\small",
             r"\caption{FRED-MD, 62,464 forecasts per window. MSE: median across targets of the stump MSE relative to marginal "
             r"correlation on the original panel. Other columns: percentage of forecasts in which the economic group of the root "
             r"differs from that chosen by the same rule on the original panel; for copies, the larger of the PAYEMS and HOUST designs.}",
             r"\label{tab:fred}", r"\begin{tabular}{rlrrrr}\toprule",
             r"$n$ & Rule & MSE & Exact copies & Near copies & Representatives \\", r"\midrule"]
    for n in (60, 120):
        for rule in RULES:
            x = d.loc[(n, rule)]
            exact = max(x.group_change_PAYEMS_exact, x.group_change_HOUST_exact)
            near = max(x.group_change_PAYEMS_near, x.group_change_HOUST_near)
            lines.append(f"{n} & {rule} & {x.median_mse_over_marginal:.3f} & {100 * exact:.1f} & {100 * near:.1f} & "
                         f"{100 * x.group_change_all_representatives:.1f} \\\\")
        if n == 60:
            lines.append(r"\addlinespace")
    return "\n".join(lines + [r"\bottomrule\end{tabular}", r"\end{table}"]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("tables", type=Path)
    args = parser.parse_args()
    args.tables.mkdir(parents=True, exist_ok=True)
    (args.tables / "table1.tex").write_text(simulation_table(
        args.results, TABLE1,
        r"Correct roots on the original panel and root changes after ten near copies (\%), 5,000 replications per row. "
        r"M: marginal correlation; F: filter; B-NCI, B-F: balanced NCI and balanced filter. One-factor rows use $\lambda=0.85$.",
        "tab:sim", r"Correct root (\%)"))
    (args.tables / "table2.tex").write_text(fred_table(args.results))
    (args.tables / "tableB1.tex").write_text(simulation_table(
        args.results, TABLE_B1,
        r"Precision and robustness of the root rules, all designs, 5,000 replications per row. Left: percentage of replications "
        r"in which the rule selects a correct root on the original panel. Right: percentage in which the root changes after "
        r"appending ten near copies (population correlation $0.99$) of a predictor that is not a correct root; a copy is mapped "
        r"to its source. M: marginal correlation; F: spectral filter; B-NCI and B-F: balanced NCI and balanced filter. "
        r"$\lambda$: largest loading in the one-factor design.",
        "tab:B1", r"Correct root, original panel (\%)"))
    print("Wrote table1.tex, table2.tex and tableB1.tex")


if __name__ == "__main__":
    main()
