"""Check every number of the letter and its Supplementary Material against the computed results.

Compares Tables 1 and 2 of the letter, Table B.1 and Appendices A and C of the Supplementary Material, and the numbers
quoted in the text, with the CSVs written by simulations.py, fredmd_experiments.py and prop2_check.py.
Writes check.csv and stops with an error on any mismatch.

Usage: python code/check.py RESULTS_DIR
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ("Marginal", "NCI", "Filtered", "Balanced NCI", "Balanced filter")
# Table B.1 (Table 1 of the letter is a subset): design, parameter, n, correct root (%), root changes (%), rules in ORDER.
TABLE_B1 = [
    ("one-factor", "0.85; 0.5", 60, (27.5, 34.5, 36.0, 34.5, 36.0), (0.3, 23.7, 12.7, 0.4, 0.8)),
    ("one-factor", "0.85; 0.5", 120, (36.9, 45.0, 46.8, 45.0, 46.8), (0.0, 18.6, 6.9, 0.2, 0.3)),
    ("one-factor", "0.85; 1", 60, (16.5, 26.9, 36.0, 26.9, 36.0), (1.1, 25.7, 23.3, 0.3, 1.1)),
    ("one-factor", "0.85; 1", 120, (24.1, 37.6, 47.2, 37.6, 47.2), (0.5, 19.7, 12.5, 0.1, 0.3)),
    ("one-factor", "0.85; 2", 60, (8.1, 18.7, 34.2, 18.7, 34.2), (2.5, 26.1, 42.0, 0.6, 1.1)),
    ("one-factor", "0.85; 2", 120, (12.7, 25.4, 46.9, 25.4, 46.9), (1.7, 23.2, 27.7, 0.4, 0.6)),
    ("one-factor", "0.7; 0.5", 60, (17.0, 20.0, 20.2, 20.0, 20.2), (1.1, 44.7, 16.2, 0.8, 1.2)),
    ("one-factor", "0.7; 0.5", 120, (23.4, 26.4, 26.0, 26.4, 26.0), (0.3, 45.7, 9.4, 0.4, 0.4)),
    ("one-factor", "0.7; 1", 60, (12.0, 16.7, 20.1, 16.7, 20.1), (1.7, 42.7, 26.1, 0.8, 1.0)),
    ("one-factor", "0.7; 1", 120, (17.0, 24.3, 27.4, 24.3, 27.4), (0.8, 43.4, 16.3, 0.4, 0.4)),
    ("one-factor", "0.7; 2", 60, (7.5, 13.0, 18.3, 13.0, 18.3), (2.1, 37.2, 42.5, 1.0, 1.5)),
    ("one-factor", "0.7; 2", 120, (10.4, 18.1, 26.4, 18.1, 26.4), (1.7, 40.0, 32.4, 0.5, 0.5)),
    ("two-blocks", "0", 60, (94.1, 91.0, 94.2, 91.0, 94.2), (1.0, 85.9, 13.3, 2.4, 1.8)),
    ("two-blocks", "0", 120, (98.9, 97.4, 98.8, 97.4, 98.8), (0.2, 94.7, 12.9, 1.2, 1.1)),
    ("blocks", "10", 60, (87.1, 25.7, 87.7, 25.7, 87.7), (1.3, 56.3, 11.8, 2.5, 2.6)),
    ("blocks", "10", 120, (96.7, 19.4, 97.1, 19.4, 97.1), (0.1, 64.8, 21.6, 2.2, 1.7)),
    ("isolated", "1", 60, (90.8, 1.4, 33.0, 1.4, 33.0), (0.0, 13.5, 13.4, 0.2, 0.6)),
    ("isolated", "1", 120, (98.6, 0.1, 69.7, 0.1, 69.7), (0.0, 6.5, 4.6, 0.1, 0.1)),
    ("isolated", "1.3", 60, (99.7, 6.9, 73.5, 6.9, 73.5), (0.0, 16.8, 7.7, 0.5, 0.3)),
    ("isolated", "1.3", 120, (100.0, 0.9, 98.9, 0.9, 98.9), (0.0, 8.3, 0.3, 0.1, 0.0)),
]
# Table 2: window, rule, MSE ratio, exact copies, near copies, representative panel.
TABLE_2 = [(60, "Marginal", 1.000, 0.0, 0.8, 3.4), (60, "NCI", 1.000, 10.4, 11.4, 9.4), (60, "Filtered", 1.005, 23.3, 22.8, 24.3),
           (60, "Balanced NCI", 0.998, 0.0, 9.9, 7.1), (60, "Balanced filter", 1.012, 0.0, 23.2, 18.1),
           (120, "Marginal", 1.000, 0.0, 0.5, 2.3), (120, "NCI", 1.009, 9.2, 9.9, 7.6), (120, "Filtered", 1.031, 10.9, 10.9, 21.3),
           (120, "Balanced NCI", 1.011, 0.0, 9.5, 5.3), (120, "Balanced filter", 1.018, 0.0, 11.6, 13.8)]
CLUSTERS = {"IPFPNSS": ["IPFINAL"], "IPMANSICS": ["CUMFNS"], "MANEMP": ["DMANEMP"], "CES0600000007": ["AWHMAN"],
            "HOUST": ["PERMIT"], "TB3SMFFM": ["TB6SMFFM"], "T5YFFM": ["T10YFFM"], "AAAFFM": ["BAAFFM"], "GS5": ["GS10"],
            "TB3MS": ["TB6MS"], "S&P 500": ["S&P div yield", "S&P PE ratio"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    results = parser.parse_args().results
    rows = []

    def check(item, paper, value, digits):
        rows.append((item, paper, value, bool(np.round(value, digits) == paper)))

    sim = pd.read_csv(results / "simulations.csv", dtype={"parameter": str}).set_index(["design", "parameter", "n", "rule"])
    for design, parameter, n, correct, changes in TABLE_B1:
        for rule, c, ch in zip(ORDER, correct, changes):
            cell = sim.loc[(design, parameter, n, rule)]
            check(f"Table B.1 {design} {parameter} n={n} {rule} correct", c, 100 * cell.correct_original, 1)
            check(f"Table B.1 {design} {parameter} n={n} {rule} changes", ch, 100 * cell.root_change, 1)
    one = sim.loc["one-factor"].reset_index().pivot_table(index=["parameter", "n"], columns="rule", values=["correct_original", "root_change"])
    ratio = one["correct_original"]["Filtered"] / one["correct_original"]["Marginal"]
    check("Text: filter/marginal precision, lowest of twelve cells", 1.1, ratio.min(), 1)
    check("Text: filter/marginal precision, highest", 4.2, ratio.max(), 1)
    check("Text: NCI root changes, lowest (%)", 19, 100 * one["root_change"]["NCI"].min(), 0)
    check("Text: NCI root changes, highest (%)", 46, 100 * one["root_change"]["NCI"].max(), 0)
    check("Text: filter root changes, lowest (%)", 7, 100 * one["root_change"]["Filtered"].min(), 0)
    check("Text: filter root changes, highest (%)", 43, np.floor(100 * one["root_change"]["Filtered"].max() + .5), 0)
    check("Text: cluster-level root changes, at most (%)", 1.5,
          100 * one["root_change"][["Balanced NCI", "Balanced filter"]].max().max(), 1)

    fred = pd.read_csv(results / "fredmd.csv").set_index(["window", "rule"])
    for n, rule, mse, exact, near, representatives in TABLE_2:
        x = fred.loc[(n, rule)]
        check(f"Table 2 n={n} {rule} MSE", mse, x.median_mse_over_marginal, 3)
        check(f"Table 2 n={n} {rule} exact copies", exact, 100 * max(x.group_change_PAYEMS_exact, x.group_change_HOUST_exact), 1)
        check(f"Table 2 n={n} {rule} near copies", near, 100 * max(x.group_change_PAYEMS_near, x.group_change_HOUST_near), 1)
        check(f"Table 2 n={n} {rule} representatives", representatives, 100 * x.group_change_all_representatives, 1)
    check("Text: balanced filter, near copies of PAYEMS, n=60 (%)", 23.2, 100 * fred.loc[(60, "Balanced filter")].group_change_PAYEMS_near, 1)

    clusters = pd.read_csv(results / "representative_clusters.csv")
    removed = clusters[~clusters.kept]
    found = {rep: sorted(g.series) for rep, g in removed.groupby("representative")}
    check("Appendix C: series removed", 12, len(removed), 0)
    check("Appendix C: clusters", 11, len(found), 0)
    rows.append(("Appendix C: kept and removed series", "as listed", "as listed" if found == {k: sorted(v) for k, v in CLUSTERS.items()}
                 else str(found), found == {k: sorted(v) for k, v in CLUSTERS.items()}))

    population = pd.read_csv(results / "prop2_check.csv").set_index("quantity").value
    check("Appendix A: random block designs checked", 42577, float(population["random block designs checked"]), 0)
    check("Appendix A: closed-form mismatches", 0, float(population["closed-form mismatches"]), 0)
    check("Appendix A: nu_1", 4.94, float(population["example: nu_1"]), 2)
    check("Appendix A: mu_+(3)", 5.22, float(population["example: mu_+(entry m)"]), 2)
    check("Section 3: copies that move the filtered root (K=1)", 3, float(population["example: copies for filtered root to move (K=1)"]), 0)
    check("Appendix A: NCI reversal threshold", 7.63, float(population["example: NCI reversal threshold m >"]), 2)
    check("Appendix A: sup_m g(m), two blocks of four, K=2", 1.11, float(population["paper example (4+4, K=2): sup_m g_A"]), 2)

    table = pd.DataFrame(rows, columns=["item", "paper", "computed", "match"])
    table.to_csv(results / "check.csv", index=False)
    print(f"{int(table.match.sum())} of {len(table)} numbers of the letter and its Supplementary Material match the computed results")
    if not table.match.all():
        print(table[~table.match].to_string(index=False))
        sys.exit(1)


if __name__ == "__main__":
    main()
