"""FRED-MD experiments of the letter (Table 2, Figure 3) and the clusters of the representative panel (Appendix C).

For each of the 125 transformed series in turn as target, rolling windows of 60 or 120 months and forecast months from
February 1985 to October 2026, each rule roots a one-split tree whose threshold minimises the training error. The
script reports the median across targets of the stump MSE relative to marginal correlation, and the share of forecasts
in which the economic group of the root differs from the one chosen by the same rule on the original panel when the
panel is perturbed: ten exact copies of PAYEMS or HOUST, ten near copies at correlation 0.99, and the representative
panel that keeps one series per pre-1985 cluster of near-identical series.

Usage: python code/fredmd_experiments.py OUTPUT_DIR [--jobs 2]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from fredmd import COPIES, WINDOWS, fits, load_vintage, near_copies, representative_panel
from groups import GROUP
from rootrules import RULES, best_splits, five_roots, normal_scores
from utils import checkpointed, log

DESIGNS = [("PAYEMS", "exact"), ("PAYEMS", "near"), ("HOUST", "exact"), ("HOUST", "near"), ("all", "representatives")]


def window(data, n, near, kept):
    names = np.array(data.columns)
    groups = np.array([GROUP[name] for name in names])
    sse = np.zeros((len(RULES), len(names)))
    changes = np.zeros((len(DESIGNS), len(RULES)))
    total = 0
    for count, fit in enumerate(fits(data, n)):
        if count % 200 == 0:
            log(f"n={n}: fit {count}, forecast month {fit.date:%Y-%m}")
        X, next_x = fit.raw[:-1], fit.raw[-1]
        z, zy = normal_scores(X), normal_scores(fit.y)
        _, predictions = best_splits(X, fit.y, next_x)
        targets = np.arange(len(fit.ids))
        base = five_roots(z, zy)
        sse[:, fit.ids] += (predictions[base, targets] - fit.truth) ** 2
        total += len(targets)
        base_groups = groups[fit.keep[base]]
        both = np.r_[fit.train, fit.t]
        for d, (source, kind) in enumerate(DESIGNS):
            if kind == "representatives":
                sub = np.flatnonzero(kept[fit.keep])
                new = sub[five_roots(z[:, sub], zy)]
            else:
                j = int(np.flatnonzero(names[fit.keep] == source)[0])
                if kind == "exact":
                    extra = np.repeat(z[:, [j]], COPIES, axis=1)
                else:
                    extra = normal_scores(near[source][both][:-1])
                new = five_roots(np.hstack((z, extra)), zy)
                new = np.where(new >= len(fit.keep), j, new)
            changes[d] += (groups[fit.keep[new]] != base_groups).sum(axis=1)
    return {"sse": sse, "changes": changes, "total": total}


def run_window(path, data, n, near, kept):
    return checkpointed(path, lambda: window(data, n, near, kept))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = load_vintage()
    assert data.shape[1] == 125
    clusters = representative_panel(data)
    clusters.to_csv(args.output / "representative_clusters.csv", index=False)
    log(f"Representative panel: {clusters.cluster.nunique()} clusters, {(~clusters.kept).sum()} series removed")
    near, kept = near_copies(data), clusters.kept.to_numpy()
    parts = args.output / "checkpoints"
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        jobs = {n: executor.submit(run_window, parts / f"fredmd_{n}.pkl", data, n, near, kept) for n in WINDOWS}
        results = {n: job.result() for n, job in jobs.items()}
    rows = []
    for n, res in results.items():
        for m, rule in enumerate(RULES):
            row = {"window": n, "rule": rule, "forecasts": res["total"],
                   "median_mse_over_marginal": np.median(res["sse"][m] / res["sse"][0])}
            for d, (source, kind) in enumerate(DESIGNS):
                row[f"group_change_{source}_{kind}"] = res["changes"][d, m] / res["total"]
            rows.append(row)
    pd.DataFrame(rows).to_csv(args.output / "fredmd.csv", index=False)
    log("FRED-MD experiments: done")


if __name__ == "__main__":
    main()
