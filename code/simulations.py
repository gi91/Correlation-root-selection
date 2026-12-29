"""Precision and robustness of the five root rules in simulation (Table 1 of the letter, Table B.1 and Figure 2).

Each replication draws a panel, applies the rules to the original panel and to the panel with ten near copies
(population correlation 0.99 with their source) of a predictor that is not a correct root, and records whether the
original root is correct and whether the root changes (a copy is mapped to its source). 5,000 replications per cell;
the seed of each cell is derived from 20261229 and the cell's parameters.

Usage: python code/simulations.py OUTPUT_DIR [--jobs 2] [--reps 5000]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import designs
from rootrules import RULES, five_roots, normal_scores
from utils import checkpointed, log

COPIES, RHO0 = 10, 0.99
BASE_SEED = 20261229
DESIGN_CODES = ("one-factor", "isolated", "blocks", "two-blocks")   # enter the seed of each cell
CELLS = ([("one-factor", (lam, sigma), n) for lam in (0.70, 0.85) for sigma in (0.5, 1.0, 2.0) for n in (60, 120)]
         + [("two-blocks", 0, n) for n in (60, 120)]
         + [("blocks", 10, n) for n in (60, 120)]
         + [("isolated", a, n) for a in (1.0, 1.3) for n in (60, 120)])


def draw(design, param, n, rng):
    if design == "one-factor":
        return designs.one_factor(rng, n, *param)
    if design == "isolated":
        return designs.isolated(rng, n, param)
    if design == "blocks":
        return designs.blocks(rng, n, param)
    return designs.two_blocks(rng, n)


def roots(x, y):
    return five_roots(normal_scores(x), normal_scores(y[:, None]), collapse_copies=False)[:, 0]


def cell(design, param, n, reps):
    key = [DESIGN_CODES.index(design), n] + [int(round(100 * v)) for v in np.atleast_1d(param)]
    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED] + key))
    noise_scale = np.sqrt(RHO0 ** -2 - 1.)
    hits = np.zeros((2, len(RULES)))
    changes = np.zeros(len(RULES))
    for _ in range(reps):
        x, y, correct, source = draw(design, param, n, rng)
        p = x.shape[1]
        copies = x[:, [source]] + noise_scale * x[:, source].std() * rng.standard_normal((n, COPIES))
        base = roots(x, y)
        augmented = roots(np.hstack((x, copies)), y)
        augmented = np.where(augmented >= p, source, augmented)
        hits[0] += np.isin(base, correct)
        hits[1] += np.isin(augmented, correct)
        changes += augmented != base
    log(f"cell {design} {param} n={n} done")
    label = "; ".join(f"{v:g}" for v in np.atleast_1d(param))
    return pd.DataFrame([{"design": design, "parameter": label, "n": n, "rule": rule, "reps": reps,
                          "correct_original": hits[0, k] / reps, "correct_with_copies": hits[1, k] / reps,
                          "root_change": changes[k] / reps} for k, rule in enumerate(RULES)])


def run_cell(path, design, param, n, reps):
    return checkpointed(path, lambda: cell(design, param, n, reps))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--reps", type=int, default=5000)
    args = parser.parse_args()
    parts = args.output / "checkpoints" / "simulations"
    log("Simulations: start")
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        jobs = [executor.submit(run_cell, parts / f"{design}_{np.atleast_1d(param).tolist()}_{n}_{args.reps}.pkl",
                                design, param, n, args.reps) for design, param, n in CELLS]
        results = pd.concat([job.result() for job in jobs], ignore_index=True)
    args.output.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output / "simulations.csv", index=False)
    log("Simulations: done")


if __name__ == "__main__":
    main()
