"""Numerical check of Proposition 2 (Supplementary Material, Appendix A) and the numbers of the example in Section 3.

In the block model, appending m exact copies of a member of block d changes the block-d eigenvalues to the two roots
mu_+(m) >= mu_-(m) of the 2 x 2 matrix

    Q_m = [[m + 1, lambda^2 sqrt((m + 1)(p_d - 1))], [lambda^2 sqrt((m + 1)(p_d - 1)), 1 + (p_d - 2) lambda^2]],

adds m zero eigenvalues and leaves the other blocks unchanged. With K components and no residual term the filtered
scores are rho_b on each retained block, zero on the others, and rho_d g(m), rho_d g_C(m) on the copied and on the other
members of block d when the copied component is retained. The script compares these closed forms with a direct
eigendecomposition on random block designs (seed 20261229) and stops with an error on any mismatch.

Usage: python code/prop2_check.py OUTPUT_DIR
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

POPULATION_SEED = 20261229


def block_correlation(sizes, loadings):
    p = int(sum(sizes))
    R = np.zeros((p, p))
    labels = np.repeat(np.arange(len(sizes)), sizes)
    start = 0
    for size, loading in zip(sizes, loadings):
        R[start:start + size, start:start + size] = loading ** 2
        start += size
    np.fill_diagonal(R, 1.)
    return R, labels


def copied_block(m, p, loading):
    """Eigenvalues mu_+, mu_- of Q_m and the leading unit eigenvector (cos theta, sin theta) with positive entries."""
    link = loading ** 2 * np.sqrt((m + 1) * (p - 1))
    values, vectors = np.linalg.eigh(np.array([[m + 1, link], [link, 1 + (p - 2) * loading ** 2]]))
    leading = vectors[:, 1] * np.sign(vectors[0, 1])
    return values[1], values[0], leading


def growth(m, p, loading):
    """Factors g_A(m) and g_C(m) multiplying rho_d for the copied and the other members of block d."""
    _, _, (cos, sin) = copied_block(m, p, loading)
    ratio = np.sqrt((p - 1) / (m + 1))
    return cos ** 2 + sin * cos * ratio, sin ** 2 + sin * cos / ratio


def population_check(replications=3000, max_copies=14):
    rng = np.random.default_rng(POPULATION_SEED)
    checked = mismatches = 0
    for _ in range(replications):
        blocks = int(rng.integers(2, 6))
        sizes = rng.integers(2, 9, blocks)
        loadings = rng.uniform(.3, .95, blocks)
        rho = rng.uniform(.05, 1., blocks)
        R, labels = block_correlation(sizes, loadings)
        nu = 1 + (sizes - 1) * loadings ** 2
        if len(np.unique(np.round(nu, 8))) < blocks:
            continue
        K, d = int(rng.integers(1, blocks + 1)), int(rng.integers(blocks))
        j = int(np.flatnonzero(labels == d)[0])
        for m in range(max_copies + 1):
            index = np.r_[np.arange(len(labels)), np.full(m, j)].astype(int)
            Rm, rm, lm = R[np.ix_(index, index)], rho[labels][index], labels[index]
            values, vectors = np.linalg.eigh(Rm)
            order = np.argsort(-values, kind="stable")
            values, vectors = values[order], vectors[:, order]
            if K < len(values) and abs(values[K - 1] - values[K]) < 1e-9:
                continue
            phi = vectors[:, :K] @ (vectors[:, :K].T @ rm)
            mu_plus, mu_minus, _ = copied_block(m, sizes[d], loadings[d])
            spectrum = sorted([(nu[b], b, "block") for b in range(blocks) if b != d]
                              + [(mu_plus, d, "plus"), (mu_minus, d, "minus")], reverse=True)[:K]
            if any(kind == "minus" for *_, kind in spectrum):
                continue          # outside the proposition: mu_- among the K leading eigenvalues
            predicted = np.zeros(len(rm))
            for _, b, kind in spectrum:
                if kind == "block":
                    predicted[lm == b] = rho[b]
                else:
                    g_a, g_c = growth(m, sizes[d], loadings[d])
                    copied = (lm == d) & (index == j)
                    predicted[copied], predicted[(lm == d) & ~copied] = rho[d] * g_a, rho[d] * g_c
            checked += 1
            mismatches += not np.allclose(abs(phi), predicted, atol=1e-8)
    bounds = all(
        mu_plus >= m + 1 - 1e-12 and mu_minus <= 1 + (p - 2) * l ** 2 + 1e-12
        and copied_block(m + 1, p, l)[0] >= mu_plus - 1e-12
        for p in range(2, 12) for l in np.linspace(.05, .99, 30) for m in range(60)
        for mu_plus, mu_minus, _ in [copied_block(m, p, l)])
    # Example in the text: blocks of 8 and 4 predictors, loading 0.75, coefficients 1 and 0.65, K = 1.
    nu1 = 1 + 7 * .75 ** 2
    entry = next(m for m in range(50) if copied_block(m, 4, .75)[0] > nu1)
    nci_threshold = (7 * .75 ** 2 - 3 * .75 ** 2 * .65 ** 2) / .65 ** 2
    sup_growth = max(growth(m, 4, .75)[0] for m in range(1000))
    summary = pd.DataFrame([
        ("random block designs checked", checked), ("closed-form mismatches", mismatches),
        ("eigenvalue bounds hold", bounds), ("example: nu_1", nu1), ("example: mu_+(entry m)", copied_block(entry, 4, .75)[0]),
        ("example: copies for filtered root to move (K=1)", entry), ("example: floor(nu_1)", int(np.floor(nu1))),
        ("example: NCI reversal threshold m >", nci_threshold),
        ("example: g_A at entry", growth(entry, 4, .75)[0]),
        ("paper example (4+4, K=2): sup_m g_A", sup_growth), ("paper example: rho_1/rho_2", 1 / .65)],
        columns=["quantity", "value"])
    assert mismatches == 0 and bounds
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = population_check()
    summary.to_csv(args.output / "prop2_check.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
