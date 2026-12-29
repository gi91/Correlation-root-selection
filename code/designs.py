"""Simulated designs of the Supplementary Material, Appendix B. Each returns predictors, outcome, the indexes that
count as a correct root and the index of the predictor whose near copies are appended."""
import numpy as np

P = 30
# Isolated-predictor design: three blocks of ten predictors whose block factors share a global factor.
BLOCKS, BLOCK_SIZE, GLOBAL_SHARE = 3, 10, 0.4
BLOCK = np.repeat(np.arange(BLOCKS), BLOCK_SIZE)
RELATIVE_LOADING = np.tile(np.linspace(1.0, 0.6, BLOCK_SIZE), BLOCKS)


def one_factor(rng, n, lam, sigma):
    """p = 30 loadings equally spaced in [0.6 lam, lam]; y = f + sigma e; correct root: largest loading."""
    loadings = np.linspace(0.6 * lam, lam, P)
    f = rng.standard_normal(n)
    x = f[:, None] * loadings + rng.standard_normal((n, P)) * np.sqrt(1 - loadings ** 2)
    return x, f + sigma * rng.standard_normal(n), [P - 1], P // 2


def two_blocks(rng, n):
    """Two blocks of four, loading 0.75; y = F1 + 0.65 F2 + 0.5 e; correct roots: the first block."""
    f = rng.standard_normal((n, 2))
    block = np.repeat((0, 1), 4)
    x = 0.75 * f[:, block] + np.sqrt(1 - 0.75 ** 2) * rng.standard_normal((n, 8))
    return x, f[:, 0] + 0.65 * f[:, 1] + 0.5 * rng.standard_normal(n), [0, 1, 2, 3], 4


def blocks(rng, n, p2):
    """Three predictors on F1 and p2 on F2, loading 0.8; y = F1 + 0.6 F2 + e; correct roots: the first block."""
    factors = rng.normal(size=(n, 2))
    block = np.repeat((0, 1), (3, int(p2)))
    x = .8 * factors[:, block] + .6 * rng.normal(size=(n, len(block)))
    return x, factors[:, 0] + .6 * factors[:, 1] + rng.normal(size=n), [0, 1, 2], 3


def isolated(rng, n, a):
    """Thirty block predictors with a global factor and an independent x_31; y = a x_31 + F1 + 0.5 e; correct root: x_31."""
    factors = rng.normal(size=(n, BLOCKS))
    global_factor = rng.normal(size=(n, 1))
    loadings = .85 * RELATIVE_LOADING
    mixture = np.sqrt(1 - GLOBAL_SHARE) * factors[:, BLOCK] + np.sqrt(GLOBAL_SHARE) * global_factor
    x = mixture * loadings + np.sqrt(1 - loadings ** 2) * rng.normal(size=(n, P))
    independent = rng.normal(size=n)
    x = np.column_stack((x, independent))
    return x, a * independent + factors[:, 0] + .5 * rng.normal(size=n), [x.shape[1] - 1], 10
