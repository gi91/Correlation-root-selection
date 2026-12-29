"""Root rules for the first split of a regression tree.

All rules work on normal scores Phi^{-1}(rank / (n + 1)) of the predictors and the outcome, centred and scaled to unit
length, so that cross-products are correlations.

  Marginal         largest absolute correlation with the outcome
  NCI              largest node contribution to the Network Concentration Index, S_j = a_j sum_{k != j} M_jk a_k
  Filtered         largest absolute filtered association, phi = P_K r + a (I - P_K) r, with K chosen by IC_p2
  Balanced NCI     NCI computed on clusters of near-identical predictors (complete linkage, cutoff 0.95)
  Balanced filter  filter computed on the sign-aligned cluster means

The two cluster-level rules return the member of the winning cluster with the largest marginal association.
"""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.special import ndtri
from scipy.stats import rankdata

RULES = ("Marginal", "NCI", "Filtered", "Balanced NCI", "Balanced filter")
CUTOFF = 0.95
LEAF_MIN = 5


def normal_scores(data):
    scores = ndtri(rankdata(data, axis=0) / (len(data) + 1))
    scores -= scores.mean(axis=0)
    norms = np.linalg.norm(scores, axis=0)
    return np.divide(scores, norms, out=np.zeros_like(scores), where=norms > 0)


def unique_columns(paths):
    """Keep the first occurrence of each exactly equal predictor path."""
    return np.sort(np.unique(paths.T, axis=0, return_index=True)[1])


def cluster_labels(correlation, cutoff=CUTOFF):
    """Complete-linkage clusters on 1 - |correlation|, cut at 1 - cutoff."""
    if len(correlation) == 1:
        return np.ones(1, dtype=int)
    distance = squareform(np.clip(1 - abs(correlation), 0, 1), checks=False)
    return fcluster(linkage(distance, method="complete"), 1 - cutoff, criterion="distance")


def network_roots(R, r, n):
    """NCI and filtered roots for every column of r (correlations of the predictors with each target)."""
    p = len(R)
    links = abs(R)
    np.fill_diagonal(links, 0.)
    w = abs(r)
    eigenvalues, eigenvectors = np.linalg.eigh(R)
    eigenvalues, eigenvectors = eigenvalues[::-1], eigenvectors[:, ::-1]
    cap = min(10, n - 1, p - 1)
    trace = np.maximum(eigenvalues.sum() - np.r_[0., eigenvalues[:cap].cumsum()], 1e-14)
    k = (np.log(trace / p) + np.arange(cap + 1) * (n + p) / (n * p) * np.log(min(n, p))).argmin()
    u = eigenvectors[:, :k]
    projected = u @ (u.T @ r)
    residual = r - projected
    coefficient = np.maximum(0., 1 - trace[k] / (n * np.maximum((residual ** 2).sum(axis=0), 1e-30)))
    filtered = projected + coefficient * residual
    return (w * (links @ w)).argmax(axis=0), abs(filtered).argmax(axis=0)


def balanced_roots(associations, correlation, labels):
    """Balanced NCI: group score T_g = mean association x sum of mean cross-links x mean association of other groups."""
    absolute = abs(associations)
    _, first = np.unique(labels, return_index=True)
    members = labels[:, None] == labels[np.sort(first)]
    averages = members / members.sum(axis=0)
    group_associations = averages.T @ absolute
    cross_links = averages.T @ abs(correlation) @ averages
    np.fill_diagonal(cross_links, 0.)
    scores = group_associations * (cross_links @ group_associations)
    winners = members[:, scores.argmax(axis=0)]
    best_in_group = np.where(winners, absolute, -np.inf).argmax(axis=0)
    return np.where(scores.max(axis=0) == 0, absolute.argmax(axis=0), best_in_group)


def balanced_filter_roots(z, zy, R, labels):
    """Balanced filter: spectral filter on sign-aligned cluster means; root = best member of the winning cluster."""
    groups = np.unique(labels)
    means = np.empty((len(z), len(groups)))
    for g, label in enumerate(groups):
        members = np.flatnonzero(labels == label)
        signs = np.sign(R[members[0], members])
        signs[signs == 0] = 1.
        means[:, g] = (z[:, members] * signs).mean(axis=1)
    means -= means.mean(axis=0)
    means /= np.linalg.norm(means, axis=0)
    _, winners = network_roots(means.T @ means, means.T @ zy, len(z))
    absolute = np.abs(z.T @ zy)
    in_winner = labels[:, None] == groups[winners][None, :]
    return np.where(in_winner, absolute, -np.inf).argmax(axis=0)


def five_roots(z, zy, collapse_copies=True):
    """Roots of the five rules (rows in RULES order) for every target (columns of zy), as column indexes of z.

    With collapse_copies the cluster-level rules first remove exactly equal columns (first occurrence kept), and a
    target with no association falls back to the marginal root. The simulations, whose panels contain no exact
    copies, use collapse_copies=False.
    """
    R, r = z.T @ z, z.T @ zy
    nci, filtered = network_roots(R, r, len(z))
    if not collapse_copies:
        labels = cluster_labels(R)
        balanced = balanced_roots(r, R, labels)
        bfilter = balanced_filter_roots(z, zy, R, labels)
        return np.stack((np.abs(r).argmax(axis=0), nci, filtered, balanced, bfilter))
    distinct = unique_columns(z)
    zd = np.ascontiguousarray(z[:, distinct])
    Rd, rd = zd.T @ zd, zd.T @ zy
    labels = cluster_labels(Rd)
    balanced = balanced_roots(rd, Rd, labels)
    bfilter = balanced_filter_roots(zd, zy, Rd, labels)
    absolute = np.abs(r)
    out = np.stack((absolute.argmax(axis=0), nci, filtered, distinct[balanced], distinct[bfilter]))
    zero = absolute.max(axis=0) == 0
    out[:, zero] = out[0, zero]
    return out


def best_splits(x, y, next_x, leaf_min=LEAF_MIN):
    """Best split of each candidate predictor for each target, and the resulting one-split forecast at next_x."""
    n, p = x.shape
    means = y.mean(axis=0)
    order = np.argsort(x, axis=0, kind="stable")
    sorted_x = np.take_along_axis(x, order, axis=0)
    centered = y - means
    positions = np.arange(leaf_min, n - leaf_min + 1)
    if not positions.size:
        return np.full((p, y.shape[1]), -np.inf), np.broadcast_to(means, (p, y.shape[1])).copy()
    sums = np.cumsum(centered[order], axis=0)[positions - 1]
    gain = sums ** 2 * (n / (positions * (n - positions)))[:, None, None]
    valid = sorted_x[positions] > sorted_x[positions - 1]
    gain[~valid] = -np.inf
    best = gain.argmax(axis=0)
    location = positions[best]
    feat = np.arange(p)[:, None]
    target = np.arange(y.shape[1])
    gain_best = gain[best, feat, target]
    sums_best = sums[best, feat, target]
    left = sorted_x[location - 1, feat]
    right = sorted_x[location, feat]
    threshold = left + (right - left) / 2
    delta = np.where(next_x[:, None] <= threshold, sums_best / location, -sums_best / (n - location))
    return gain_best, means + np.where(np.isfinite(gain_best), delta, 0.)
