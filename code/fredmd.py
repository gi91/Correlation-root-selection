"""FRED-MD data: download, transformation, rolling fits, near copies and the representative panel.

The November 2026 release is downloaded from the Federal Reserve Bank of St. Louis and checked against the SHA-256
hash recorded in data/fred-md/sources_2026.csv. Series are transformed with the official codes; a series with a
logarithmic code and non-positive values is dropped, which leaves 125 series.
"""
import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from groups import GROUP
from rootrules import cluster_labels, normal_scores

PACKAGE = Path(__file__).resolve().parents[1]
DATA = PACKAGE / "data" / "fred-md"
VINTAGE = DATA / "2026" / "2026-11-md.csv"
WINDOWS = (60, 120)
START = pd.Timestamp("1985-02-01")
COPIES = 10
NEAR_SEED = 20261207
PRE = slice("1964-01-01", "1984-12-01")
MIN_MONTHS = 200


# ---------------------------------------------------------------- download and checks
def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest():
    with (DATA / "sources_2026.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def fetch():
    """Download the release listed in the manifest unless a verified copy is already present."""
    for entry in manifest():
        path = DATA / "2026" / entry["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and sha256(path) == entry["sha256"]:
            print(f"Already verified: {path.name}", flush=True)
            continue
        print(f"Downloading {path.name}", flush=True)
        request = Request(entry["source_url"], headers={"User-Agent": "FRED-MD academic replication"})
        with urlopen(request, timeout=120) as source, NamedTemporaryFile(dir=path.parent, delete=False) as out:
            temp = Path(out.name)
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                out.write(chunk)
        try:
            if sha256(temp) != entry["sha256"]:
                raise ValueError(f"{path.name}: SHA-256 differs from data/fred-md/sources_2026.csv")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def verify():
    """Stop if the local release is missing or differs from the recorded hash."""
    for entry in manifest():
        path = DATA / "2026" / entry["file"]
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: run python code/fetch_fredmd.py")
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Checksum mismatch for {path.name}")


# ---------------------------------------------------------------- data
def load_vintage(path=VINTAGE):
    raw = pd.read_csv(path)
    codes = raw.iloc[0, 1:].astype(int)
    levels = raw.iloc[1:].set_index("sasdate").astype(float)
    levels.index = pd.to_datetime(levels.index, format="%m/%d/%Y")
    assert levels.index.is_unique
    steps = levels.index.year * 12 + levels.index.month
    assert np.all(np.diff(steps) == 1)
    transformed = {}
    for column, code in codes.items():
        series = levels[column]
        if code in (4, 5, 6, 7) and series.le(0).any():
            continue
        if code in (4, 5, 6):
            series = np.log(series)
        if code in (2, 5):
            series = series.diff()
        elif code in (3, 6):
            series = series.diff().diff()
        elif code == 7:
            series = (series / series.shift(1) - 1).diff()
        transformed[column] = series
    return pd.DataFrame(transformed)


@dataclass
class Fit:
    """A forecast month together with one distinct set of usable training rows; targets sharing them are fitted together."""
    t: int                 # row of the forecast origin
    date: pd.Timestamp     # forecast month (t + 1)
    ids: np.ndarray        # target columns fitted with these rows
    train: np.ndarray      # training rows of the predictors
    keep: np.ndarray       # usable predictor columns (panel order)
    raw: np.ndarray        # predictors on the training rows plus the origin (last row)
    y: np.ndarray          # outcomes on the training rows (one column per target)
    truth: np.ndarray      # realised outcomes in the forecast month


def fits(data, n, start=START):
    """Yield every fit of the n-month rolling design: predictors at s and outcomes at s + 1, s = t - n, ..., t - 1."""
    x = data.to_numpy()
    dates = data.index
    for t in range(n, len(x) - 1):
        if dates[t + 1] < start:
            continue
        rows = np.arange(t - n, t)
        y_all, truth = x[rows + 1], x[t + 1]
        observed = np.isfinite(y_all)
        masks = {}
        for j in np.flatnonzero(np.isfinite(truth)):
            masks.setdefault(observed[:, j].tobytes(), []).append(j)
        for ids in masks.values():
            ids = np.array(ids)
            mask = observed[:, ids[0]]
            train = rows[mask]
            if len(train) < 10:
                continue
            x_train = x[train]
            keep = np.flatnonzero(np.isfinite(x_train).all(axis=0) & np.isfinite(x[t]))
            keep = keep[(x_train[:, keep] != x_train[0, keep]).any(axis=0)]
            if len(keep) < 2:
                continue
            raw = x[np.ix_(np.r_[train, t], keep)]
            yield Fit(t, dates[t + 1], ids, train, keep, raw, y_all[np.ix_(mask, ids)], truth[ids])


def near_copies(data, seed=NEAR_SEED, rho0=.99):
    """Ten near copies of PAYEMS and HOUST: source plus Gaussian noise with sd = pre-1985 sd x sqrt(rho0^-2 - 1)."""
    rng = np.random.default_rng(seed)
    copies = {}
    for name in ("PAYEMS", "HOUST"):
        x = data[name].to_numpy()
        scale = data.loc["1964":"1984", name].std(ddof=1)
        noise = rng.normal(size=(len(data), COPIES))
        copies[name] = x[:, None] + scale * np.sqrt(rho0 ** -2 - 1.) * noise
    return copies


def representative_panel(data, cutoff=.95):
    """Clusters of near-identical series on January 1964 - December 1984; the first series of each cluster is kept.

    Complete linkage on 1 - |normal-score correlation|, pairwise complete samples of at least 200 months; series with
    shorter pre-1985 samples stay singletons.
    """
    pre = data.loc[PRE]
    names = data.columns.to_list()
    p = len(names)
    correlation = np.eye(p)
    for i in range(p):
        for j in range(i + 1, p):
            sample = pre.iloc[:, [i, j]].dropna().to_numpy()
            if len(sample) >= MIN_MONTHS:
                z = normal_scores(sample)
                correlation[i, j] = correlation[j, i] = z[:, 0] @ z[:, 1]
    labels = cluster_labels(correlation, cutoff)
    _, first = np.unique(labels, return_index=True)
    representative = {labels[k]: names[k] for k in first}
    table = pd.DataFrame({"series": names, "economic_group": [GROUP[name] for name in names], "cluster": labels,
                          "representative": [representative[label] for label in labels]})
    table["kept"] = table.series == table.representative
    table["cluster_size"] = table.groupby("cluster").series.transform("size")
    return table
