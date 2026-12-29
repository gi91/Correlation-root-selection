# Precision and robustness of correlation-based root selection in regression trees

Replication package for

> Riso, L. and Zoia, M. G. *Precision and robustness of correlation-based root selection in regression trees.*
> Submitted to *Economics Letters*.

It reproduces every table, figure and number of the letter and of its Supplementary Material from the code in `code/`
and one public data file, and checks 258 displayed numbers against the results.

## What the letter studies

A regression tree's first split, its root, is often read as the most important predictor. When the root is chosen by a
correlation-based rule, appending copies of one predictor can change it. The letter compares five rules on normal scores:

| Rule | Root score |
|---|---|
| Marginal | absolute correlation with the target |
| NCI | network concentration score $S_j = a_j \sum_{k\neq j} M_{jk} a_k$ |
| Filtered | target correlations after a spectral filter with $K$ chosen by $IC_{p2}$ |
| Balanced NCI | NCI on cluster representatives (complete linkage on $1-\lvert R\rvert$, cutoff 0.95) |
| Balanced filter | filter on cluster representatives |

Proposition 1 gives the exact effect of $m$ exact copies on the NCI ranking; Proposition 2 shows that the filter reacts
through the eigenvalues of the predictor correlation matrix. Simulations (Table 1, Table B.1, Figure 2) and FRED-MD
(Table 2, Figure 3, Appendix C) measure precision and robustness of the five rules.

## Layout

```
code/
  rootrules.py           the five root rules, normal scores, clustering and stump fitting
  designs.py             simulated designs (one factor, two blocks, blocks, isolated predictor)
  fredmd.py              FRED-MD download, hash check, transformations, rolling fits, copies, representative panel
  groups.py              economic groups of the FRED-MD series (McCracken and Ng, 2016)
  prop2_check.py         Appendix A: closed forms of Proposition 2 against direct eigendecompositions
  fredmd_experiments.py  Table 2, Figure 3, Appendix C
  simulations.py         Table 1, Table B.1, Figure 2
  tables.py              LaTeX tables
  figures.py             Figures 1-3
  check.py               compares 258 numbers of the letter and supplement with the results
  run_all.py             runs everything in order
  fetch_fredmd.py        downloads the FRED-MD release
data/fred-md/sources_2026.csv   source URL and SHA-256 of the November 2026 FRED-MD release
results/                        the outputs of run_all.py, as used in the letter
```

## Reproducing

Python 3.10 or later.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python code/fetch_fredmd.py              # downloads 2026-11-md.csv and checks its hash
python code/run_all.py --jobs 2          # about 10 minutes on two cores
```

Outputs go to `regenerated/` (`--output` changes this): `simulations.csv`, `fredmd.csv`,
`representative_clusters.csv`, `prop2_check.csv`, `check.csv`, `tables/*.tex` and `figures/*.png`.
`check.py` stops with an error if any of the 258 numbers differs from the letter. Interrupted runs resume from
`regenerated/checkpoints/`.

The results do not depend on the number of jobs. Seeds: 20261229 for simulations (one stream per cell, from
`numpy.random.SeedSequence`) and for the Proposition 2 check; 20261207 for the FRED-MD near copies.
The results in `results/` were produced with numpy 2.5.3, pandas 3.0.5, scipy 1.18.1 and matplotlib 3.11.2.

## Data

FRED-MD, November 2026 release (McCracken and Ng, 2016), distributed by the Federal Reserve Bank of St. Louis at
<https://www.stlouisfed.org/research/economists/mccracken/fred-databases>. The file is downloaded, not redistributed;
`fetch_fredmd.py` refuses a file whose SHA-256 differs from the one in `data/fred-md/sources_2026.csv`.
Series are transformed with the release's transformation codes; a series with a logarithmic code and non-positive values
is dropped, which leaves 125 of the 126 series.

## Licence

Code: MIT (see `LICENSE`). The FRED-MD data remain subject to the terms of their sources; the group mapping in
`code/groups.py` follows the appendix of McCracken and Ng (2016), see `code/LICENSE_FRED_group_mapping.txt`.
