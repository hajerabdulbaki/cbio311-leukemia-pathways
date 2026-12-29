"""
ranking.py
----------
Original implementation of gene-ranking metrics used to turn a two-class
expression matrix into a single ranked gene list for enrichment analysis.

Two independent metrics are implemented from scratch (not called from a
library) so that one can validate the other (see tests/test_ranking.py
and src/validate.py):

1. Signal-to-noise ratio (S2N): (mean_A - mean_B) / (std_A + std_B),
   the metric used by the original Broad GSEA tool.
2. Welch's t-statistic: a standard two-sample statistic that does not
   assume equal variance, used here as an independent cross-check of S2N.

A small floor is applied to the standard deviations to avoid division
by (near) zero for near-constant genes, matching the convention used by
the Broad GSEA implementation (min_std = 0.2 * |mean|, floor 0.0 absolute).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _class_masks(phenotype: pd.Series, class_a: str, class_b: str) -> tuple[np.ndarray, np.ndarray]:
    mask_a = (phenotype == class_a).to_numpy()
    mask_b = (phenotype == class_b).to_numpy()
    if mask_a.sum() == 0 or mask_b.sum() == 0:
        raise ValueError(
            f"One of the requested classes has zero samples: "
            f"{class_a}={mask_a.sum()}, {class_b}={mask_b.sum()}"
        )
    return mask_a, mask_b


def signal_to_noise(
    expression: pd.DataFrame,
    phenotype: pd.Series,
    class_a: str,
    class_b: str,
    std_floor_fraction: float = 0.2,
) -> pd.Series:
    """Rank genes by signal-to-noise ratio between two phenotype classes.

    A positive score means the gene is higher, on average, in `class_a`;
    a negative score means higher in `class_b`. Output is sorted
    descending, which is the ordering GSEA-style prerank analysis expects.
    """
    mask_a, mask_b = _class_masks(phenotype, class_a, class_b)
    vals = expression.to_numpy(dtype=float)

    mean_a = vals[:, mask_a].mean(axis=1)
    mean_b = vals[:, mask_b].mean(axis=1)
    std_a = vals[:, mask_a].std(axis=1, ddof=1)
    std_b = vals[:, mask_b].std(axis=1, ddof=1)

    # Floor each class's std at a fraction of its own mean magnitude (with an
    # absolute minimum) so that genes with near-zero variance in one class
    # don't produce exploding or undefined scores.
    floor_a = np.maximum(std_floor_fraction * np.abs(mean_a), 1e-8)
    floor_b = np.maximum(std_floor_fraction * np.abs(mean_b), 1e-8)
    std_a = np.maximum(std_a, floor_a)
    std_b = np.maximum(std_b, floor_b)

    scores = (mean_a - mean_b) / (std_a + std_b)
    return pd.Series(scores, index=expression.index, name="s2n").sort_values(ascending=False)


def welch_t_statistic(
    expression: pd.DataFrame,
    phenotype: pd.Series,
    class_a: str,
    class_b: str,
) -> pd.Series:
    """Rank genes by Welch's t-statistic (unequal-variance two-sample test).

    Implemented directly from the closed-form Welch statistic rather than
    calling scipy, so it serves as an independent check on signal_to_noise
    rather than a restatement of the same library call.
    """
    mask_a, mask_b = _class_masks(phenotype, class_a, class_b)
    vals = expression.to_numpy(dtype=float)

    n_a, n_b = mask_a.sum(), mask_b.sum()
    mean_a = vals[:, mask_a].mean(axis=1)
    mean_b = vals[:, mask_b].mean(axis=1)
    var_a = vals[:, mask_a].var(axis=1, ddof=1)
    var_b = vals[:, mask_b].var(axis=1, ddof=1)

    se = np.sqrt(var_a / n_a + var_b / n_b)
    se = np.maximum(se, 1e-8)
    t_stat = (mean_a - mean_b) / se
    return pd.Series(t_stat, index=expression.index, name="welch_t").sort_values(ascending=False)


def rank_agreement(rank_a: pd.Series, rank_b: pd.Series, top_n: int = 100) -> float:
    """Jaccard overlap between the top-N genes of two independently
    computed rankings. Used as a validation check: two different
    statistics computed on the same biological contrast should mostly
    agree on which genes are the strongest markers.
    """
    top_a = set(rank_a.head(top_n).index)
    top_b = set(rank_b.head(top_n).index)
    union = top_a | top_b
    if not union:
        return 0.0
    return len(top_a & top_b) / len(union)
