"""
validate.py
-----------
Validation layer required by the proposal (section 3): "include at least
two automated tests or reproducible comparisons against reference or
expected results."

Two independent validations are implemented here, separate from the
unit tests in tests/ (which check code correctness on toy data):

1. Literature marker-gene check: tests whether well-established AML and
   ALL marker genes from the literature land on the expected side of the
   ranking computed by this pipeline. This is a comparison against an
   external reference (published biology), not just internal consistency.

2. Label-permutation significance test: repeatedly shuffles the ALL/AML
   labels, recomputes a scalar "top-signal strength" statistic on each
   shuffled labeling, and compares the *real* labels' statistic against
   that null distribution to obtain a proper empirical p-value
   (p = (1 + #(T_perm >= T_obs)) / (1 + B)). An earlier version of this
   module instead compared each permutation's top-100 gene set to the
   *real* ranking's own top-100 set, whose "self-overlap" is trivially
   1.0 by construction -- that comparison is kept below as a descriptive
   diagnostic only (`top_gene_overlap_under_permutation`), since it is
   not a valid significance test on its own: the formal test is
   `global_separation_permutation_test`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .ranking import signal_to_noise

# Marker genes with a well-documented, consistent direction in the
# literature for this exact contrast (ALL vs AML), independent of this
# dataset:
#   - AML markers (myeloid lineage): MPO (myeloperoxidase), ELANE
#     (neutrophil elastase), CD33, ITGAM (CD11b) -- classic myeloid
#     differentiation / granulocyte markers (Golub et al. 1999, Science;
#     Bennett et al. FAB classification).
#   - ALL markers (lymphoid lineage): CD19, CD79A, TCL1A, VPREB1 --
#     classic B-lymphoid markers.
KNOWN_MARKERS = {
    "AML": ["MPO", "ELANE", "CD33", "ITGAM"],
    "ALL": ["CD19", "CD79A", "TCL1A", "VPREB1"],
}


def marker_gene_concordance(ranked: pd.Series, class_a: str = "ALL", class_b: str = "AML") -> dict:
    """Check that known class_a-high / class_b-high marker genes actually
    appear on the expected side of the ranking (positive score = higher
    in class_a, negative = higher in class_b, matching ranking.signal_to_noise).

    Returns a dict with per-gene results and an overall pass rate, using
    only markers that are actually present in this platform's gene list
    (the hgu95av2 array does not necessarily cover every candidate marker).
    """
    results = {}
    checked = 0
    correct = 0
    for gene in KNOWN_MARKERS.get(class_a, []):
        if gene in ranked.index:
            score = ranked.loc[gene]
            passed = bool(score > 0)
            results[gene] = {"expected_high_in": class_a, "score": float(score), "passed": passed}
            checked += 1
            correct += int(passed)
    for gene in KNOWN_MARKERS.get(class_b, []):
        if gene in ranked.index:
            score = ranked.loc[gene]
            passed = bool(score < 0)
            results[gene] = {"expected_high_in": class_b, "score": float(score), "passed": passed}
            checked += 1
            correct += int(passed)

    return {
        "per_gene": results,
        "n_markers_checked": checked,
        "n_markers_correct": correct,
        "pass_rate": (correct / checked) if checked else float("nan"),
    }


def global_separation_permutation_test(
    expression: pd.DataFrame,
    phenotype: pd.Series,
    class_a: str,
    class_b: str,
    top_n: int = 100,
    n_permutations: int = 1000,
    seed: int = 0,
) -> dict:
    """Formal permutation significance test for whether the ALL/AML split
    carries more top-gene signal than chance relabeling.

    Statistic: T = mean(|signal-to-noise|) over the top-N genes ranked by
    |S2N| (i.e. how strong, on average, the most extreme genes' class
    separation is). This is computed once on the *real* labels (T_obs)
    and then recomputed, from scratch, on each of `n_permutations`
    randomly shuffled labelings (T_perm) -- each permutation gets its
    OWN top-N genes, not the real ranking's fixed top-N, so there is no
    circularity.

    Empirical p-value: p = (1 + #(T_perm >= T_obs)) / (1 + n_permutations
    actually run), i.e. the standard permutation-test correction that
    guarantees p > 0 (Davison & Hinkley, 1997). A small p indicates the
    real class labels separate the data more strongly, at the top of the
    ranking, than random relabelings typically do.
    """
    rng = np.random.default_rng(seed)
    labels = phenotype.to_numpy().copy()

    def _top_signal_strength(pheno: pd.Series) -> float:
        rank = signal_to_noise(expression, pheno, class_a, class_b)
        return float(rank.abs().sort_values(ascending=False).head(top_n).mean())

    t_obs = _top_signal_strength(phenotype)

    t_perm = np.empty(n_permutations)
    for i in range(n_permutations):
        shuffled = rng.permutation(labels)
        shuffled_pheno = pd.Series(shuffled, index=phenotype.index)
        try:
            t_perm[i] = _top_signal_strength(shuffled_pheno)
        except ValueError:
            t_perm[i] = np.nan

    t_perm = t_perm[~np.isnan(t_perm)]
    b = len(t_perm)
    n_exceeding = int(np.sum(t_perm >= t_obs))
    p_value = (1 + n_exceeding) / (1 + b) if b else float("nan")

    return {
        "statistic": f"mean(|signal-to-noise|) over top-{top_n} genes by |S2N|",
        "observed_statistic": t_obs,
        "n_permutations_run": int(b),
        "n_permutations_matching_or_exceeding_observed": n_exceeding,
        "permuted_statistic_mean": float(t_perm.mean()) if b else float("nan"),
        "permuted_statistic_std": float(t_perm.std()) if b else float("nan"),
        "permuted_statistic_max": float(t_perm.max()) if b else float("nan"),
        "permuted_statistic_values": [float(x) for x in t_perm],
        "empirical_p_value": p_value,
        "interpretation": (
            "p = (1 + #(T_perm >= T_obs)) / (1 + B). The real ALL/AML "
            "labeling's top-gene separation strength is compared against "
            "its own null distribution under random relabeling; a small "
            "p-value means real labels produce stronger top-gene "
            "separation than random relabelings typically achieve."
        ),
    }


def top_gene_overlap_under_permutation(
    expression: pd.DataFrame,
    phenotype: pd.Series,
    class_a: str,
    class_b: str,
    observed_ranking: pd.Series,
    n_permutations: int = 200,
    top_n: int = 100,
    seed: int = 0,
) -> dict:
    """Descriptive diagnostic (NOT a significance test on its own): shuffle
    class labels n_permutations times, recompute the ranking each time,
    and measure how much each shuffled ranking's own top-N gene set
    overlaps with the *real* ranking's top-N gene set.

    This shows how different a randomly relabeled top-N gene set
    typically looks from the real one. It is reported alongside, but
    does not replace, `global_separation_permutation_test`'s empirical
    p-value: comparing the real ranking to itself would trivially give
    an overlap of 1.0 by construction, so that number is not treated
    here as an independent observation -- only the permuted-overlap
    distribution itself is informative, as a qualitative illustration.
    """
    rng = np.random.default_rng(seed)
    real_top = set(observed_ranking.head(top_n).index)

    labels = phenotype.to_numpy().copy()
    overlaps = np.empty(n_permutations)
    for i in range(n_permutations):
        shuffled = rng.permutation(labels)
        shuffled_pheno = pd.Series(shuffled, index=phenotype.index)
        try:
            perm_rank = signal_to_noise(expression, shuffled_pheno, class_a, class_b)
        except ValueError:
            overlaps[i] = np.nan
            continue
        perm_top = set(perm_rank.head(top_n).index)
        union = real_top | perm_top
        overlaps[i] = len(real_top & perm_top) / len(union) if union else 0.0

    overlaps = overlaps[~np.isnan(overlaps)]

    return {
        "n_permutations_run": int(len(overlaps)),
        "permuted_overlap_mean": float(overlaps.mean()) if len(overlaps) else float("nan"),
        "permuted_overlap_std": float(overlaps.std()) if len(overlaps) else float("nan"),
        "permuted_overlap_max": float(overlaps.max()) if len(overlaps) else float("nan"),
        "note": (
            "Descriptive only. The real ranking's top-N gene set overlaps "
            "with itself by definition (overlap = 1.0); that is not an "
            "independent data point and is not used here as a p-value. "
            "See global_separation_permutation_test for the formal test."
        ),
    }
