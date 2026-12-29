"""Unit tests for src/validate.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.validate import (
    marker_gene_concordance,
    global_separation_permutation_test,
    top_gene_overlap_under_permutation,
)
from src.ranking import signal_to_noise


def test_marker_gene_concordance_perfect_case():
    # Construct a ranking where every known AML marker is negative (high
    # in AML) and every known ALL marker is positive (high in ALL) --
    # concordance should be 1.0.
    ranked = pd.Series(
        {
            "MPO": -5.0, "ELANE": -4.0, "CD33": -3.0, "ITGAM": -2.0,
            "CD19": 5.0, "CD79A": 4.0, "TCL1A": 3.0, "VPREB1": 2.0,
        }
    )
    result = marker_gene_concordance(ranked, "ALL", "AML")
    assert result["n_markers_checked"] == 8
    assert result["pass_rate"] == 1.0


def test_marker_gene_concordance_handles_missing_genes_gracefully():
    # Only 2 of the 8 known markers present on this "platform".
    ranked = pd.Series({"MPO": -5.0, "CD19": 5.0})
    result = marker_gene_concordance(ranked, "ALL", "AML")
    assert result["n_markers_checked"] == 2
    assert result["pass_rate"] == 1.0


def test_marker_gene_concordance_detects_failure():
    # MPO (AML marker) incorrectly scored positive -> should fail.
    ranked = pd.Series({"MPO": 5.0, "CD19": 5.0})
    result = marker_gene_concordance(ranked, "ALL", "AML")
    assert result["per_gene"]["MPO"]["passed"] is False
    assert result["pass_rate"] == 0.5


def _synthetic_separated_dataset(seed: int = 0):
    """20 genes x 20 samples (10 class A, 10 class B); the first 10 genes
    carry a strong, low-noise class difference, the last 10 are pure
    noise with no class association -- designed so real labels should
    separate far more strongly than most random relabelings do."""
    rng = np.random.default_rng(seed)
    n_marker, n_noise, n_per_class = 10, 10, 10
    samples = [f"a{i}" for i in range(n_per_class)] + [f"b{i}" for i in range(n_per_class)]
    phenotype = pd.Series(["A"] * n_per_class + ["B"] * n_per_class, index=samples)

    marker_a = rng.normal(10, 0.3, size=(n_marker, n_per_class))
    marker_b = rng.normal(0, 0.3, size=(n_marker, n_per_class))
    noise = rng.normal(5, 2.0, size=(n_noise, 2 * n_per_class))

    data = np.vstack([np.hstack([marker_a, marker_b]), noise])
    gene_names = [f"MARKER_{i}" for i in range(n_marker)] + [f"NOISE_{i}" for i in range(n_noise)]
    expression = pd.DataFrame(data, index=gene_names, columns=samples)
    return expression, phenotype


def test_global_separation_permutation_test_detects_real_signal():
    expression, phenotype = _synthetic_separated_dataset()
    result = global_separation_permutation_test(
        expression, phenotype, "A", "B", top_n=10, n_permutations=200, seed=1
    )
    # Real labels should separate the top-10 genes far more strongly than
    # a typical random relabeling, giving a small (but never exactly
    # zero, due to the +1/+1 correction) empirical p-value.
    assert result["observed_statistic"] > result["permuted_statistic_mean"]
    assert result["empirical_p_value"] < 0.05
    assert result["n_permutations_run"] == 200


def test_global_separation_permutation_test_p_value_never_zero():
    expression, phenotype = _synthetic_separated_dataset()
    result = global_separation_permutation_test(
        expression, phenotype, "A", "B", top_n=10, n_permutations=50, seed=2
    )
    # p = (1 + k) / (1 + B) is always > 0, unlike a naive k/B estimate.
    assert result["empirical_p_value"] >= 1 / (1 + result["n_permutations_run"])


def test_top_gene_overlap_under_permutation_runs_and_is_bounded():
    expression, phenotype = _synthetic_separated_dataset()
    observed_ranking = signal_to_noise(expression, phenotype, "A", "B")
    result = top_gene_overlap_under_permutation(
        expression, phenotype, "A", "B", observed_ranking, n_permutations=50, top_n=10, seed=3
    )
    assert result["n_permutations_run"] == 50
    assert 0.0 <= result["permuted_overlap_mean"] <= 1.0
    assert 0.0 <= result["permuted_overlap_max"] <= 1.0
