"""Unit tests for src/ranking.py using a small hand-built expression
matrix with a known answer, so the sign and magnitude of the ranking
metrics can be checked exactly rather than just "it runs"."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ranking import signal_to_noise, welch_t_statistic, rank_agreement


@pytest.fixture
def toy_expression():
    # 4 samples: s1, s2 = class A; s3, s4 = class B.
    # UP_IN_A is clearly higher in A; UP_IN_B is clearly higher in B;
    # FLAT is identical across both classes.
    data = {
        "s1": [10.0, 1.0, 5.0],
        "s2": [11.0, 1.2, 5.0],
        "s3": [1.0, 10.0, 5.0],
        "s4": [1.2, 11.0, 5.0],
    }
    return pd.DataFrame(data, index=["UP_IN_A", "UP_IN_B", "FLAT"])


@pytest.fixture
def toy_phenotype():
    return pd.Series(["A", "A", "B", "B"], index=["s1", "s2", "s3", "s4"])


def test_signal_to_noise_sign_and_order(toy_expression, toy_phenotype):
    s2n = signal_to_noise(toy_expression, toy_phenotype, "A", "B")
    assert s2n.loc["UP_IN_A"] > 0
    assert s2n.loc["UP_IN_B"] < 0
    # UP_IN_A should rank above FLAT, which should rank above UP_IN_B.
    assert list(s2n.index) == ["UP_IN_A", "FLAT", "UP_IN_B"]


def test_signal_to_noise_raises_on_empty_class(toy_expression):
    pheno = pd.Series(["A", "A", "A", "A"], index=toy_expression.columns)
    with pytest.raises(ValueError):
        signal_to_noise(toy_expression, pheno, "A", "B")


def test_welch_t_agrees_in_direction_with_s2n(toy_expression, toy_phenotype):
    s2n = signal_to_noise(toy_expression, toy_phenotype, "A", "B")
    welch = welch_t_statistic(toy_expression, toy_phenotype, "A", "B")
    # Both metrics should agree on sign for every gene in this clear-cut case.
    assert np.all(np.sign(s2n.reindex(welch.index)) == np.sign(welch))


def test_rank_agreement_identical_rankings_is_one():
    r = pd.Series([3, 2, 1], index=["g1", "g2", "g3"])
    assert rank_agreement(r, r, top_n=2) == 1.0


def test_rank_agreement_disjoint_rankings_is_zero():
    a = pd.Series([3, 2, 1], index=["g1", "g2", "g3"])
    b = pd.Series([3, 2, 1], index=["g4", "g5", "g6"])
    assert rank_agreement(a, b, top_n=2) == 0.0
