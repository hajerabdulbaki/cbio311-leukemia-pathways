"""Unit tests for src/data_loader.py, run against small synthetic
fixtures (not the real dataset) so they run in milliseconds and pin
down exact parsing behaviour, including malformed-input handling."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_loader import read_gct, read_cls, load_dataset, quality_control_report, MalformedGCTError, MalformedCLSError

FIXTURES = Path(__file__).parent / "fixtures"


def test_read_gct_basic():
    expr, desc = read_gct(FIXTURES / "toy.gct")
    assert expr.shape == (3, 4)
    assert list(expr.columns) == ["s1", "s2", "s3", "s4"]
    assert expr.loc["GENE_A", "s1"] == 10.0
    assert desc.loc["GENE_A"] == "desc_a"


def test_read_gct_rejects_bad_header():
    with pytest.raises(MalformedGCTError):
        read_gct(FIXTURES / "bad_header.gct")


def test_read_gct_rejects_dimension_mismatch():
    with pytest.raises(MalformedGCTError):
        read_gct(FIXTURES / "bad_dims.gct")


def test_read_gct_collapses_duplicate_genes_by_highest_mean():
    expr, _ = read_gct(FIXTURES / "dup_genes.gct")
    # DUP appears twice; the row with the higher mean (20s) should win.
    assert expr.loc["DUP", "s1"] == 20.0


def test_read_cls_basic():
    pheno = read_cls(FIXTURES / "toy.cls")
    assert list(pheno) == ["A", "A", "B", "B"]


def test_read_cls_rejects_wrong_sample_count():
    with pytest.raises(MalformedCLSError):
        read_cls(FIXTURES / "bad_count.cls")


def test_load_dataset_aligns_phenotype_to_columns():
    ds = load_dataset(FIXTURES / "toy.gct", FIXTURES / "toy.cls")
    assert list(ds.phenotype.index) == list(ds.expression.columns)
    assert ds.class_counts().to_dict() == {"A": 2, "B": 2}


def test_quality_control_report_detects_no_missing_values():
    ds = load_dataset(FIXTURES / "toy.gct", FIXTURES / "toy.cls")
    qc = quality_control_report(ds)
    assert qc["n_missing_values"] == 0
    assert qc["n_genes"] == 3
    assert qc["n_samples"] == 4


def test_read_gct_rejects_row_with_wrong_number_of_values():
    with pytest.raises(MalformedGCTError):
        read_gct(FIXTURES / "bad_row_length.gct")


def test_read_gct_rejects_infinite_value():
    with pytest.raises(MalformedGCTError):
        read_gct(FIXTURES / "inf_value.gct")


def test_read_gct_rejects_duplicate_sample_names():
    with pytest.raises(MalformedGCTError):
        read_gct(FIXTURES / "dup_sample_names.gct")


def test_read_cls_rejects_label_not_in_declared_classes():
    with pytest.raises(MalformedCLSError):
        read_cls(FIXTURES / "unexpected_label.cls")


def test_load_dataset_rejects_sample_count_mismatch_between_gct_and_cls():
    with pytest.raises(ValueError):
        load_dataset(FIXTURES / "toy.gct", FIXTURES / "mismatched_count.cls")
