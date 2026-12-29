"""
data_loader.py
---------------
Original parsing utilities for this project.

Reads the two raw input formats used by this pipeline without relying on
a third-party parser for the file formats themselves:

1. GCT (Gene Cluster Text) expression matrices -- the standard format used
   by the Broad Institute GSEA tool for processed expression data.
2. CLS (categorical class) files -- the standard format pairing samples
   with a phenotype label.

Both formats are plain, well-specified text formats; GSEApy and other
tools *consume* them but do not ship a general-purpose, dependency-free
reader, so the two parsers below are original code written for this
capstone, not a wrapped library call.

GCT format reference (Broad Institute):
    line 1: "#1.2"
    line 2: "<n_genes>\t<n_samples>"
    line 3: "NAME\tDescription\t<sample_1>\t<sample_2>\t..."
    line 4+: "<gene>\t<description>\t<value_1>\t<value_2>\t..."

CLS format reference (Broad Institute):
    line 1: "<n_samples> <n_classes> 1"
    line 2: "# <class_0_name> <class_1_name> ..."
    line 3: "<label_for_sample_1> <label_for_sample_2> ..."
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


class MalformedGCTError(ValueError):
    """Raised when a .gct file does not match the expected Broad format."""


class MalformedCLSError(ValueError):
    """Raised when a .cls file does not match the expected Broad format."""


@dataclass
class Dataset:
    """Container bundling an expression matrix with its sample phenotypes."""

    expression: pd.DataFrame   # genes (rows) x samples (cols), numeric
    descriptions: pd.Series    # gene -> free-text description, indexed like expression
    phenotype: pd.Series       # sample -> class label ("ALL" / "AML"), indexed like expression columns

    def __post_init__(self) -> None:
        if list(self.expression.columns) != list(self.phenotype.index):
            raise ValueError(
                "Sample order in expression matrix and phenotype labels must match."
            )

    @property
    def n_genes(self) -> int:
        return self.expression.shape[0]

    @property
    def n_samples(self) -> int:
        return self.expression.shape[1]

    def class_counts(self) -> pd.Series:
        return self.phenotype.value_counts()


def read_gct(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Parse a Broad-format .gct expression file.

    Returns
    -------
    (expression, descriptions)
        expression: DataFrame indexed by gene symbol, one numeric column per sample.
        descriptions: Series indexed by gene symbol -> the GCT "Description" field.
    """
    path = Path(path)
    with path.open() as fh:
        version_line = fh.readline().strip()
        if not version_line.startswith("#1."):
            raise MalformedGCTError(
                f"Expected a '#1.x' version header, got: {version_line!r}"
            )

        dims_line = fh.readline().strip().split("\t")
        if len(dims_line) != 2:
            raise MalformedGCTError(
                f"Expected '<n_genes>\\t<n_samples>', got: {dims_line!r}"
            )
        declared_genes, declared_samples = int(dims_line[0]), int(dims_line[1])

        header = fh.readline().rstrip("\n").split("\t")
        if header[0] != "NAME" or header[1] != "Description":
            raise MalformedGCTError(
                "Expected header to start with 'NAME\\tDescription'."
            )
        sample_names = [s for s in header[2:] if s != ""]
        if len(set(sample_names)) != len(sample_names):
            dupes = sorted({s for s in sample_names if sample_names.count(s) > 1})
            raise MalformedGCTError(f"Duplicate sample name(s) in header: {dupes}")

        gene_names: list[str] = []
        descriptions: list[str] = []
        rows: list[list[float]] = []
        for line_no, line in enumerate(fh, start=4):
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 2:
                continue  # skip stray blank lines
            gene, desc = fields[0], fields[1]
            values = fields[2:]
            if len(values) != len(sample_names):
                raise MalformedGCTError(
                    f"Line {line_no} (gene {gene!r}) has {len(values)} expression "
                    f"values but the header declares {len(sample_names)} samples."
                )
            try:
                numeric_values = [float(v) for v in values]
            except ValueError as exc:
                raise MalformedGCTError(
                    f"Non-numeric expression value on line {line_no} for gene {gene!r}"
                ) from exc
            if any(np.isinf(v) for v in numeric_values):
                raise MalformedGCTError(
                    f"Infinite expression value on line {line_no} for gene {gene!r}"
                )
            # NaN values are intentionally NOT rejected here: they are a
            # legitimate "missing value" encoding in real GCT files (e.g. a
            # literal "NaN" field) and are counted, not treated as a parse
            # error, by quality_control_report()'s n_missing_values check.
            gene_names.append(gene)
            descriptions.append(desc)
            rows.append(numeric_values)

    if len(gene_names) != declared_genes:
        raise MalformedGCTError(
            f"GCT header declared {declared_genes} genes but {len(gene_names)} rows were read."
        )
    if len(sample_names) != declared_samples:
        raise MalformedGCTError(
            f"GCT header declared {declared_samples} samples but {len(sample_names)} were read."
        )

    expression = pd.DataFrame(rows, index=gene_names, columns=sample_names)
    # Duplicate probe->gene collapse: keep the probe with the highest mean
    # signal per duplicated gene symbol (standard GSEA convention), since
    # downstream enrichment tools expect one row per gene symbol.
    if expression.index.duplicated().any():
        expression["_mean"] = expression.mean(axis=1)
        expression = (
            expression.sort_values("_mean", ascending=False)
            .loc[~expression.index.duplicated(keep="first")]
            .drop(columns="_mean")
        )
    descriptions = pd.Series(descriptions, index=gene_names[: len(descriptions)])
    descriptions = descriptions[~descriptions.index.duplicated(keep="first")]
    descriptions = descriptions.reindex(expression.index)

    return expression, descriptions


def read_cls(path: str | Path) -> pd.Series:
    """Parse a Broad-format .cls phenotype file.

    Returns
    -------
    phenotype: Series of class labels, positional (index 0..n-1); the
        caller is responsible for aligning it to sample names (the .cls
        format itself does not carry sample names).
    """
    path = Path(path)
    with path.open() as fh:
        dims_line = fh.readline().strip().split()
        if len(dims_line) != 3:
            raise MalformedCLSError(
                f"Expected '<n_samples> <n_classes> 1', got: {dims_line!r}"
            )
        n_samples, n_classes, _ = (int(x) for x in dims_line)

        class_line = fh.readline().strip()
        if not class_line.startswith("#"):
            raise MalformedCLSError(f"Expected class-name line starting with '#', got: {class_line!r}")
        class_names = class_line.lstrip("#").split()
        if len(class_names) != n_classes:
            raise MalformedCLSError(
                f"Header declared {n_classes} classes but {len(class_names)} names were given."
            )

        label_line = fh.readline().strip().split()
        if len(label_line) != n_samples:
            raise MalformedCLSError(
                f"Header declared {n_samples} samples but {len(label_line)} labels were given."
            )
        unexpected = sorted(set(label_line) - set(class_names))
        if unexpected:
            raise MalformedCLSError(
                f"Label(s) {unexpected} do not match the declared class names {class_names}."
            )

    return pd.Series(label_line, name="phenotype")


def load_dataset(gct_path: str | Path, cls_path: str | Path) -> Dataset:
    """Load and align the expression matrix with its phenotype labels."""
    expression, descriptions = read_gct(gct_path)
    phenotype = read_cls(cls_path)
    if len(phenotype) != expression.shape[1]:
        raise ValueError(
            f"Sample count mismatch: .gct has {expression.shape[1]} samples but "
            f".cls has {len(phenotype)} labels -- cannot align by position."
        )
    phenotype.index = expression.columns  # .cls is positional; align by column order
    return Dataset(expression=expression, descriptions=descriptions, phenotype=phenotype)


def quality_control_report(ds: Dataset) -> dict:
    """Compute basic QC statistics used to sanity-check the input data
    before any downstream analysis (required by the proposal's QC step).
    """
    vals = ds.expression.values
    report = {
        "n_genes": ds.n_genes,
        "n_samples": ds.n_samples,
        "class_counts": ds.class_counts().to_dict(),
        "n_missing_values": int(np.isnan(vals).sum()),
        "n_duplicate_gene_symbols": int(ds.expression.index.duplicated().sum()),
        "global_min": float(np.nanmin(vals)),
        "global_max": float(np.nanmax(vals)),
        "global_mean": float(np.nanmean(vals)),
        "per_sample_mean_range": (
            float(ds.expression.mean(axis=0).min()),
            float(ds.expression.mean(axis=0).max()),
        ),
    }
    return report
