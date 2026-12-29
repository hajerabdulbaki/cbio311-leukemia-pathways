"""
enrichment.py
-------------
Thin, documented wrapper around GSEApy's prerank GSEA implementation.

Tool justification (required by the proposal, section 3):
GSEApy is used here rather than re-implementing the full GSEA permutation
algorithm (weighted running-sum statistic + phenotype permutation testing)
from scratch, because that algorithm is well established, numerically
subtle (running-sum weighting, multiple-testing correction across
permutations), and independently validated against the original Broad
Java/R implementation. Re-implementing it would reproduce existing,
already-validated work rather than demonstrate original analysis; the
original contribution of this project is instead in the ranking metric
(src/ranking.py), the data parsing (src/data_loader.py), and the
validation/interpretation layers (src/validate.py).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import gseapy as gp


def run_prerank(
    ranked_genes: pd.Series,
    gene_sets_path: str | Path,
    outdir: str | Path,
    permutation_num: int = 1000,
    min_size: int = 10,
    max_size: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """Run GSEA prerank on a pre-computed ranked gene list.

    Parameters
    ----------
    ranked_genes: Series indexed by gene symbol, values = ranking metric
        (e.g. signal-to-noise), already sorted descending.
    gene_sets_path: path to a .gmt gene-set file (KEGG, Hallmark, etc.).
    outdir: directory to write GSEApy's native output (plots, tables).
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rnk = ranked_genes.reset_index()
    rnk.columns = ["gene_name", "score"]
    # GSEApy requires unique, finite, non-NaN scores.
    rnk = rnk.dropna()
    rnk = rnk.drop_duplicates(subset="gene_name", keep="first")

    result = gp.prerank(
        rnk=rnk,
        gene_sets=str(gene_sets_path),
        outdir=str(outdir),
        permutation_num=permutation_num,
        min_size=min_size,
        max_size=max_size,
        seed=seed,
        threads=2,
    )
    res_df = result.res2d.copy()
    for col in ("ES", "NES", "NOM p-val", "FDR q-val"):
        if col in res_df.columns:
            res_df[col] = pd.to_numeric(res_df[col], errors="coerce")
    return res_df.sort_values("FDR q-val", ascending=True, na_position="last")


def top_pathways(res_df: pd.DataFrame, n: int = 15, direction: str | None = None) -> pd.DataFrame:
    """Return the top-N enriched pathways, optionally filtered by direction.

    direction: "up" keeps NES > 0 (enriched in class_a of the ranking),
               "down" keeps NES < 0 (enriched in class_b),
               None keeps both, sorted by FDR q-value.
    """
    df = res_df.copy()
    if direction == "up":
        df = df[df["NES"] > 0]
    elif direction == "down":
        df = df[df["NES"] < 0]
    return df.sort_values("FDR q-val", ascending=True, na_position="last").head(n)
