"""
pipeline.py
-----------
Entry-point script that runs the full analysis end to end:

  1. Load + QC the expression data and phenotype labels.
  2. Rank genes by signal-to-noise (ALL vs AML) and cross-check with
     Welch's t-statistic.
  3. Validate the ranking against literature marker genes and a
     label-permutation null distribution.
  4. Run GSEA prerank against KEGG pathways and MSigDB Hallmark gene sets.
  5. Write all tables/figures to results/, and print a short summary.

Run via `bash run.sh` (see repo root) or directly:
    python -m src.pipeline
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import numpy as np

from .data_loader import load_dataset, quality_control_report
from .ranking import signal_to_noise, welch_t_statistic, rank_agreement
from .validate import (
    marker_gene_concordance,
    global_separation_permutation_test,
    top_gene_overlap_under_permutation,
)
from .enrichment import run_prerank, top_pathways

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"

CLASS_A, CLASS_B = "ALL", "AML"  # positive S2N score => higher in ALL


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    print("=== 1. Loading data ===")
    ds = load_dataset(DATA / "leukemia_expression.gct", DATA / "leukemia_classes.cls")
    qc = quality_control_report(ds)
    print(json.dumps(qc, indent=2))
    with open(TABLES / "qc_report.json", "w") as fh:
        json.dump(qc, fh, indent=2)

    print("\n=== 2. Ranking genes (ALL vs AML) ===")
    s2n = signal_to_noise(ds.expression, ds.phenotype, CLASS_A, CLASS_B)
    welch = welch_t_statistic(ds.expression, ds.phenotype, CLASS_A, CLASS_B)
    agreement = rank_agreement(s2n, welch, top_n=100)
    print(f"Top-100 gene overlap between S2N and Welch's t ranking: {agreement:.2f}")
    s2n.to_csv(TABLES / "ranked_genes_s2n.csv", header=True)
    welch.to_csv(TABLES / "ranked_genes_welch_t.csv", header=True)

    print("\n=== 3. Validation ===")
    marker_check = marker_gene_concordance(s2n, CLASS_A, CLASS_B)
    print(json.dumps(marker_check, indent=2))

    # Formal significance test: observed top-gene separation strength vs.
    # its own null distribution under 1000 random label permutations.
    sig_test = global_separation_permutation_test(
        ds.expression, ds.phenotype, CLASS_A, CLASS_B, top_n=100, n_permutations=1000, seed=0
    )
    sig_test_log = {k: v for k, v in sig_test.items() if k != "permuted_statistic_values"}
    print(json.dumps(sig_test_log, indent=2))

    # Descriptive-only diagnostic (kept separate; NOT used as the p-value).
    overlap_diag = top_gene_overlap_under_permutation(
        ds.expression, ds.phenotype, CLASS_A, CLASS_B, s2n, n_permutations=200, top_n=100, seed=0
    )
    print(json.dumps(overlap_diag, indent=2))

    with open(TABLES / "validation_report.json", "w") as fh:
        json.dump(
            {
                "marker_check": marker_check,
                "global_separation_permutation_test": sig_test,
                "top_gene_overlap_diagnostic_descriptive_only": overlap_diag,
                "rank_agreement_s2n_vs_welch": agreement,
            },
            fh,
            indent=2,
        )

    print("\n=== 4. GSEA prerank: KEGG pathways ===")
    kegg_gmt = DATA / "KEGG_MSigDB_v7.5.1.gmt"
    n_kegg_gene_sets_available = sum(1 for _ in open(kegg_gmt))
    kegg_res = run_prerank(s2n, kegg_gmt, RESULTS / "gsea_kegg", permutation_num=1000)
    kegg_res.to_csv(TABLES / "gsea_kegg_full.csv", index=False)
    print(
        f"KEGG gene sets available in file: {n_kegg_gene_sets_available}; "
        f"tested after min/max gene-set-size filtering: {len(kegg_res)}"
    )
    kegg_top = top_pathways(kegg_res, n=15)
    kegg_top.to_csv(TABLES / "gsea_kegg_top15.csv", index=False)
    print(kegg_top[["Term", "NES", "NOM p-val", "FDR q-val"]].to_string(index=False))

    print("\n=== 5. GSEA prerank: MSigDB Hallmark gene sets ===")
    hallmark_res = run_prerank(s2n, DATA / "MSigDB_Hallmark.gmt", RESULTS / "gsea_hallmark", permutation_num=1000)
    hallmark_res.to_csv(TABLES / "gsea_hallmark_full.csv", index=False)
    hallmark_top = top_pathways(hallmark_res, n=15)
    hallmark_top.to_csv(TABLES / "gsea_hallmark_top15.csv", index=False)
    print(hallmark_top[["Term", "NES", "NOM p-val", "FDR q-val"]].to_string(index=False))

    print("\n=== 6. Figures ===")
    _plot_top_genes_heatmap(ds, s2n, n=25)
    _plot_sample_distributions(ds)
    _plot_permutation_distribution(sig_test)
    _plot_top_pathways_bar(kegg_top, "KEGG pathway enrichment (ALL vs AML)", FIGURES / "kegg_top_pathways.png")
    _plot_top_pathways_bar(hallmark_top, "Hallmark gene set enrichment (ALL vs AML)", FIGURES / "hallmark_top_pathways.png")

    print("\nDone. See results/tables and results/figures.")


def _plot_top_genes_heatmap(ds, ranked: pd.Series, n: int = 25) -> None:
    top_genes = pd.concat([ranked.head(n), ranked.tail(n)]).index
    sub = ds.expression.loc[top_genes]
    # z-score each gene (row) across samples so the heatmap is comparable
    # across genes measured on different absolute scales.
    z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1).replace(0, 1), axis=0)
    order = list(ds.phenotype[ds.phenotype == CLASS_A].index) + list(ds.phenotype[ds.phenotype == CLASS_B].index)
    z = z[order]

    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(z.values, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3)
    ax.set_yticks(range(len(z.index)))
    ax.set_yticklabels(z.index, fontsize=6)
    ax.set_xticks([])
    n_a = int((ds.phenotype == CLASS_A).sum())
    ax.axvline(n_a - 0.5, color="black", linewidth=1)
    ax.set_title(f"Top {n} genes per class by signal-to-noise ({CLASS_A} | {CLASS_B})")
    ax.set_xlabel(f"Samples  ({CLASS_A} n={n_a}  |  {CLASS_B} n={ds.n_samples - n_a})")
    fig.colorbar(im, ax=ax, label="z-score")
    fig.tight_layout()
    fig.savefig(FIGURES / "top_genes_heatmap.png", dpi=150)
    plt.close(fig)


def _plot_permutation_distribution(sig_test: dict) -> None:
    """Histogram of the permutation null distribution for the top-gene
    separation statistic, with the observed (real-label) value marked --
    this is the actual significance test, not a self-overlap comparison.
    """
    t_perm = np.array(sig_test["permuted_statistic_values"])
    t_obs = sig_test["observed_statistic"]
    p = sig_test["empirical_p_value"]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.hist(t_perm, bins=30, color="#4477AA", alpha=0.85, edgecolor="white", label="Permuted labels (null)")
    ax.axvline(t_obs, color="#CC3311", linewidth=2, label=f"Observed (real labels) = {t_obs:.2f}")
    ax.set_xlabel("Mean |signal-to-noise| of top-100 genes")
    ax.set_ylabel("Number of permutations")
    ax.set_title(f"Permutation null distribution (B={sig_test['n_permutations_run']}), p = {p:.4f}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "permutation_null_summary.png", dpi=150)
    plt.close(fig)


def _plot_sample_distributions(ds) -> None:
    """Per-sample value distributions (boxplot), grouped by class, as an
    honest QC check beyond mean/min/max summary statistics. Uses a
    symmetric-log y-axis since this already-processed microarray data
    contains both large positive and negative values (consistent with
    background-subtracted Affymetrix-style signal, not raw non-negative
    RNA-seq counts -- see data/README.md and the report's QC section).
    """
    order = list(ds.phenotype[ds.phenotype == CLASS_A].index) + list(ds.phenotype[ds.phenotype == CLASS_B].index)
    data = [ds.expression[s].values for s in order]
    colors = ["#CC3311" if ds.phenotype[s] == CLASS_A else "#0077BB" for s in order]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.7)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_yscale("symlog", linthresh=100)
    ax.set_xticks([])
    n_a = int((ds.phenotype == CLASS_A).sum())
    ax.axvline(n_a + 0.5, color="black", linewidth=1)
    ax.set_ylabel("Expression value (symlog scale)")
    ax.set_xlabel(f"Samples  ({CLASS_A} n={n_a}, red  |  {CLASS_B} n={ds.n_samples - n_a}, blue)")
    ax.set_title("Per-sample expression value distributions (outlier points hidden)")
    fig.tight_layout()
    fig.savefig(FIGURES / "sample_distributions.png", dpi=150)
    plt.close(fig)


def _plot_top_pathways_bar(top_df: pd.DataFrame, title: str, outpath: Path) -> None:
    df = top_df.sort_values("NES")
    fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(df))))
    colors = ["#CC3311" if v > 0 else "#0077BB" for v in df["NES"]]
    ax.barh(df["Term"].str.replace("_", " "), df["NES"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Normalized Enrichment Score (NES)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
