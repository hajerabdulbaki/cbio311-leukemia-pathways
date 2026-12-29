# Molecular and Pathway-Level Differences Between ALL and AML

**CBIO311 — Advanced Programming and Data: Capstone Project Proposal (Track E — Processed Omics and Disease Pathways)**
Author: Hajer Abdulbaki (ID 241000988) — individual project

## 1. Research question

Acute lymphoblastic leukemia (ALL) and acute myeloid leukemia (AML) are
both blood cancers but arise from different progenitor lineages
(lymphoid vs. myeloid) and are treated very differently in the clinic.
Using a published, processed gene-expression dataset, this project
asks:

> Which genes and curated biological pathways most strongly
> distinguish ALL from AML at the transcriptional level, and are the
> pathways recovered consistent with the known lymphoid-vs-myeloid
> biology of these two diseases?

## 2. Dataset

Golub et al. (1999) bone-marrow microarray dataset, 48 samples (24 ALL,
24 AML), 9,020 genes after probe-to-symbol collapsing. Full provenance
and licensing: [`data/README.md`](data/README.md).

## 3. Method summary

1. **Parsing & QC** (`src/data_loader.py`) — original, dependency-free
   parsers for the Broad `.gct`/`.cls` formats, plus a QC report
   (missing values, duplicate symbols, value ranges).
2. **Gene ranking** (`src/ranking.py`) — original implementation of the
   signal-to-noise ratio (the metric used by the original GSEA tool)
   and an independent Welch's t-statistic, used to cross-check each
   other.
3. **Validation** (`src/validate.py`) — two independent checks:
   - concordance of the ranking with 7 literature-established ALL/AML
     marker genes (not from this dataset);
   - a 1,000-iteration class-label permutation test of global separation
     (statistic: mean |S2N| of the top-100 genes, recomputed and
     re-ranked after every shuffle; empirical p = (1+k)/(1+B)), to
     confirm the signal is not an artifact of the ranking statistic.
4. **Pathway enrichment** (`src/enrichment.py`) — GSEA prerank (via the
   established `gseapy` package) against KEGG and MSigDB Hallmark gene
   sets.
5. **Orchestration** (`src/pipeline.py`) — runs all of the above and
   writes tables (`results/tables/`) and figures (`results/figures/`).

## 4. Headline results

- All 7 literature marker genes available on this microarray platform
  (CD19, CD79A, TCL1A for ALL; MPO, ELANE, CD33, ITGAM for AML) landed
  on the expected side of the ranking (100% concordance).
- The real labels give a top-100 separation statistic of 1.418, versus a
  null mean of 0.408 (std 0.043, max 0.622) over 1,000 label
  permutations; 0 of 1,000 reached the observed value, so the empirical
  p = 0.000999 (< 0.001). This shows strong class-associated structure
  in this dataset (it assumes exchangeable samples under the null; it is
  not independent replication or clinical validation).
- GSEA recovered **proliferation signatures (MYC targets, E2F targets,
  G2M checkpoint)** enriched in ALL, and **innate-immune / inflammatory
  signatures (TNFα-via-NFκB, inflammatory response, IL6-JAK-STAT3)**
  enriched in AML — both consistent with the lymphoblast-proliferation
  vs. myeloid-inflammatory biology described in the literature.
- B-lymphoid KEGG pathways (`B_CELL_RECEPTOR_SIGNALING_PATHWAY`,
  `PRIMARY_IMMUNODEFICIENCY`) were enriched on the ALL side; the
  `HEMATOPOIETIC_CELL_LINEAGE` gene set, while not reaching FDR
  significance (small gene overlap), was directionally consistent and
  driven by canonical ALL markers (CD19, CD22, DNTT, MME).

Full numeric results: `results/tables/`. Figures: `results/figures/`.
See `docs/report.pdf` for full discussion, limitations and references.

## 5. Reproducing this project

```bash
bash run.sh              # installs dependencies, runs tests, runs the full pipeline
# or, if dependencies are already installed:
bash run.sh --no-install
```

Requires Python 3.10+ and the packages in `requirements.txt` (version
ranges; the exact versions used for the reported results, Python 3.13,
are in `requirements-lock.txt`). Runs in
under two minutes on a CPU-only laptop with 8 GB RAM — no GPU or paid
cloud resources used, per the course's hardware constraints.

## 6. Repository layout

```
data/        processed expression matrix, class labels, gene sets (+ provenance)
src/         original Python source (parsing, ranking, validation, enrichment, pipeline)
tests/       automated unit tests (pytest) with small synthetic fixtures
notebooks/   exploratory/walkthrough Jupyter notebook
results/     generated tables and figures (reproducible from run.sh)
docs/        proposal, report and slides (PDF)
```

## 7. Contributions

Individual project (suggested team size: 1), submitted by Hajer
Abdulbaki. The project was developed with Claude (an AI assistant),
which drafted the code, tests, proposal, report and slides at her
request, including the choice of track, dataset and methods. The author
is submitting the work and is responsible for it; see Section 8.

## 8. Academic integrity

This project discloses the use of AI assistance (Claude) in drafting
the code, tests, documentation, report and slides, per course policy (proposal
section 9). All generated results shown above and in `docs/` were
produced by actually running the pipeline in this repository on the
real dataset, not fabricated; outputs should be independently verified
by re-running `run.sh`. Computational RNA/GSEA enrichment results are
statistical associations, not experimentally validated findings.
