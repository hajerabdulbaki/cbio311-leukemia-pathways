"""Presentation-quality figures for docs/slides.tex.

Everything is computed from the pipeline's real outputs (results/tables/*)
and the input data -- nothing here is simulated. Run after src.pipeline:
    python3 docs/make_slide_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_loader import load_dataset  # noqa: E402

OUT = ROOT / "docs" / "slide_figs"
OUT.mkdir(exist_ok=True)
T = ROOT / "results" / "tables"

# Validated two-class palette (CVD-safe, passes validate_palette.js on white)
ALL_C, AML_C = "#0077BB", "#CC3311"
INK, MUTED, GRID = "#1F2933", "#6B7280", "#E5E7EB"
ALL_TINT, AML_TINT = "#BBD9EC", "#F0C4B8"

plt.rcParams.update({
    "font.family": "Fira Sans",
    "font.size": 11,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
    "figure.dpi": 100, "savefig.dpi": 220, "savefig.facecolor": "white",
})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


ds = load_dataset(ROOT / "data/leukemia_expression.gct", ROOT / "data/leukemia_classes.cls")
s2n = pd.read_csv(T / "ranked_genes_s2n.csv", index_col=0)["s2n"].sort_values(ascending=False)
val = json.load(open(T / "validation_report.json"))
is_all = (ds.phenotype == "ALL").to_numpy()

# ------------------------------------------------- ranked S2N curve
fig, ax = plt.subplots(figsize=(5.4, 3.5))
x = np.arange(len(s2n))
ax.fill_between(x, 0, s2n.values, where=s2n.values > 0, color=ALL_C, alpha=0.9, linewidth=0)
ax.fill_between(x, 0, s2n.values, where=s2n.values < 0, color=AML_C, alpha=0.9, linewidth=0)
ax.axhline(0, color=MUTED, linewidth=0.8)
n_g = len(s2n)
idx = {g: i for i, g in enumerate(s2n.index)}
for g, ty in [("TCL1A", s2n["TCL1A"]), ("DNTT", s2n["DNTT"]), ("CD79B", s2n["CD79B"])]:
    ax.scatter(idx[g], s2n[g], s=28, color=ALL_C, zorder=4)
    ax.text(260, ty, g, color=ALL_C, fontsize=10, fontweight="bold", va="center")
for g, ty in [("ANXA1", s2n["ANXA1"]), ("TYROBP", s2n["TYROBP"] - 0.14), ("CTSD", s2n["CTSD"] + 0.08)]:
    ax.scatter(idx[g], s2n[g], s=28, color=AML_C, zorder=4)
    ax.text(n_g - 260, ty, g, color=AML_C, fontsize=10, fontweight="bold", va="center", ha="right")
ax.set_xlabel("Gene rank")
ax.set_ylabel("Signal-to-noise")
ax.text(n_g * 0.05, 0.2, "higher in ALL", color="white", fontweight="bold", fontsize=11)
ax.text(0.985, 0.62, "higher in AML", transform=ax.transAxes, color=AML_C, fontweight="bold", ha="right")
ax.set_xlim(0, len(s2n))
ax.set_xticks([])
ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
ax.set_title("All 9,020 genes ranked by signal-to-noise")
save(fig, "ranked.png")

# -------------------------------------------------------- heatmap
n = 10
top = pd.concat([s2n.head(n), s2n.tail(n)]).index
sub = ds.expression.loc[top]
zz = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1), axis=0)
order = list(ds.phenotype[ds.phenotype == "ALL"].index) + list(ds.phenotype[ds.phenotype == "AML"].index)
zz = zz[order]
cmap = LinearSegmentedColormap.from_list("div", ["#7B3294", "#F1F1F1", "#E08A00"])
fig = plt.figure(figsize=(3.7, 3.8))
gs = fig.add_gridspec(2, 2, height_ratios=[0.05, 1], width_ratios=[1, 0.04], hspace=0.02, wspace=0.04)
axb = fig.add_subplot(gs[0, 0])
axb.imshow([[0] * 24 + [1] * 24], aspect="auto",
           cmap=LinearSegmentedColormap.from_list("c", [ALL_C, AML_C]))
axb.set_axis_off()
axb.text(12, 0, "ALL", ha="center", va="center", color="white", fontweight="bold")
axb.text(36, 0, "AML", ha="center", va="center", color="white", fontweight="bold")
ax = fig.add_subplot(gs[1, 0])
im = ax.imshow(zz.values, aspect="auto", cmap=cmap, vmin=-2.5, vmax=2.5)
ax.set_yticks(range(len(zz)))
ax.set_yticklabels(zz.index, fontsize=9)
ax.set_xticks([])
ax.axvline(23.5, color="white", linewidth=2.5)
ax.axhline(n - 0.5, color="white", linewidth=2.5)
for s in ax.spines.values():
    s.set_visible(False)
cax = fig.add_subplot(gs[1, 1])
cb = fig.colorbar(im, cax=cax)
cb.set_label("z-score", fontsize=9)
cb.ax.tick_params(labelsize=8.5)
cb.outline.set_visible(False)
fig.suptitle("Top 10 genes per class", x=0.12, ha="left", fontweight="bold", fontsize=11, y=0.97)
save(fig, "heatmap.png")

# ------------------------------------------------ marker genes
mk = val["marker_check"]["per_gene"]
order_m = sorted(mk, key=lambda g: mk[g]["score"])
fig, ax = plt.subplots(figsize=(4.0, 3.0))
vals = [mk[g]["score"] for g in order_m]
cols = [ALL_C if mk[g]["expected_high_in"] == "ALL" else AML_C for g in order_m]
ax.barh(order_m, vals, color=cols, height=0.62)
ax.axvline(0, color=MUTED, linewidth=0.9)
for i, v in enumerate(vals):
    ax.text(v + (0.07 if v > 0 else -0.07), i, f"{v:+.2f}", va="center", ha="left" if v > 0 else "right", fontsize=9.5)
ax.set_xlim(-1.5, 4.1)
ax.set_xlabel("Signal-to-noise (+ = higher in ALL)")
ax.tick_params(axis="y", length=0)
ax.set_title("Marker-gene scores")
save(fig, "markers.png")

# ------------------------------------------------ permutation
st = val["global_separation_permutation_test"]
perm = np.array(st["permuted_statistic_values"])
fig, ax = plt.subplots(figsize=(4.4, 3.0))
ax.hist(perm, bins=32, color=MUTED, alpha=0.55, edgecolor="white")
ax.axvline(st["observed_statistic"], color=AML_C, linewidth=3)
ax.annotate(f"Real labels\nT = {st['observed_statistic']:.2f}", (st["observed_statistic"], 60),
            xytext=(st["observed_statistic"] - 0.09, 60), ha="right", color=AML_C, fontweight="bold", fontsize=10.5)
ax.text(perm.mean() + 0.12, 95, "1,000 shuffled labelings", color=INK, fontsize=9.5, ha="left")
ax.text(0.40, 0.30, "empirical p < 0.001", transform=ax.transAxes, color=INK, fontsize=10, fontweight="bold", ha="center")
ax.set_xlabel("Top-100 signal-to-noise statistic")
ax.set_ylabel("Permutations")
ax.set_xlim(0.2, 1.55)
ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
ax.set_title("Null distribution vs. real labels")
save(fig, "perm.png")


# ------------------------------------------------ pathway bars
def pretty(t):
    t = t.replace("KEGG_", "").replace("HALLMARK_", "").replace("_", " ").lower()
    t = t.replace("tnfa", "TNFα").replace("nfkb", "NF-κB").replace("il6 jak stat3", "IL6–JAK–STAT3")
    t = t.replace("il2 stat5", "IL2–STAT5").replace("myc", "MYC").replace("e2f", "E2F").replace("g2m", "G2M")
    t = t.replace("ecm", "ECM").replace("dna", "DNA").replace("v1", "v1").replace("v2", "v2")
    return t[0].upper() + t[1:]


def pathway_fig(csv, title, name, figsize, n=None):
    df = pd.read_csv(csv)
    df = df.head(n) if n else df
    df = df.sort_values("NES")
    fig, ax = plt.subplots(figsize=figsize)
    for i, (_, r) in enumerate(df.iterrows()):
        sig = r["FDR q-val"] < 0.05
        up = r["NES"] > 0
        c = ALL_C if up else AML_C
        if sig:
            ax.barh(i, r["NES"], color=c, height=0.68)
        else:
            ax.barh(i, r["NES"], facecolor=ALL_TINT if up else AML_TINT, edgecolor=c, linewidth=1.4, height=0.68, hatch="///")
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels([pretty(t) for t in df["Term"]], fontsize=9.5)
    ax.axvline(0, color=MUTED, linewidth=0.9)
    ax.set_xlabel("Normalized enrichment score (NES)")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    handles = [Patch(facecolor=ALL_C, label="ALL, FDR < 0.05"),
               Patch(facecolor=AML_C, label="AML, FDR < 0.05"),
               Patch(facecolor="white", edgecolor=MUTED, hatch="///", label="Not significant")]
    if not (df["FDR q-val"] >= 0.05).any():
        handles = handles[:2]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=len(handles),
              frameon=False, fontsize=8.5, handlelength=1.4, columnspacing=1.2)
    ax.set_title(title)
    save(fig, name)


pathway_fig(T / "gsea_kegg_top15.csv", "KEGG pathways — top 15 by FDR", "kegg.png", (5.4, 4.3))
pathway_fig(T / "gsea_hallmark_top15.csv", "Hallmark gene sets — top 15 by FDR", "hallmark.png", (5.4, 4.3))
print("figures:", sorted(p.name for p in OUT.glob("*.png")))
