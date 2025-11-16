# ===========================================================
# class_separation.py  (DROP-IN REPLACEMENT)
# -----------------------------------------------------------
# Purpose
#   Analyze how well LCA classes separate and visualize results:
#     - Kruskal–Wallis tests across classes for indicator variables
#       (numeric table + horizontal bar plot with Bonferroni stars)
#     - Class prevalence (table + bar chart + single-class pie)
#
# Public API
#   Core
#     - compute_kruskal(df, indicators, class_col="CLASS", alpha=0.05)
#     - plot_kruskal(df_kw, title=None, out_path=None, cmap="magma", figsize=(8,4), dpi=300)
#     - compute_prevalence(model_root, m_number, c_number)
#     - compute_prevalence(df_or_root, model_type=None, model_class=None, *, class_col="CLASS")
#     - plot_prevalence_bar(df_prev, title=None, out_path=None, cmap="magma", figsize=(6,3.5), dpi=300)
#     - plot_prevalence_pie(df, class_defs=None, class_col="CLASS",
#                           sort_by="index", title=None, out_path=None,
#                           cmap="magma", figsize=(5,3), dpi=300)
#
#   Loader-based helpers
#     - kruskal_from_loader(load_fn, model_root, m_number, c_number, indicators=None, alpha=0.05, out_dir=None)
#     - prevalence_from_loader(load_fn, model_root, m_number, c_number, class_defs=None, out_dir=None)
#
#   Backward-compatible wrappers (legacy notebook names)
#     - plot_class_prevalence(model_root, model_type, model_class, *,
#                             class_defs=None, sort_by="index", cmap="magma",
#                             figsize=(5,3), dpi=300, savepath=None)
#     - plot_kruskal_for_model(model_root, model_type, model_class, *,
#                              alpha=0.05, indicators=None, cmap="magma",
#                              figsize=(8,4), dpi=300, savepath=None)
#
# Notes
#   - Loader function signature must be: load_fn(model_root, model_type, model_class)
#     and return a tuple where the first element is a DataFrame with a CLASS column.
#   - Plots use plain matplotlib; palettes via named colormaps (default: "magma").
# ===========================================================

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kruskal

from .utils import get_lca_dataframe

# -----------------------------------------------------------
# Kruskal–Wallis
# -----------------------------------------------------------
def compute_kruskal(df: pd.DataFrame,
                    indicators: Sequence[str],
                    class_col: str = "CLASS",
                    alpha: float = 0.05) -> pd.DataFrame:
    """
    Bonferroni-corrected Kruskal–Wallis across classes for given indicators.

    Steps:
      1) For each indicator, split values by class and run kruskal(*groups).
      2) Keep rows with >=2 valid groups (each group size >= 2).
      3) Apply Bonferroni correction: p_adj = min(p * m, 1).
      4) Add significance stars.

    Returns
      DataFrame with columns: indicator, chi2, pvalue, p_adj, stars.
    """
    # 1) Run tests
    rows = []
    classes = sorted(df[class_col].dropna().unique())
    for var in indicators:
        groups = [df.loc[df[class_col] == c, var].dropna().values for c in classes]
        valid = [g for g in groups if len(g) >= 2]
        if len(valid) >= 2:
            stat, p = kruskal(*valid)
        else:
            stat, p = np.nan, np.nan
        rows.append({"indicator": var, "chi2": stat, "pvalue": p})

    res = pd.DataFrame(rows).dropna(subset=["pvalue"])

    # 2) Bonferroni correction
    m = len(res)
    res["p_adj"] = (res["pvalue"] * m).clip(upper=1.0)

    # 3) Stars
    def _stars(p):
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < 0.05:
            return "*"
        return ""

    res["stars"] = res["p_adj"].apply(_stars)

    # 4) Sort for readability (ascending chi2, smaller at top)
    res = res.sort_values("chi2", ascending=True).reset_index(drop=True)
    return res


def plot_kruskal(data_or_root: pd.DataFrame | str | Path,
                 model_type: int | None = None,
                 model_class: int | None = None,
                 *,
                 indicators: Sequence[str] | None = None,
                 alpha: float = 0.05,
                 title: str | None = None,
                 out_path: str | Path | None = None,
                 cmap: str = "magma",
                 figsize: tuple[int, int] = (8, 4),
                 dpi: int = 300) -> tuple[plt.Figure, plt.Axes]:
    """
    Horizontal bar plot of Kruskal–Wallis chi2 with Bonferroni stars.

    Flexible API:
      - If first arg is a DataFrame of KW results (has columns 'indicator', 'chi2', 'pvalue'),
        it is plotted directly.
      - If first arg is a raw DataFrame of observations (must include CLASS and the indicator columns),
        the KW table is computed internally via `compute_kruskal`.
      - If first arg is a str/Path (model_root), also provide `model_type` and `model_class`; the
        function will load the LCA data internally via `get_lca_dataframe(...)` and then compute
        KW using the provided `indicators`.

    Parameters
    ----------
    data_or_root : DataFrame | str | Path
        DataFrame (KW or raw data) or a model root path.
    model_type, model_class : int | None
        Required only when `data_or_root` is a path.
    indicators : Sequence[str] | None
        Required unless `data_or_root` is already a KW table.
    alpha : float
        Significance level for Bonferroni correction.
    title, out_path, cmap, figsize, dpi : plot options
    """
    # 1) Resolve KW table
    if isinstance(data_or_root, (str, Path)):
        if model_type is None or model_class is None:
            raise ValueError("When passing a path, 'model_type' and 'model_class' must be provided.")
        df, _, _, _ = get_lca_dataframe(str(data_or_root), int(model_type), int(model_class))
        if indicators is None:
            raise ValueError("'indicators' must be provided when loading from a path.")
        df_kw = compute_kruskal(df, indicators, class_col="CLASS", alpha=alpha)
    elif isinstance(data_or_root, pd.DataFrame):
        df_in = data_or_root
        # If it already looks like a KW table, use directly; else compute from raw df.
        if {"indicator", "chi2", "pvalue"}.issubset(df_in.columns):
            df_kw = df_in.copy()
        else:
            if indicators is None:
                raise ValueError("'indicators' must be provided when plotting from a raw DataFrame.")
            df_kw = compute_kruskal(df_in, indicators, class_col="CLASS", alpha=alpha)
    else:
        raise TypeError("plot_kruskal expects a DataFrame or a model_root path as first argument.")

    # 2) Prepare ranges and colors
    chi2_max = df_kw["chi2"].max()
    x_max = (chi2_max * 1.15) if np.isfinite(chi2_max) else 1.0
    cm = plt.get_cmap(cmap)
    colors = cm(np.linspace(0.20, 0.85, len(df_kw)))

    # 3) Plot
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    bar_color = "#b22222"
    bars = ax.barh(df_kw["indicator"], df_kw["chi2"], color=bar_color)
    ax.set_xlim(0, x_max)
    ax.set_xlabel("Kruskal–Wallis $\\chi^2$", fontsize=11)
    ax.set_ylabel("")

    # Grid and spines
    ax.grid(axis="x", linestyle="-", linewidth=0.5, alpha=0.3)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    # Labels at the bar ends
    pad = max(x_max * 0.006, 0.2)
    for bar, chi2, star in zip(bars, df_kw["chi2"], df_kw["stars"]):
        ax.text(bar.get_width() + pad,
                bar.get_y() + bar.get_height() / 2,
                f"{chi2:.2f}{star}",
                va="center", ha="left", fontsize=10, fontweight="bold")

    if title:
        ax.set_title(title, fontsize=12)

    ax.invert_yaxis()
    plt.tight_layout()

    # 5) Render/save
    if out_path is None:
        plt.show()
    else:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)

    return fig, ax




# -----------------------------------------------------------
# Class prevalence
# -----------------------------------------------------------

def compute_prevalence(df_or_root: pd.DataFrame | str | Path,
                       model_type: int | None = None,
                       model_class: int | None = None,
                       *,
                       class_col: str = "CLASS") -> pd.DataFrame:
    """
    Build a prevalence table: class -> n, pct, total.

    Flexible API:
      - If first arg is a DataFrame, compute from its CLASS column.
      - If first arg is a str/Path (model_root), also provide model_type and model_class;
        the function loads the LCA data internally via get_lca_dataframe(...).

    Returns a DataFrame with columns: class (int), n (int), pct (float), total (int).
    """
    # 1) Resolve DataFrame
    if isinstance(df_or_root, (str, Path)):
        if model_type is None or model_class is None:
            raise ValueError("When passing a path, 'model_type' and 'model_class' must be provided.")
        df, _, _, _ = get_lca_dataframe(str(df_or_root), int(model_type), int(model_class))
    elif isinstance(df_or_root, pd.DataFrame):
        df = df_or_root
    else:
        raise TypeError("compute_prevalence expects a DataFrame or a model_root path as first argument.")

    # 2) Counts (drop NA classes for reporting)
    counts = df[class_col].dropna().astype(int).value_counts().sort_index()
    total = int(len(df))

    # 3) Assemble table
    prev = (
        pd.DataFrame({
            "class": counts.index.astype(int),
            "n": counts.values,
        })
        .sort_values("class")
        .reset_index(drop=True)
    )
    prev["pct"] = prev["n"] / total if total > 0 else 0.0
    prev["total"] = total
    return prev


def plot_prevalence_pie(data_or_root: pd.DataFrame | str | Path,
                        model_type: int | None = None,
                        model_class: int | None = None,
                        *,
                        class_defs: dict | None = None,
                        sort_by: str = "index",
                        title: str | None = None,
                        out_path: str | Path | None = None,
                        cmap: str = "magma",
                        figsize: tuple[int, int] = (5, 3),
                        dpi: int = 300) -> tuple[plt.Figure, plt.Axes]:
    """
    Pie of estimated class prevalences with optional human-readable labels.

    Flexible API:
      - If first arg is a DataFrame with a CLASS column, use raw counts of CLASS.
      - If first arg is a prevalence table (has columns 'class' and 'n'), use those.
      - If first arg is a str/Path (model_root), also provide `model_type` and `model_class`;
        the function will load the LCA data internally via `get_lca_dataframe(...)`.
    """
    # 1) Resolve counts per class
    if isinstance(data_or_root, (str, Path)):
        if model_type is None or model_class is None:
            raise ValueError("When passing a path, 'model_type' and 'model_class' must be provided.")
        df, _, _, _ = get_lca_dataframe(str(data_or_root), int(model_type), int(model_class))
        counts = df["CLASS"].value_counts()
    elif isinstance(data_or_root, pd.DataFrame):
        df_in = data_or_root
        if "CLASS" in df_in.columns:
            counts = df_in["CLASS"].value_counts()
        elif {"class", "n"}.issubset(df_in.columns):
            counts = pd.Series(df_in["n"].values, index=df_in["class"].values)
        else:
            raise ValueError("DataFrame must contain either a 'CLASS' column or ['class','n'] columns.")
    else:
        raise TypeError("plot_prevalence_pie expects a DataFrame or a model_root path as first argument.")

    # 2) Order and totals
    counts = counts.sort_values(ascending=False) if sort_by == "size" else counts.sort_index()
    classes = counts.index.to_list()
    sizes = counts.values
    total = int(sizes.sum())

    # 3) Colors and autopct (plasma resembles the example palette)
    cm = plt.get_cmap(cmap)
    colors = cm(np.linspace(0.15, 0.85, len(sizes)))

    def _autolabel(pct):
        n = int(round(pct / 100.0 * total))
        return f"{n}\n{pct:.1f}%"

    # 4) Build legend labels
    if class_defs:
        leg_names = [class_defs.get(int(c), {}).get("name", f"Class {int(c)}") for c in classes]
    else:
        leg_names = [f"Class {int(c)}" for c in classes]
    legend_labels = [f"{leg_names[i]} (n={sizes[i]}, {sizes[i] / total:.1%})" for i in range(len(sizes))]

    # 5) Plot
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=None,
        autopct=_autolabel,
        startangle=90,
        counterclock=False,
        colors=colors,
        wedgeprops={"linewidth": 1.0, "edgecolor": "white"},
        textprops={"fontsize": 10, "color": "white"}
    )
    for t in autotexts:
        t.set_fontweight("bold")
        t.set_color("white")
    ax.set_aspect("equal")
    if title:
        ax.set_title(title, fontsize=12)

    ax.legend(
        wedges,
        legend_labels,
        title="Latent classes",
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        frameon=False,
        prop={"size": 9},
        title_fontsize=10,
    )
    plt.tight_layout()

    # 6) Render/save
    if out_path is None:
        plt.show()
    else:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)

    return fig, ax
