# ===========================================================
# plot_expectations.py
# -----------------------------------------------------------
# Purpose
#   Compute, tabulate, and visualize indicator expectations
#   (nominal and ordinal) for LCA classes. This module wraps
#   the probability computation from `compute_indicator_probs`
#   and exposes small, composable functions for notebooks.
#
# Public API
#   - prepare_probabilities(encoded_df, base_folder, model_number,
#                           class_number, ordinal_inds, nominal_inds)
#   - build_most_likely_table(classified_df, indicators, class_defs)
#   - plot_nominal_heatmaps(classified_df, nominal_inds, class_defs,
#                           max_panels=6)
#   - plot_ordinal_stacks(classified_df, ordinal_inds, class_defs,
#                          max_plots=3)
# ===========================================================

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple,  Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------------------------------------
# Helpers
# -----------------------------------------------------------

def _class_order(df: pd.DataFrame) -> List[int]:
    """
    Return class ids ordered by descending class size.
    """
    # 1) Count class membership, 2) sort desc, 3) return ids
    return (
        df["CLASS"].value_counts().sort_values(ascending=False).index.astype(int).tolist()
    )


def _col_map(df: pd.DataFrame) -> Dict[str, str]:
    """
    Build a case-insensitive column lookup map: lower -> actual.
    """
    # 1) Lowercase each column name, 2) map to original
    return {c.lower(): c for c in df.columns}


def _find_nominal_prob_cols(df: pd.DataFrame, indicator: str) -> Tuple[List[int], List[str], str | None, str | None]:
    """
    Discover multinomial probability columns for a nominal indicator.

    Rules:
      - Columns follow pattern: '{indicator}_cat{code}_prob'.
      - Matching is case-insensitive using a lowercase map.

    Returns
      cats           : sorted list of category integer codes
      prob_cols_real : list of real column names for probabilities
      raw_col        : original raw-value column name (or None)
      labels_col     : label column name (or None)
    """
    cm = _col_map(df)
    ind_l = indicator.lower()

    # 1) Find hits by regex on the lowercase names
    pat = re.compile(rf"^{re.escape(ind_l)}_cat(\d+)_prob$")
    hits = [low for low in cm if pat.match(low)]
    if not hits:
        return [], [], None, None

    # 2) Extract numeric codes and sort
    cats = sorted(int(pat.match(low).group(1)) for low in hits)  # type: ignore[arg-type]

    # 3) Rebuild real probability column names in sorted order
    prob_cols_real = [cm[f"{ind_l}_cat{c}_prob"] for c in cats]

    # 4) Optional raw and label columns
    raw_col = cm.get(ind_l)
    labels_col = cm.get(f"{ind_l}_labels")
    return cats, prob_cols_real, raw_col, labels_col


# -----------------------------------------------------------
# Tabulation
# -----------------------------------------------------------

def build_most_likely_table(
    classified_df: pd.DataFrame,
    indicators: Sequence[str],
    class_defs: Dict[int, Dict[str, str]],
) -> pd.DataFrame:
    """
    Build a table of most likely categories per class and indicator.

    Behavior
    --------
    - For nominal indicators, picks the category with the highest
      probability from '<var>_catX_prob' columns and resolves the
      human-readable label via '<var>_labels' mapping when present.
    - For ordinal indicators, expects '<var>_rep_value' and
      '<var>_mode_prob' columns produced by the preprocessing step.

    Returns columns
      ['Class ID','Class Name','Indicator',
       'Top Category Code','Top Category Label',
       'Top Probability','Top Probability (%)']
    """
    # 1) Set up lookup helpers
    df = classified_df.copy()
    cm = _col_map(df)
    order = _class_order(df)

    rows: List[Dict[str, object]] = []

    # 2) Populate rows: class x indicator
    for cls in order:
        sub = df[df["CLASS"] == cls].iloc[0]
        for var in indicators:
            cats, prob_cols, raw_col, labels_col = _find_nominal_prob_cols(df, var)

            if prob_cols:  # nominal branch
                # 2a) Argmax over probability columns
                probs = np.array([sub[col] for col in prob_cols], dtype=float)
                j = int(np.argmax(probs))
                code = int(cats[j])
                prob = float(probs[j])

                # 2b) Resolve label via raw->label lut when available
                if raw_col and labels_col:
                    lut = (
                        df[[raw_col, labels_col]]
                        .drop_duplicates(subset=[raw_col])
                        .set_index(raw_col)[labels_col]
                        .to_dict()
                    )
                else:
                    lut = {}
                label = lut.get(code, f"cat{code}")

            else:  # ordinal branch
                rep_col = f"{var}_rep_value"
                mode_col = f"{var}_mode_prob"
                if rep_col not in df.columns or mode_col not in df.columns:
                    raise KeyError(
                        f"Missing ordinal summary columns for '{var}': '{rep_col}', '{mode_col}'"
                    )
                code = sub[rep_col]
                prob = float(sub[mode_col])

                # Optional label column if present
                labels_col = cm.get(f"{var.lower()}_labels")
                if labels_col and pd.notna(sub.get(labels_col, pd.NA)):
                    label = sub[labels_col]
                else:
                    label = pd.NA

            rows.append(
                {
                    "Class ID": int(cls),
                    "Class Name": class_defs[int(cls)]["name"],
                    "Indicator": str(var),
                    "Top Category Code": int(code) if pd.notna(code) else code,
                    "Top Category Label": label,
                    "Top Probability": prob,
                    "Top Probability (%)": prob * 100.0,
                }
            )

    # 3) Assemble and return
    out = pd.DataFrame(rows)
    return out


# -----------------------------------------------------------
# Nominal heatmaps
# -----------------------------------------------------------

def plot_nominal_heatmaps(
    classified_df: pd.DataFrame,
    nominal_inds: Sequence[str],
    class_defs: Dict[int, Dict[str, str]],
    max_panels: int = 6,
):
    """
    Heatmap grid of nominal category probabilities per class.

    Layout
    ------
    - 2 rows x 3 columns (max_panels up to 6). Unused axes are hidden.
    - Shared colorbar labeled 'Nominal Class Probability'.
    - Cells annotated with percentages (0-100%).

    Returns
    -------
    (fig, axes)
        Matplotlib Figure and 1D array of Axes (length 6).
    """
    df = classified_df.copy()
    cm = _col_map(df)
    order = _class_order(df)

    # 1) Figure layout
    fig, axes = plt.subplots(2, 3, figsize=(18, 9), gridspec_kw={"wspace": 0.10, "hspace": 0.65})
    axes = axes.flatten()

    # 2) Style constants
    fs_title = 18
    fs_tick = 14
    fs_anno = 15
    vmin, vmax = 0.0, 1.0
    ims = []

    # 3) Panels for up to `max_panels` indicators
    for idx, ind in enumerate(list(nominal_inds)[: max_panels]):
        ind_l = ind.lower()
        pat = re.compile(rf"^{re.escape(ind_l)}_cat(\d+)_prob$")
        prob_cols = [real for low, real in cm.items() if pat.match(low)]

        ax = axes[idx]
        if not prob_cols:
            ax.axis("off")
            continue

        # 3a) Sorted category codes and xtick labels
        cats = sorted(int(pat.match(c.lower()).group(1)) for c in prob_cols)  # type: ignore[arg-type]
        raw_col = cm.get(ind_l)
        labels_col = cm.get(f"{ind_l}_labels")
        if raw_col is None or labels_col is None:
            raise KeyError(f"Missing columns for '{ind}': '{ind}', '{ind}_labels'")
        lut = (
            df[[raw_col, labels_col]].drop_duplicates(subset=[raw_col]).set_index(raw_col)[labels_col].to_dict()
        )
        xticklabels = [lut.get(c, f"cat{c}") for c in cats]

        # 3b) Build matrix rows=classes, cols=categories
        mat = np.vstack(
            [
                [df.loc[df["CLASS"] == cls, cm[f"{ind_l}_cat{c}_prob"]].iloc[0] for c in cats]
                for cls in order
            ]
        ).astype(float)

        # 3c) Heatmap and annotations
        im = ax.imshow(mat, origin="upper", cmap="Blues", vmin=vmin, vmax=vmax, aspect="auto")
        ims.append(im)

        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels(xticklabels, rotation=45, ha="right", fontsize=fs_tick)

        if idx % 3 == 0:
            ax.set_yticks(range(len(order)))
            ax.set_yticklabels([class_defs[int(cls)]["name"] for cls in order], fontsize=fs_tick)
        else:
            ax.set_yticks([])

        ax.set_title(str(ind), fontsize=fs_title, pad=12)

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                ax.text(
                    j,
                    i,
                    f"{val * 100:.0f}%",
                    ha="center",
                    va="center",
                    color=("white" if val > 0.5 else "black"),
                    fontsize=fs_anno,
                )

    # 4) Hide unused subplots
    for j in range(len(list(nominal_inds)), len(axes)):
        axes[j].axis("off")

    # 5) Shared colorbar on the right
    fig.subplots_adjust(right=0.91)
    if ims:
        cax = fig.add_axes([0.93, 0.16, 0.02, 0.68])
        cbar = fig.colorbar(ims[0], cax=cax)
        cbar.set_label("Nominal Class Probability", fontsize=fs_title)
        cbar.ax.tick_params(labelsize=fs_tick)

    return fig, axes


# -----------------------------------------------------------
# Visualization: ordinal stacked bars
# -----------------------------------------------------------

def plot_ordinal_stacks(
    classified_df: pd.DataFrame,
    ordinal_inds: Sequence[str],
    class_defs: Dict[int, Dict[str, str]],
    max_plots: int = 3,
    *,
    legend_title_map: Optional[Dict[str, str]] = None,
    title_fmt: str = "{ind} ({n} Groups)",
):
    """
    Horizontal stacked bars of ordinal category probabilities by class.

    New:
      - legend_title_map: dict like {"LR_MAIN": "Horizontal \\n Spacing  (m)", ...}
      - title_fmt: format string; use {ind} and {n} for indicator and number of groups.

    Returns
    -------
    (fig, axes) : Matplotlib Figure and 1D array of Axes (length 3).
    """
    df = classified_df.copy()
    cm = _col_map(df)
    order = _class_order(df)

    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(5, 15), gridspec_kw={"hspace": 0.35})
    fig.subplots_adjust(right=0.82)

    FS_TITLE = 18
    FS_TICK = 14
    FS_LEG = 14

    def _plot(ax: plt.Axes, ind: str) -> None:
        ind_l = ind.lower()
        pat = re.compile(rf"^{re.escape(ind_l)}_cat(\d+)_prob$")
        prob_cols = [real for low, real in cm.items() if pat.match(low)]
        if not prob_cols:
            ax.axis("off")
            return

        # categories present in the data
        cats = sorted(int(pat.match(c.lower()).group(1)) for c in prob_cols)

        # optional human labels (from *_labels)
        raw_col = cm.get(ind_l)
        labels_col = cm.get(f"{ind_l}_labels")
        if raw_col and labels_col:
            lut = (
                df[[raw_col, labels_col]]
                .dropna()
                .drop_duplicates(subset=[raw_col])
                .assign(**{raw_col: lambda x: x[raw_col].astype(int)})
            )
            lab_map = dict(zip(lut[raw_col], lut[labels_col]))
            cat_labels = [lab_map.get(c, str(c)) for c in cats]
        else:
            cat_labels = [str(c) for c in cats]

        # matrix rows=classes, cols=categories
        mat_rows = []
        for cls in order:
            row = df[df["CLASS"] == cls].iloc[0]
            probs = np.array([row[cm[f"{ind_l}_cat{c}_prob"]] for c in cats], dtype=float)
            s = probs.sum()
            if s > 0:
                probs /= s
            mat_rows.append(probs)
        mat = np.vstack(mat_rows)

        # stacked bars
        y = np.arange(len(order))
        left = np.zeros(len(order))
        cmap = plt.cm.Reds
        colors = [cmap(0.3 + 0.7 * i / max(1, len(cats) - 1)) for i in range(len(cats))]
        handles = []
        for j, colr in enumerate(colors):
            h = ax.barh(y, mat[:, j], left=left, height=0.6, color=colr, label=cat_labels[j])
            left += mat[:, j]
            handles.append(h[0])

        # formatting
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.tick_params(axis="x", labelsize=FS_TICK)
        ax.set_yticks(y)
        ax.set_yticklabels([class_defs[int(cls)]["name"] for cls in order], fontsize=FS_TICK)
        ax.invert_yaxis()

        # title with group count
        ax.set_title(title_fmt.format(ind=ind, n=len(cats)), fontsize=FS_TITLE, pad=8)

        # legend with per-indicator unit/description
        leg_title = (legend_title_map or {}).get(ind, "Categories")
        leg = ax.legend(
            handles,
            cat_labels,
            title=leg_title,
            title_fontsize=FS_TITLE - 2,
            fontsize=FS_LEG,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            frameon=True,
        )
        leg.get_title().set_fontweight("bold")

    # draw up to max_plots indicators
    for ax, ind in zip(axes.flat, list(ordinal_inds)[: max_plots]):
        _plot(ax, ind)

    # hide unused axes
    for ax in axes.flat[len(list(ordinal_inds)[: max_plots]) :]:
        ax.axis("off")

    return fig, axes

__all__ = [
    "build_most_likely_table",
    "plot_nominal_heatmaps",
    "plot_ordinal_stacks",
]