# ===========================================================
# compare_predictions.py
# -----------------------------------------------------------
# Purpose
#   Evaluate octave-band prediction errors and visualize them:
#     (1) Build a filtered evaluation DataFrame with class labels
#     (2) Summarize absolute errors by class and overall
#     (3) Plot measured vs. predicted bars per observation by class
#     (4) Scatter: error vs. distance; error vs. off-axis angle
#
# Public API (accessors)
#   - build_eval_dataframe(predict_df, class_defs, exclude_locs=None, exclude_suffixes=None)
#   - summarize_abs_errors_by_class(df, ordered_labels=None, print_table=True)
#   - plot_abs_bars_by_class(...)
#   - plot_error_vs_distance(df, ordered_labels, colors)
#   - plot_error_vs_offaxis(df, ordered_labels, colors)
#   - plot_abs_error_vs_distance(df, ordered_labels, colors, show_std_band=False)
#   - plot_abs_error_vs_offaxis(df, ordered_labels, colors, show_std_band=False)
# ===========================================================

from __future__ import annotations

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------------------------------------
# Defaults
# -----------------------------------------------------------

DEFAULT_EXCLUDE_LOCS: list[str] = []
DEFAULT_EXCLUDE_SUFFIXES: list[str] = []

SHOW_STD_BAND: bool = True  # toggle for regression band in absolute-error scatters


# -----------------------------------------------------------
# Build evaluation dataframe (filter + decorate)
# -----------------------------------------------------------
def build_eval_dataframe(
    predict_df: pd.DataFrame,
    class_defs: dict | None,
    *,
    exclude_locs: list[str] | None = None,
    exclude_suffixes: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str], dict]:
    """
    Return a filtered copy of predict_df with helper columns for plotting and summaries.

    Behavior:
      - Drops rows with NA in required columns.
      - Excludes rows with Loc ID in exclude_locs and Att_Suffix in exclude_suffixes.
      - Adds Diff_LA_c, Diff_LC_c (center placeholders; identical to Diff_*).
      - Maps CLASS -> CLASS_LABEL using class_defs[k]['name'] if provided.
      - Derives Abs_LA, Abs_LC as absolute errors.
      - Computes ordered_labels in first-appearance order and a tab10-based color map.

    Required columns in predict_df:
      'r_m', 'Diff_LA', 'Diff_LC', 'h_off_deg', 'Loc ID', 'CLASS', 'Att_Suffix'

    Returns:
      (df, ordered_labels, colors)
        df              : filtered/augmented DataFrame
        ordered_labels  : list of class display names in first-appearance order
        colors          : dict CLASS_LABEL -> RGBA color
    """
    # 1) Resolve exclusions
    exclude_locs = DEFAULT_EXCLUDE_LOCS if exclude_locs is None else exclude_locs
    exclude_suffixes = DEFAULT_EXCLUDE_SUFFIXES if exclude_suffixes is None else exclude_suffixes

    # 2) Validate columns and filter
    needed = ["r_m", "Diff_LA", "Diff_LC", "h_off_deg", "Loc ID", "CLASS", "Att_Suffix"]
    missing = [c for c in needed if c not in predict_df.columns]
    if missing:
        raise ValueError(f"predict_df missing columns: {missing}")

    df = (
        predict_df.copy()
        .dropna(subset=needed)
        .loc[
            (~predict_df["Loc ID"].isin(exclude_locs))
            & (~predict_df["Att_Suffix"].isin(exclude_suffixes))
        ]
        .reset_index(drop=True)
    )

    # 3) Error columns (centered placeholders kept identical to original)
    df["Diff_LA_c"] = df["Diff_LA"]
    df["Diff_LC_c"] = df["Diff_LC"]

    # 4) Human-readable class labels
    if class_defs is not None:
        id_to_name = {k: v.get("name", str(k)) for k, v in class_defs.items()}
        df["CLASS_LABEL"] = df["CLASS"].map(id_to_name).fillna(df["CLASS"].astype(str))
    else:
        df["CLASS_LABEL"] = df.get("CLASS_LABEL", df["CLASS"].astype(str))

    # 5) First-appearance class order and colors
    ordered_labels = list(dict.fromkeys(df["CLASS_LABEL"]))
    cmap = plt.get_cmap("tab10")
    colors = {name: cmap(i % cmap.N) for i, name in enumerate(ordered_labels)}

    # 6) Absolute errors
    df["Abs_LA"] = df["Diff_LA_c"].abs()
    df["Abs_LC"] = df["Diff_LC_c"].abs()

    return df, ordered_labels, colors


# -----------------------------------------------------------
# Tabulation: absolute-error summary table
# -----------------------------------------------------------
def summarize_abs_errors_by_class(
    df: pd.DataFrame,
    ordered_labels: list[str] | None = None,
    *,
    print_table: bool = True,
) -> pd.DataFrame:
    """
    Compute LA/LC absolute-error mean/std per class and overall; optionally print nicely.

    Rules
      - Uses columns Diff_LA_c and Diff_LC_c (assumed present).
      - If ordered_labels is provided, output is sorted in that order.

    Returns:
      DataFrame with columns:
        CLASS_LABEL, n, ae_LA_mean, ae_LA_std, ae_LC_mean, ae_LC_std
      plus a final row "All classes" with overall statistics.
    """
    # 1) Prepare abs-error columns (use temp names to match original printing code)
    tmp = df.copy()
    tmp["_AE_LA"] = tmp["Diff_LA_c"].abs()
    tmp["_AE_LC"] = tmp["Diff_LC_c"].abs()

    # 2) Aggregate by class
    agg = (
        tmp.groupby("CLASS_LABEL", as_index=False)
        .agg(
            n=("CLASS_LABEL", "size"),
            ae_LA_mean=("_AE_LA", "mean"),
            ae_LA_std=("_AE_LA", "std"),
            ae_LC_mean=("_AE_LC", "mean"),
            ae_LC_std=("_AE_LC", "std"),
        )
    )

    # 3) Reorder to match legend if available
    if ordered_labels is not None:
        order_map = {name: i for i, name in enumerate(ordered_labels)}
        agg["__order"] = agg["CLASS_LABEL"].map(order_map)
        agg = agg.sort_values("__order").drop(columns="__order")

    # 4) Overall row
    overall = pd.DataFrame(
        [{
            "CLASS_LABEL": "All classes",
            "n": len(tmp),
            "ae_LA_mean": tmp["_AE_LA"].mean(),
            "ae_LA_std": tmp["_AE_LA"].std(),
            "ae_LC_mean": tmp["_AE_LC"].mean(),
            "ae_LC_std": tmp["_AE_LC"].std(),
        }]
    )

    out = pd.concat([agg, overall], ignore_index=True)

    # 5) Optional pretty print (kept identical to original formatting)
    if print_table:
        header = "{:<20s} {:>5s} {:>20s} {:>20s}".format(
            "Class", "n", "|\\u0394L_A,eq| (dB)", "|\\u0394L_C,eq| (dB)"
        )
        print(header)
        for _, row in out.iterrows():
            la_str = (
                f"{row.ae_LA_mean:.2f} \u00B1 {row.ae_LA_std:.2f}"
                if pd.notna(row.ae_LA_std) else f"{row.ae_LA_mean:.2f}"
            )
            lc_str = (
                f"{row.ae_LC_mean:.2f} \u00B1 {row.ae_LC_std:.2f}"
                if pd.notna(row.ae_LC_std) else f"{row.ae_LC_mean:.2f}"
            )
            print(f"{row.CLASS_LABEL:<20s} {int(row.n):>5d} {la_str:>20s} {lc_str:>20s}")

    return out


# -----------------------------------------------------------
# Internal axis stylers (signed vs. absolute errors)
# -----------------------------------------------------------
def _style_axes(ax: plt.Axes, *, is_bottom: bool = False) -> None:
    """
    Style for signed-error panels: 0-line, +-3 dB band, y-limits, thicker ticks.
    """
    ax.axhline(0, linestyle="--", color="gray", linewidth=1)
    ax.axhspan(-3, 3, color="red", alpha=0.10)
    ax.set_ylim(-9, 9)
    ax.set_yticks(np.arange(-12, 13, 3))
    ax.tick_params(axis="both", which="major", labelsize=13, length=6, width=1.2)
    ax.tick_params(axis="both", which="minor", length=3.5, width=1.0)
    if not is_bottom:
        ax.tick_params(axis="x", labelsize=12)


def _style_axes_abs(ax: plt.Axes, *, is_bottom: bool = False) -> None:
    """
    Style for absolute-error panels: 0..3 dB band, 0..12 y-range.
    """
    ax.axhline(0, linestyle="-", color="gray", linewidth=1)
    ax.axhspan(0, 3, color="red", alpha=0.10)
    ax.set_ylim(0, 12)
    ax.set_yticks(np.arange(0, 13, 3))
    ax.tick_params(axis="both", which="major", labelsize=13, length=6, width=1.2)
    ax.tick_params(axis="both", which="minor", length=3.5, width=1.0)
    if not is_bottom:
        ax.tick_params(axis="x", labelsize=12)


def _add_linear_fit(ax: plt.Axes, x: np.ndarray, y: np.ndarray, *, show_band: bool = SHOW_STD_BAND) -> None:
    """
    Draw global linear regression with optional +-1 sigma band and R^2 annotation.
    """
    # 1) Clean finite points
    x = np.asarray(x); y = np.asarray(y)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]; y = y[mask]
    if x.size < 2:
        return

    # 2) Fit and predicted line
    m, b = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 200)
    ys = m * xs + b

    # 3) Residual spread and R^2
    resid = y - (m * x + b)
    sigma = resid.std(ddof=1) if resid.size > 1 else 0.0
    ss_res = np.sum(resid**2)
    ss_tot = np.sum((y - y.mean())**2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    # 4) Draw
    ax.plot(xs, ys, lw=2, color="gray", label="_nolegend_")
    if show_band and sigma > 0:
        ax.fill_between(xs, ys - sigma, ys + sigma, alpha=0.15, color="gray")

    ax.text(
        0.98, 0.98,
        f"y = {m:.3f}x + {b:.2f}\n$R^2$ = {r2:.3f}",
        transform=ax.transAxes, va="top", ha="right", fontsize=11,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.75, edgecolor="none"),
    )


# -----------------------------------------------------------
# Plots: signed error vs. distance
# -----------------------------------------------------------
def plot_error_vs_distance(
    df: pd.DataFrame,
    ordered_labels: list[str],
    colors: dict,
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """
    Scatter panels of signed errors vs. receiver distance r (m), split by A/C.

    Returns: (fig, (ax1, ax2))
    """
    # 1) Create figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10), sharex=True)
    _style_axes(ax1); _style_axes(ax2, is_bottom=True)

    # 2) Scatter per class
    for lbl in ordered_labels:
        grp = df[df["CLASS_LABEL"] == lbl]
        ax1.scatter(grp["r_m"], grp["Diff_LA_c"], color=colors[lbl], label=lbl, edgecolor="k")
        ax2.scatter(grp["r_m"], grp["Diff_LC_c"], color=colors[lbl], label=lbl, edgecolor="k")

    # 3) Labels, legend, layout
    ax1.set_ylabel(r"$L_{\mathrm{A,eq}}$ (dB)", fontsize=14)
    ax2.set_ylabel(r"$L_{\mathrm{C,eq}}$ (dB)", fontsize=14)
    ax2.set_xlabel(r"Receiver distance $r$ (m)", fontsize=14)

    handles, labels = ax1.get_legend_handles_labels()
    ax1.legend(
        handles, labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        fontsize=13,
        markerscale=1.8,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig, (ax1, ax2)


# -----------------------------------------------------------
# Plots: signed error vs. off-axis angle
# -----------------------------------------------------------
def plot_error_vs_offaxis(
    df: pd.DataFrame,
    ordered_labels: list[str],
    colors: dict,
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """
    Scatter panels of signed errors vs. |off-axis angle| (deg), split by A/C.

    Returns: (fig, (ax1, ax2))
    """
    # 1) Create figure
    fig, (bx1, bx2) = plt.subplots(2, 1, figsize=(8, 12), sharex=True)
    _style_axes(bx1); _style_axes(bx2, is_bottom=True)

    # 2) Scatter per class
    for lbl in ordered_labels:
        grp = df[df["CLASS_LABEL"] == lbl]
        x_abs = grp["h_off_deg"].abs()
        bx1.scatter(x_abs, grp["Diff_LA_c"], color=colors[lbl], label=lbl, edgecolor="k")
        bx2.scatter(x_abs, grp["Diff_LC_c"], color=colors[lbl], label=lbl, edgecolor="k")

    # 3) Labels, legend, layout
    bx1.set_ylabel(r"$L_{\mathrm{A,eq}}$ (dB)", fontsize=14)
    bx2.set_ylabel(r"$L_{\mathrm{C,eq}}$ (dB)", fontsize=14)
    bx2.set_xlabel(r"Off-axis receiver position ($^\circ$)", fontsize=14)

    handles2, labels2 = bx1.get_legend_handles_labels()
    bx1.legend(
        handles2, labels2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        fontsize=13,
        markerscale=1.8,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig, (bx1, bx2)


# -----------------------------------------------------------
# Plots: absolute error vs. distance (with optional regression)
# -----------------------------------------------------------
def plot_abs_error_vs_distance(
    df: pd.DataFrame,
    ordered_labels: list[str],
    colors: dict,
    *,
    show_std_band: bool = SHOW_STD_BAND,
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """
    Scatter panels of absolute errors vs. distance; draws global linear fit and R^2.
    """
    # 1) Create figure
    fig, (ax1a, ax2a) = plt.subplots(2, 1, figsize=(8, 10), sharex=True)
    _style_axes_abs(ax1a); _style_axes_abs(ax2a, is_bottom=True)

    # 2) Scatter per class
    for lbl in ordered_labels:
        grp = df[df["CLASS_LABEL"] == lbl]
        ax1a.scatter(grp["r_m"], grp["Abs_LA"], color=colors[lbl], label=lbl, edgecolor="k")
        ax2a.scatter(grp["r_m"], grp["Abs_LC"], color=colors[lbl], label=lbl, edgecolor="k")

    # 3) Global fit across all points
    _add_linear_fit(ax1a, df["r_m"].values, df["Abs_LA"].values, show_band=show_std_band)
    _add_linear_fit(ax2a, df["r_m"].values, df["Abs_LC"].values, show_band=show_std_band)

    # 4) Labels, legend, layout
    ax1a.set_ylabel(r"$|\Delta L_{\mathrm{A,eq}}|$ (dB)", fontsize=14)
    ax2a.set_ylabel(r"$|\Delta L_{\mathrm{C,eq}}|$ (dB)", fontsize=14)
    ax2a.set_xlabel(r"Receiver distance $r$ (m)", fontsize=14)

    handles_abs, labels_abs = ax1a.get_legend_handles_labels()
    ax1a.legend(
        handles_abs, labels_abs,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        fontsize=13,
        markerscale=1.8,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig, (ax1a, ax2a)


# -----------------------------------------------------------
# Plots: absolute error vs. off-axis angle (with optional regression)
# -----------------------------------------------------------
def plot_abs_error_vs_offaxis(
    df: pd.DataFrame,
    ordered_labels: list[str],
    colors: dict,
    *,
    show_std_band: bool = SHOW_STD_BAND,
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """
    Scatter panels of absolute errors vs. |off-axis angle|; draws global fit and R^2.
    """
    # 1) Create figure
    fig, (bx1a, bx2a) = plt.subplots(2, 1, figsize=(8, 12), sharex=True)
    _style_axes_abs(bx1a); _style_axes_abs(bx2a, is_bottom=True)

    # 2) Scatter per class
    for lbl in ordered_labels:
        grp = df[df["CLASS_LABEL"] == lbl]
        x_abs = grp["h_off_deg"].abs()
        bx1a.scatter(x_abs, grp["Abs_LA"], color=colors[lbl], label=lbl, edgecolor="k")
        bx2a.scatter(x_abs, grp["Abs_LC"], color=colors[lbl], label=lbl, edgecolor="k")

    # 3) Global fit across all points
    x_all_off = df["h_off_deg"].abs().values
    _add_linear_fit(bx1a, x_all_off, df["Abs_LA"].values, show_band=show_std_band)
    _add_linear_fit(bx2a, x_all_off, df["Abs_LC"].values, show_band=show_std_band)

    # 4) Labels, legend, layout
    bx1a.set_ylabel(r"$|\Delta L_{\mathrm{A,eq}}|$ (dB)", fontsize=14)
    bx2a.set_ylabel(r"$|\Delta L_{\mathrm{C,eq}}|$ (dB)", fontsize=14)
    bx2a.set_xlabel(r"Off-axis receiver position ($^\circ$)", fontsize=14)

    handles2_abs, labels2_abs = bx1a.get_legend_handles_labels()
    bx1a.legend(
        handles2_abs, labels2_abs,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        fontsize=13,
        markerscale=1.8,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig, (bx1a, bx2a)


# -----------------------------------------------------------
# Natural sort key (kept from original; not used by default)
# -----------------------------------------------------------
def natural_sort_key_tuple(s: object) -> tuple:
    """
    Return a tuple for natural sorting; hashable and safe for pandas.
    """
    parts = re.split(r"(\d+)", str(s))
    return tuple(int(p) if p.isdigit() else p.lower() for p in parts)


# -----------------------------------------------------------
# Bars: measured vs predicted per observation, grouped by class
# -----------------------------------------------------------
def plot_abs_bars_by_class(
    df: pd.DataFrame,
    class_defs: dict | None = None,
    *,
    class_col: str = "CLASS",
    label_col: str = "Label",
    measured_cols: tuple[str, str] = ("LAeq_att", "LCeq_att"),
    predicted_cols: tuple[str, str] = ("Est_LA", "Est_LC"),
    loc_col: str = "Loc ID",
    suffix_col: str = "Att_Suffix",
    exclude_locs: list[str] | None = None,
    exclude_suffixes: list[str] | None = None,
    figsize_per_obs: float = 0.28,
    min_fig_width: float = 12.0,
    max_fig_width: float = 34.0,
    fig_height: float = 9.5,
    rotate_xticks: int = 70,
    show_class_bands: bool = True,
    bar_width: float = 0.36,
    class_gap: float = 1.0,
    ygrid: bool = True,
    show_xticks_on_both: bool = True,
    legend_top_margin: float = 0.90,
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """
    Draw per-observation bars for measured vs. predicted LA/LC, grouped by CLASS.

    Rules
      - Preserves original row order inside each class (no sorting).
      - Optional exclusion by Loc ID and Att_Suffix.
      - Adds light class-colored spans behind groups.
      - Legend shows a stacked pair (Measured/Predicted) for each class.

    Returns:
      (fig, (ax_la, ax_lc))
    """
    from matplotlib.patches import Patch

    # 1) Exclusions, validation
    exclude_locs = exclude_locs or []
    exclude_suffixes = exclude_suffixes or []

    needed = [class_col, label_col,
              measured_cols[0], predicted_cols[0],
              measured_cols[1], predicted_cols[1]]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in df: {missing}")

    # 2) Filter and NA-drop
    d = df.copy()
    if loc_col in d.columns and exclude_locs:
        d = d[~d[loc_col].isin(exclude_locs)]
    if suffix_col in d.columns and exclude_suffixes:
        d = d[~d[suffix_col].isin(exclude_suffixes)]

    d = d.dropna(subset=[
        class_col, label_col,
        measured_cols[0], predicted_cols[0],
        measured_cols[1], predicted_cols[1]
    ]).reset_index(drop=True)
    if d.empty:
        raise ValueError("No data left after filtering/NA removal.")

    # 3) Class labels (first-appearance order)
    if class_defs is not None:
        id_to_name = {k: v.get("name", str(k)) for k, v in class_defs.items()}
        d["CLASS_LABEL"] = d[class_col].map(id_to_name).fillna(d[class_col].astype(str))
    else:
        d["CLASS_LABEL"] = d.get("CLASS_LABEL", d[class_col].astype(str))
    ordered_labels = list(dict.fromkeys(d["CLASS_LABEL"].tolist()))

    # 4) Figure sizing and colors
    n_obs = len(d)
    fig_w = min(max(min_fig_width, n_obs * figsize_per_obs), max_fig_width)
    fig, (ax_la, ax_lc) = plt.subplots(2, 1, figsize=(fig_w, fig_height), sharex=True)

    cmap = plt.get_cmap("tab10")
    class_colors = {name: cmap(i % cmap.N) for i, name in enumerate(ordered_labels)}
    meas_alpha, pred_alpha = 0.35, 0.90

    # 5) X positions and spans per class (preserve original order)
    x_positions: dict[int, float] = {}
    xticklabels: list[str] = []
    tick_positions: list[float] = []
    spans: list[tuple[int, int, str]] = []

    x = 0
    for clab in ordered_labels:
        g = d[d["CLASS_LABEL"] == clab]
        if g.empty:
            continue
        xs = list(range(x, x + len(g)))
        for xi, ridx in zip(xs, g.index):
            x_positions[ridx] = xi
            tick_positions.append(xi)
            xticklabels.append(str(g.loc[ridx, label_col]))
        spans.append((x, x + len(g) - 1, clab))
        x += len(g) + int(class_gap)

    # 6) Draw helper
    def _draw_panel(ax: plt.Axes, meas_col: str, pred_col: str, y_label: str) -> None:
        if show_class_bands:
            for start, end, clab in spans:
                ax.axvspan(start - 0.5, end + 0.5, color=class_colors[clab], alpha=0.06, lw=0)
        for clab in ordered_labels:
            g = d[d["CLASS_LABEL"] == clab]
            if g.empty:
                continue
            color = class_colors[clab]
            xs = np.array([x_positions[i] for i in g.index], dtype=float)
            ax.bar(xs - bar_width/2, g[meas_col], width=bar_width,
                   facecolor=color, edgecolor="k", alpha=meas_alpha, linewidth=0.6)
            ax.bar(xs + bar_width/2, g[pred_col], width=bar_width,
                   facecolor=color, edgecolor="k", alpha=pred_alpha, linewidth=0.6)
        ax.axhline(0, color="gray", lw=1, ls="--")
        if ygrid:
            ax.grid(axis="y", alpha=0.25)
        ax.set_ylabel(y_label)

    # 7) Draw panels
    _draw_panel(ax_la, measured_cols[0], predicted_cols[0], r"$L_{\mathrm{A,eq}}$ (dB)")
    _draw_panel(ax_lc, measured_cols[1], predicted_cols[1], r"$L_{\mathrm{C,eq}}$ (dB)")

    # 8) Shared ticks and labels
    for ax in (ax_la, ax_lc):
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(xticklabels, rotation=rotate_xticks, ha="right")
        if show_xticks_on_both:
            ax.tick_params(labelbottom=True)

    # 9) Header labels on top panel
    ymax_la = ax_la.get_ylim()[1]
    for start, end, clab in spans:
        mid = (start + end) / 2.0
        ax_la.text(mid, ymax_la, clab, ha="center", va="bottom",
                   fontsize=10, color=class_colors[clab])

    # 10) Legend: two rows per class
    legend_handles, legend_labels = [], []
    for clab in ordered_labels:
        c = class_colors[clab]
        legend_handles += [
            Patch(facecolor=c, edgecolor="k", alpha=meas_alpha),
            Patch(facecolor=c, edgecolor="k", alpha=pred_alpha),
        ]
        legend_labels += [f"{clab}: Measured", f"{clab}: Predicted"]

    fig.legend(
        legend_handles, legend_labels,
        loc="upper center", bbox_to_anchor=(0.5, 0.985),
        ncol=len(ordered_labels), frameon=False,
    )

    # 11) Layout with extra headroom for legend
    fig.tight_layout(rect=(0, 0, 1, legend_top_margin))
    return fig, (ax_la, ax_lc)