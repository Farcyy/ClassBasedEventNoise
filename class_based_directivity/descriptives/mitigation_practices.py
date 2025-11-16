# ===========================================================
# plot_mitigation_practices.py
# -----------------------------------------------------------
# Purpose
#   Clean, notebook-friendly plotting utilities for:
#     (1) Polychoric correlation matrix + heatmap (Likert)
#     (2) Global Likert distribution per item (single-group)
#     (3) Binarized Yes/No group comparison bars
#     (4) Stacked Likert/ordinal comparisons across a binary target
#
# Design
#   - Outputs match the previous script visually and numerically.
#   - Small, well-documented functions; no execution on import.
#   - Concise prints; ASCII only.
#
# Accessors to call from notebooks
#   - plot_practices_heatmap(df, practice_items, labels)
#   - plot_practices_stacked(df, practice_items, labels, var_labels=None)
# ===========================================================
from __future__ import annotations

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.ticker import MultipleLocator, FuncFormatter, PercentFormatter
from matplotlib.patches import Rectangle
from typing import Sequence, Mapping, Optional

# -----------------------------------------------------------
# Patch semopy.polycorr for SciPy >= 2.0
# -----------------------------------------------------------
def patch_semopy_for_scipy20() -> bool:
    """
    Patch semopy.polycorr.bivariate_cdf when SciPy >= 2.0 removed mvnun.

    Returns
    -------
    bool
        True if patched; False if not necessary.
    """
    try:
        # 1) Old path (SciPy < 2.0)
        from scipy.stats import mvn  # type: ignore
        _ = mvn.mvnun
        return False
    except Exception:
        # 2) New path via multivariate_normal
        from scipy.stats import multivariate_normal
        import semopy.polycorr as _pc

        def _rect_prob(lower, upper, corr, means=(0.0, 0.0), var=(1.0, 1.0)):
            cov = np.array([[var[0], corr], [corr, var[1]]], dtype=float)
            mv = multivariate_normal(mean=means, cov=cov)
            lower = np.asarray(lower, float)
            upper = np.asarray(upper, float)
            # Inclusion-exclusion for rectangle [lower, upper]
            return float(
                mv.cdf(upper)
                - mv.cdf([lower[0], upper[1]])
                - mv.cdf([upper[0], lower[1]])
                + mv.cdf(lower)
            )

        _pc.bivariate_cdf = _rect_prob
        return True

# Apply patch once on import to mirror original behavior
_PATCHED = patch_semopy_for_scipy20()

from semopy.polycorr import hetcor  # after patch if any

# -----------------------------------------------------------
# Pairwise polychoric fallback (when no complete cases exist)
# -----------------------------------------------------------

def _polychoric_pairwise(
    Xnum: pd.DataFrame,
    cols: Sequence[str],
    *,
    nearest: bool = True,
) -> pd.DataFrame:
    """
    Compute a polychoric correlation matrix via pairwise deletion.
    Rules
    -----
    - Operates on a numeric, rounded DataFrame `Xnum` with original columns.
    - For each (i, j), drop rows where either column is NaN; if fewer than 2
      rows or fewer than 2 distinct values in either column, set NaN.
    - Uses semopy.polycorr.hetcor on the 2-column matrix; stores off-diagonal.
    """
    p = len(cols)
    R = np.eye(p, dtype=float)
    for a in range(p):
        for b in range(a + 1, p):
            cA, cB = cols[a], cols[b]
            sub = Xnum[[cA, cB]].dropna(how="any")
            if sub.shape[0] < 2:
                r = np.nan
            else:
                if sub[cA].nunique() < 2 or sub[cB].nunique() < 2:
                    r = np.nan
                else:
                    arr = sub.to_numpy(dtype=float)
                    try:
                        r2 = hetcor(arr, ords=[0, 1], nearest=nearest)
                        r = float(r2[0, 1])
                    except Exception:
                        r = np.nan
            R[a, b] = R[b, a] = r
    return pd.DataFrame(R, index=cols, columns=cols)


def polychoric_semopy(
    df: pd.DataFrame,
    cols: Sequence[str],
    *,
    nearest: bool = True,
    impute_mode: bool = False,
) -> pd.DataFrame:
    """
    Compute polychoric correlation matrix for ordinal columns `cols`.

    Behavior
    --------
    - Coerces to numeric and rounds to nearest integer level.
    - impute_mode=False -> listwise deletion; True -> per-column mode fill.
    - Ensures each variable has >= 2 distinct levels.

    Returns
    -------
    DataFrame (p x p)
        Polychoric correlations with index/columns = `cols`.
    """
    # 1) Coerce and round
    X0 = df[list(cols)].apply(pd.to_numeric, errors="coerce").round()

    # 2) Handle missing (listwise or mode-impute)
    if impute_mode:
        X = X0.copy()
        for c in X.columns:
            if X[c].isna().any():
                mode_vals = X[c].dropna().mode()
                if len(mode_vals):
                    X[c] = X[c].fillna(mode_vals.iloc[0])
        X = X.dropna(how="any")
    else:
        X = X0.dropna(how="any")

    # 2b) If no complete rows remain, fall back to pairwise polychorics
    if X.shape[0] == 0:
        print("polychoric_semopy: no complete cases; using pairwise correlations.")
        return _polychoric_pairwise(X0, cols, nearest=nearest)

    # 3) Guard: at least 2 distinct levels (with complete rows present)
    bad = [c for c in X.columns if X[c].nunique() < 2]
    if bad:
        raise ValueError(f"Variables with <2 distinct levels: {bad}")

    # 4) Polychoric via semopy
    arr = X.to_numpy(dtype=float)
    ord_idx = list(range(arr.shape[1]))
    R = hetcor(arr, ords=ord_idx, nearest=nearest)
    return pd.DataFrame(R, index=cols, columns=cols)


def plot_practices_heatmap(
    df: pd.DataFrame,
    practice_items: Sequence[str],
    labels: Mapping[str, str],
    *,
    nearest: bool = True,
    impute_mode: bool = False,
):
    """
    Compute polychoric matrix and draw the heatmap for an ordered list
    of practice items (PRACTICE_ITEMS). No separate `order` is needed.

    Parameters
    ----------
    df : DataFrame
        Source table containing PRACTICE_ITEMS as columns.
    practice_items : Sequence[str]
        Ordered item names; also used for plot ordering.
    labels : Mapping[str, str]
        Item -> human-readable label.
    nearest : bool
        Clamp correlations to nearest positive semi-definite values (semopy option).
    impute_mode : bool
        If True, impute per-column mode; else listwise deletion.

    Returns
    -------
    (fig, R, R_ord)
        Figure, full matrix, and the ordered matrix (matches `practice_items`).
    """
    # 1) Polychoric matrix
    R = polychoric_semopy(df, practice_items, nearest=nearest, impute_mode=impute_mode)

    # 2) Order strictly by `practice_items`
    practice_items = list(practice_items)
    R_ord = R.loc[practice_items, practice_items]

    # 3) Split long labels at first space
    def _split_label(s: str) -> str:
        parts = str(s).split(" ", 1)
        return parts[0] + ("\n" + parts[1] if len(parts) == 2 else "")

    split_labels = [_split_label(labels.get(c, c)) for c in practice_items]

    # 4) Plot
    v = 0.9
    norm = mcolors.TwoSlopeNorm(vmin=-v, vcenter=0.0, vmax=v)

    fig, ax = plt.subplots(figsize=(6, 6))
    cax = ax.matshow(R_ord, cmap="RdBu_r", norm=norm)
    cb = fig.colorbar(cax, fraction=0.046, pad=0.04, extend="both")
    cb.set_ticks(np.arange(-v, v + 1e-9, 0.1))
    cb.ax.tick_params(labelsize=8)

    ax.set_xticks(range(len(practice_items)))
    ax.set_xticklabels(split_labels, rotation=60, ha="center", va="bottom", fontsize=9)
    ax.set_yticks(range(len(practice_items)))
    ax.set_yticklabels(split_labels, fontsize=9, va="center")

    for i in range(len(practice_items)):
        for j in range(len(practice_items)):
            if i == j:
                continue
            val = R_ord.iloc[i, j]
            try:
                r_val = float(val)
            except Exception:
                r_val = np.nan
            if not np.isfinite(r_val):
                continue
            text_color = "white" if abs(r_val) >= 0.6 else "black"
            ax.text(
                j,
                i,
                f"{r_val:.2f}",
                va="center",
                ha="center",
                color=text_color,
                fontsize=8,
                fontweight="bold" if text_color == "white" else "normal",
            )

    plt.tight_layout()
    return fig, R, R_ord


# ===========================================================
# 2) Global Likert distribution per item (single-group)
# ===========================================================
LIK5 = {"never": 1, "rarely": 2, "sometimes": 3, "often": 4, "always": 5}
LIK7 = {
    "strongly disagree": 1,
    "disagree": 2,
    "somewhat disagree": 3,
    "neutral": 4,
    "somewhat agree": 5,
    "agree": 6,
    "strongly agree": 7,
}

def _norm_text(x) -> str:
    return str(x).strip().lower() if pd.notna(x) else ""

def coerce_likert_auto(s: pd.Series) -> pd.Series:
    """
    Coerce a series to numeric Likert levels (float) using simple heuristics.
    - If >=60% numeric: keep numeric.
    - Else try 5-pt text map; else 7-pt.
    """
    # 1) Numeric path
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().sum() >= 0.6 * s.notna().sum():
        return num.astype(float)
    # 2) 5-pt
    m = s.map(lambda v: LIK5.get(_norm_text(v), np.nan))
    if m.notna().sum() >= 0.6 * s.notna().sum():
        return m.astype(float)
    # 3) 7-pt
    m = s.map(lambda v: LIK7.get(_norm_text(v), np.nan))
    return m.astype(float)

def _first_mapping_codes(order: Sequence[str], var_labels: Mapping[str, Mapping]) -> Optional[list]:
    """
    Return the first available numeric code list from var_labels that matches `order`.
    """
    for v in order:
        lab_map = var_labels.get(v)
        if isinstance(lab_map, Mapping) and len(lab_map):
            try:
                return sorted(lab_map.keys(), key=lambda k: float(k))
            except Exception:
                pass
    return None

def plot_practices_stacked(
    df: pd.DataFrame,
    practice_items: Sequence[str],
    labels: Mapping[str, str],
    *,
    var_labels: Optional[Mapping[str, Mapping]] = None,
):
    """
    Horizontal stacked proportion chart per item across Likert categories.
    Uses the ordered `practice_items` (PRACTICE_ITEMS) directly; no `order` arg.

    Returns
    -------
    (fig, prop)
        Figure and proportion table (rows=items, cols=categories).
    """
    from matplotlib import cm, ticker as _ticker

    # 1) Prepare categories robustly (text or numeric inputs)
    var_labels = var_labels or {}
    practice_items = list(practice_items)

    # Coerce each column individually using the shared helper
    coerced = {}
    for v in practice_items:
        if v in df.columns:
            coerced[v] = coerce_likert_auto(df[v])
        else:
            coerced[v] = pd.Series(dtype=float)

    # Determine global category codes
    global_codes = _first_mapping_codes(practice_items, var_labels)
    if global_codes is None:
        # Collect codes found after coercion
        codes_found = set()
        for v in practice_items:
            s = pd.to_numeric(coerced.get(v, pd.Series(dtype=float)), errors="coerce")
            codes_found.update([int(x) for x in s.dropna().unique()])
        global_codes = sorted(codes_found) if codes_found else [1, 2, 3, 4, 5]

    def code_to_label(code):
        # Try to fetch a human label from any var's map; fall back to the code
        for v in practice_items:
            lab = var_labels.get(v)
            if isinstance(lab, Mapping) and len(lab):
                if code in lab:
                    return str(lab[code])
                try:
                    ci = int(code)
                    if ci in lab:
                        return str(lab[ci])
                except Exception:
                    pass
                try:
                    cf = float(code)
                    if cf in lab:
                        return str(lab[cf])
                except Exception:
                    pass
        try:
            c = float(code)
            return str(int(c)) if c.is_integer() else str(code)
        except Exception:
            return str(code)

    cat_labels = [code_to_label(c) for c in global_codes]

    # 2) Proportions and counts per item
    prop = pd.DataFrame(0.0, index=practice_items, columns=cat_labels)
    counts = pd.DataFrame(0.0, index=practice_items, columns=cat_labels)
    for v in practice_items:
        s_num = coerced.get(v, pd.Series(dtype=float)).dropna()
        if s_num.empty:
            continue
        if v in var_labels and isinstance(var_labels[v], Mapping):
            lab_map = var_labels[v]
            lab_series = s_num.map(lambda z: lab_map.get(z, code_to_label(z)))
        else:
            lab_series = s_num.map(code_to_label)
        vc_prop = lab_series.value_counts(normalize=True).reindex(cat_labels, fill_value=0.0)
        vc_cnt  = lab_series.value_counts(normalize=False).reindex(cat_labels, fill_value=0)
        prop.loc[v, :] = vc_prop.values
        counts.loc[v, :] = vc_cnt.values

    # 3) Plot
    prop_plot = prop.reindex(practice_items[::-1])
    counts_plot = counts.reindex(practice_items[::-1])
    fig, ax = plt.subplots(figsize=(8, 5.8))

    blues = cm.get_cmap("Blues")
    cols = [blues(x) for x in np.linspace(0.35, 0.95, prop_plot.shape[1])]
    darkest_idx = len(cols) - 1
    second_darkest_idx = len(cols) - 2

    ypos = np.arange(len(prop_plot.index))
    left = np.zeros(len(prop_plot.index))
    LABEL_MIN_WIDTH = 4.0

    for j, (lbl, color) in enumerate(zip(prop_plot.columns, cols)):
        vals_pct = prop_plot[lbl].to_numpy(float) * 100.0
        cnts = counts_plot[lbl].to_numpy(float)
        bars = ax.barh(ypos, vals_pct, left=left, label=lbl, color=color, edgecolor="none")
        for rect, v, c in zip(bars, vals_pct, cnts):
            if v >= LABEL_MIN_WIDTH:
                cx = rect.get_x() + rect.get_width() / 2.0
                cy = rect.get_y() + rect.get_height() / 2.0
                if j in (darkest_idx, second_darkest_idx):
                    ax.text(cx, cy, f"{v:.0f}%\n(n={int(c)})", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
                else:
                    ax.text(cx, cy, f"{v:.0f}%\n(n={int(c)})", ha="center", va="center", fontsize=8, color="#1a1a1a")
        left += vals_pct

    def _split2(s: str) -> str:
        p = s.split(" ", 1)
        return p[0] + ("\n" + p[1] if len(p) == 2 else "")

    ax.set_yticks(ypos)
    ax.set_yticklabels([_split2(labels.get(v, v)) for v in prop_plot.index], fontsize=9, va="center")
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_locator(_ticker.MultipleLocator(10))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="x", which="major", linestyle="--", linewidth=0.6, alpha=0.6)
    ax.set_xlabel(None)

    # Legend above plot, spanning full width
    leg = ax.legend(
        title="Frequency",
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
        ncol=len(prop_plot.columns),
        frameon=True,
        fancybox=True,
        framealpha=1.0,
        fontsize=9,
        title_fontsize=10,
    )
    frame = leg.get_frame()
    frame.set_edgecolor("0.3")
    frame.set_linewidth(0.8)
    frame.set_facecolor("white")

    plt.tight_layout()
    return fig, prop


# ===========================================================
# 3) Binary target helpers and visuals
# ===========================================================
RED_BASE   = "#b91c1c"  # No
GREEN_BASE = "#15803d"  # Yes
WHITE      = "#ffffff"

def coerce_yesno_12(series: pd.Series) -> pd.Series:
    """
    Normalize a Yes/No series from 2/1, 1/0, or string variants to {Yes, No}.
    """
    s_num = pd.to_numeric(series, errors="coerce")
    if s_num.notna().any():
        vals = set(pd.unique(s_num.dropna()))
        if vals <= {1, 2}:
            return s_num.map({2: "Yes", 1: "No"}).astype("category")
        if vals <= {0, 1}:
            return s_num.map({1: "Yes", 0: "No"}).astype("category")
    return (
        series.astype(str).str.strip().str.lower()
        .map({"2": "Yes", "1": "No", "0": "No", "yes": "Yes", "no": "No", "ja": "Yes", "nein": "No"})
        .astype("category")
    )

def prep_target(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """
    Ensure df[target] exists and is normalized to {Yes, No}. Drops other rows.
    """
    df = df.copy()
    if target not in df and f"{target}_labels" in df:
        df[target] = df[f"{target}_labels"]
    df[target] = coerce_yesno_12(df[target])
    return df[df[target].isin(["Yes", "No"])]

def _blend_with_white(hex_color: str, t: float) -> str:
    t = float(np.clip(t, 0, 1))
    c0 = mcolors.to_rgb(WHITE)
    c1 = mcolors.to_rgb(hex_color)
    rgb = tuple((1 - t) * c0[i] + t * c1[i] for i in range(3))
    return mcolors.to_hex(rgb)

def seq_from_base(base_hex: str, n: int) -> list[str]:
    if n <= 1:
        return [_blend_with_white(base_hex, 0.85)]
    return [_blend_with_white(base_hex, 0.2 + 0.75 * (i / (n - 1))) for i in range(n)]

def _intensity_from_diff_log(d: float, maxd: float, k: float = 0.25) -> float:
    if not np.isfinite(d) or maxd <= 0:
        return 0.2
    x = abs(d) / maxd
    t = np.log1p(k * x) / np.log1p(k)
    return 0.2 + 0.8 * float(np.clip(t, 0, 1))

# Canonical label orders
PRACTICE_CATS = ["Never", "Rarely", "Sometimes", "Often", "Always"]
PROF_CATS     = ["Voluntary", "Part-Time", "Full-Time"]
FREQ_CATS     = [
    "Irregularly",
    "At least once per quarter (every 3 months)",
    "At least once per season (~April-October)",
    "At least once per month",
    "At least once a week",
]
AUDIENCE_CATS = [
    "Less than 100",
    "101-200",
    "201-300",
    "301-400",
    "More than 400",
]

def norm_practice_label(x):
    t = _norm_text(x)
    if t.isdigit():
        i = int(t)
        if 1 <= i <= 5:
            return PRACTICE_CATS[i - 1]
    for k, v in {"never": "Never", "rare": "Rarely", "some": "Sometimes", "often": "Often", "always": "Always"}.items():
        if k in t:
            return v
    return np.nan

def norm_prof_label(x):
    t = _norm_text(x)
    if "full" in t:
        return "Full-Time"
    if "part" in t:
        return "Part-Time"
    if "volunt" in t:
        return "Voluntary"
    return np.nan

def norm_freq_label(x):
    t = _norm_text(x)
    if "week" in t:
        return "At least once a week"
    if "month" in t:
        return "At least once per month"
    if "season" in t or "april" in t or "october" in t:
        return "At least once per season (~April-October)"
    if "quarter" in t or "3 month" in t or "3-month" in t:
        return "At least once per quarter (every 3 months)"
    if "irreg" in t:
        return "Irregularly"
    if t.isdigit():
        i = int(t)
        if 1 <= i <= 5:
            return FREQ_CATS[i - 1]
    return np.nan

_AUDIENCE_COLLAPSE = {
    "Less than 50": "Less than 100",
    "51-75": "Less than 100",
    "76-100": "Less than 100",
    "101-150": "101-200",
    "151-200": "101-200",
    "201-250": "201-300",
    "251-300": "201-300",
    "301-350": "301-400",
    "351-400": "301-400",
}

def norm_audience_label(x):
    """
    Normalize audience labels to AUDIENCE_CATS using parsing rules.
    """
    t = _norm_text(x)
    if not t:
        return np.nan

    # Direct 5-bin match
    for c in AUDIENCE_CATS:
        if c.lower() == t:
            return c

    # Collapse from 9-bin labels
    for k, v in _AUDIENCE_COLLAPSE.items():
        if k.lower() == t:
            return v

    # Ranges with any dash
    dash = r"[–—-]"
    m = re.fullmatch(rf"\s*(\d+)\s*{dash}\s*(\d+)\s*", t)
    if m:
        lo, hi = sorted(map(int, m.groups()))
        if hi < 100:
            return "Less than 100"
        if hi <= 200:
            return "101-200"
        if hi <= 300:
            return "201-300"
        if hi <= 400:
            return "301-400"
        return "More than 400"

    return np.nan

def distribution_table(
    df: pd.DataFrame,
    var: str,
    target: str,
    *,
    categories: Optional[Sequence] = None,
    use_labels: bool = False,
    labels_normalizer=None,
) -> pd.DataFrame:
    """
    Return a 2xK percentage table for groups {No, Yes} over categories.
    - If use_labels=True and `<var>_labels` exists, normalize labels first.
    - Drops 'other' labels and NaN before counting.
    """
    if use_labels and f"{var}_labels" in df.columns:
        s = df[f"{var}_labels"].astype("string")
        if labels_normalizer is not None:
            s = s.map(labels_normalizer)
        s = s.where(s.str.lower() != "other", np.nan)
        cats = [c for c in s.dropna().unique().tolist()] if categories is None else list(categories)
    else:
        s = coerce_likert_auto(df[var])
        if categories is None:
            kmax = int(np.nanmax(s)) if np.isfinite(np.nanmax(s)) else 5
            cats = list(range(1, (5 if kmax <= 5 else 7) + 1))
        else:
            cats = list(categories)

    rows = {}
    for grp in ["No", "Yes"]:
        vals = s[df[target] == grp]
        denom = vals.notna().sum()
        row = {}
        if denom == 0:
            for c in cats:
                row[c] = np.nan
        else:
            if use_labels:
                counts = vals.value_counts()
                for c in cats:
                    row[c] = 100 * counts.get(c, 0) / denom
            else:
                for c in cats:
                    row[c] = 100 * float((vals == c).sum()) / denom
        rows[grp] = row

    out = pd.DataFrame(rows).T
    return out.reindex(columns=cats)

def _fmt_mirrored_percent(x, pos):
    try:
        return f"{int(abs(x))}"
    except Exception:
        return ""

def calc_binarized_table(df: pd.DataFrame, target: str, parent: str, mapping: Mapping[str, str]) -> pd.DataFrame:
    """
    Calculate p(Yes)/p(No) across binarized multi-select subcolumns.
    - `mapping` maps subcolumn -> clean label; rows labeled 'other' are ignored.
    """
    # 1) Drop 'other'
    mapping = {k: v for k, v in mapping.items() if _norm_text(v) != "other"}
    subcols = [c for c in mapping if c in df.columns]
    if not subcols:
        return pd.DataFrame(columns=["Item", "pYes", "pNo", "diff_pp", "parent", "item_key"])

    # 2) Detect answered rows and compute shares
    subnum = df[subcols].apply(pd.to_numeric, errors="coerce")
    answered = (subnum.isin([1, 2])).any(axis=1)
    if not answered.any():
        return pd.DataFrame(columns=["Item", "pYes", "pNo", "diff_pp", "parent", "item_key"])

    labels_arr = df[target].to_numpy()
    rows = []
    for sc in subcols:
        v = pd.to_numeric(df[sc], errors="coerce")
        maskY = (labels_arr == "Yes") & answered.to_numpy()
        maskN = (labels_arr == "No") & answered.to_numpy()
        pY = float(((v == 2) & maskY).sum()) / maskY.sum() if maskY.sum() > 0 else np.nan
        pN = float(((v == 2) & maskN).sum()) / maskN.sum() if maskN.sum() > 0 else np.nan
        rows.append((mapping[sc], 100 * pY, 100 * pN, 100 * (pY - pN), parent, sc))

    return pd.DataFrame(rows, columns=["Item", "pYes", "pNo", "diff_pp", "parent", "item_key"])

def plot_binarized(
    df: pd.DataFrame,
    target: str,
    groups: Sequence[tuple[str, Mapping[str, str]]],
    *,
    savepath: Optional[str] = None,
    gap: float = 0.35,
):
    """
    Mirrored bars of p(No) vs p(Yes) per binarized item, grouped by parent.
    - Dashed grid every 10; color intensity scales with |diff_pp|.

    Returns
    -------
    (fig, table)
        Figure and concatenated data table with per-item differences.
    """
    # 1) Build table
    frames = [calc_binarized_table(df, target, p, m) for p, m in groups]
    tab = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if tab.empty:
        return None, tab

    blocks = []
    for parent, sub in tab.groupby("parent", sort=False):
        sub = sub.sort_values("diff_pp", key=lambda s: s.abs(), ascending=True)
        blocks.append((parent, sub.reset_index(drop=True)))

    # 2) Layout
    y_pos, left_labels, right_labels = [], [], []
    y = 0.0
    for parent, sub in blocks:
        for _, r in sub.iterrows():
            y_pos.append(y)
            left_labels.append(f"{parent}: {r['Item']}")
            right_labels.append(f"{r['diff_pp']:+.1f}")
            y += 1.0
        y += gap

    xmax = float(np.nanmax(np.abs(np.concatenate([tab["pNo"].to_numpy(), tab["pYes"].to_numpy()]))))
    lim = max(10, int(np.ceil(xmax / 10) * 10))
    max_diff = float(np.nanmax(np.abs(tab["diff_pp"].to_numpy()))) if len(tab) else 1.0

    # 3) Draw
    fig, ax = plt.subplots(figsize=(11, max(4, 0.5 * len(y_pos))))
    ax.axvline(0, linewidth=1, color="#3f3f46")
    ax.set_xlim(-lim, lim)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.grid(axis="x", which="major", linestyle="--", linewidth=0.8, alpha=0.7)

    i = 0
    for parent, sub in blocks:
        for _, r in sub.iterrows():
            d = float(r["diff_pp"])
            t_int = _intensity_from_diff_log(d, max_diff, k=0.35)
            col_no = _blend_with_white(RED_BASE, t_int)
            col_yes = _blend_with_white(GREEN_BASE, t_int)
            p_no = float(r["pNo"]) if np.isfinite(r["pNo"]) else np.nan
            p_yes = float(r["pYes"]) if np.isfinite(r["pYes"]) else np.nan
            if np.isfinite(p_no):
                ax.barh(y_pos[i], -p_no, align="center", color=col_no, edgecolor="none", height=0.8)
            if np.isfinite(p_yes):
                ax.barh(y_pos[i],  p_yes, align="center", color=col_yes, edgecolor="none", height=0.8)
            i += 1

    ax.set_yticks(y_pos)
    ax.set_yticklabels(left_labels, fontsize=12)
    ax.set_xlabel("Share within group (%)", fontsize=16)
    ax.xaxis.set_major_formatter(FuncFormatter(_fmt_mirrored_percent))

    ax_r = ax.twinx()
    ax_r.set_ylim(ax.get_ylim())
    ax_r.set_yticks(y_pos)
    ax_r.set_yticklabels(right_labels, fontsize=12)
    ax_r.tick_params(axis="y", which="both", length=4, pad=6)

    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=500, bbox_inches="tight")
    return fig, tab


# --------- Stacked Likert/ordinal comparison ---------
SIG_P = {
    "Communic": 0.03045,
    "FOHMeasu": 0.03256,
    "Prognosi": 0.01313,
    "Reducing": 0.02342,
    "Professi": 0.02478,
}

def _p_to_stars(p):
    if p is None:
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""

def _shorten_freq_legend(s: str) -> str:
    t = str(s)
    if t.lower().startswith("irreg"):
        return "Irregularly"
    t = re.sub(r"\s*\(.*?\)", "", t)
    t = re.sub(r"(?i)^at least\s+", "", t)
    return t.strip().capitalize()

def stacked_likert_blocks(
    df: pd.DataFrame,
    target: str,
    constructs: Mapping[str, Sequence[str]],
):
    """
    Prepare rows for the stacked Likert/ordinal comparison figure.

    Returns
    -------
    list of tuples
        (construct_name, var, dist_df, dmed, cats)
    """
    def _canon_for_var(var: str, construct_name: str):
        v = var.lower()
        if construct_name == "Event Frequency" or v.startswith("frequenc"):
            cats, norm = FREQ_CATS, norm_freq_label
        elif construct_name == "Professionality" or v.startswith("professi"):
            cats, norm = PROF_CATS, norm_prof_label
        elif construct_name == "Audience" or v.startswith("audien"):
            cats, norm = AUDIENCE_CATS, norm_audience_label
        else:
            cats, norm = PRACTICE_CATS, norm_practice_label
        num_map = {c: i + 1 for i, c in enumerate(cats)}
        return cats, norm, num_map

    rows = []
    for cname, varlist in constructs.items():
        tmp = []
        for var in varlist:
            cats, norm, num_map = _canon_for_var(var, cname)
            use_labels = f"{var}_labels" in df.columns
            dist = distribution_table(df, var, target, categories=cats, use_labels=use_labels, labels_normalizer=norm)
            if use_labels:
                s_num = df[f"{var}_labels"].map(norm).map(num_map).astype(float)
            else:
                s_num = coerce_likert_auto(df[var])
            mY = np.nanmedian(s_num[df[target] == "Yes"])
            mN = np.nanmedian(s_num[df[target] == "No"])
            dmed = mY - mN if np.isfinite(mY) and np.isfinite(mN) else np.nan
            tmp.append((cname, var, dist, dmed, cats))
        tmp = sorted(tmp, key=lambda t: (0 if np.isfinite(t[3]) else 1, abs(t[3]) if np.isfinite(t[3]) else -1))
        rows.extend(tmp)
    return rows

def plot_stacked_vars(
    df: pd.DataFrame,
    target: str,
    constructs: Mapping[str, Sequence[str]],
    *,
    savepath: Optional[str] = None,
    gap: float = 0.60,
    fig_width: float = 16.0,
    legend_ratio: float = 1.1,
    left_desc: str = "Not yet requested \n for noise exemption",
    right_desc: str = "Already requested \n for noise exemption",
):
    """
    Draw the mirrored stacked Likert/ordinal figure per construct.

    Returns
    -------
    (fig, rows)
        Figure and rows payload used to draw the bars.
    """
    rows = stacked_likert_blocks(df, target, constructs)
    if not rows:
        return None, None

    # 1) Layout slots
    y_pos, left_labels, right_labels = [], [], []
    y, last_construct = 0.0, None
    legend_payload_by_construct = {}

    for (cname, var, dist, dmed, cats) in rows:
        if last_construct is not None and cname != last_construct:
            y += gap
        if cname not in legend_payload_by_construct:
            legend_payload_by_construct[cname] = (
                cats,
                seq_from_base(RED_BASE, len(cats)),
                seq_from_base(GREEN_BASE, len(cats)),
            )
        left_labels.append(var)
        try:
            star = _p_to_stars(SIG_P.get(var))
        except Exception:
            star = ""
        right_labels.append(((f"{dmed:+.2f}" if np.isfinite(dmed) else "") + (f" {star}" if star else "")).strip())
        y_pos.append(y)
        y += 1.0
        last_construct = cname

    # 2) Figure + legend panel
    fig_h = max(5.5, 1.0 * len(y_pos))
    bars_ratio, leg_ratio = 1.8, legend_ratio
    fig = plt.figure(figsize=(fig_width, fig_h))
    gs = fig.add_gridspec(1, 2, width_ratios=[bars_ratio, leg_ratio], wspace=0.18)
    ax = fig.add_subplot(gs[0, 0])

    # midline + grid
    ax.axvline(0, color="#3f3f46", linewidth=1)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.grid(axis="x", which="major", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlim(-100, 100)

    # descriptors and mirrored tick labels
    y_off = 1.06
    ax.text(-60, y_off, left_desc, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=16, color=RED_BASE)
    ax.text( 60, y_off, right_desc, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=16, color=GREEN_BASE)
    ax.xaxis.set_major_formatter(FuncFormatter(_fmt_mirrored_percent))

    # draw stacks
    for i, (cname, var, dist, dmed, cats) in enumerate(rows):
        cols_no = seq_from_base(RED_BASE, len(cats))
        cols_yes = seq_from_base(GREEN_BASE, len(cats))
        cum_no = cum_yes = 0.0
        y0 = y_pos[i]
        for j, c in enumerate(cats):
            v_no = dist.loc["No", c] if "No" in dist.index else np.nan
            v_yes = dist.loc["Yes", c] if "Yes" in dist.index else np.nan
            if np.isfinite(v_no) and v_no > 0:
                ax.barh(y0, -v_no, left=-cum_no, color=cols_no[j], edgecolor="none", height=0.82)
                cum_no += v_no
            if np.isfinite(v_yes) and v_yes > 0:
                ax.barh(y0,  v_yes, left= cum_yes, color=cols_yes[j], edgecolor="none", height=0.82)
                cum_yes += v_yes

    ax.set_yticks(y_pos)
    ax.set_yticklabels(left_labels, fontsize=12)
    ax.set_xlabel("Share within group (%)", fontsize=16)

    ax_r = ax.twinx()
    ax_r.set_ylim(ax.get_ylim())
    ax_r.set_yticks(y_pos)
    ax_r.set_yticklabels(right_labels, fontsize=12)
    ax_r.tick_params(axis="y", which="both", length=4, pad=6)

    # legend panel
    ax_leg = fig.add_subplot(gs[0, 1])
    ax_leg.set_xlim(0, 1)
    ax_leg.set_ylim(0, 1)
    ax_leg.axis("off")

    left_x, sw_w, gap_xy = 0.05, 0.07, 0.03
    text_x = left_x + sw_w * 2 + gap_xy * 2
    header_fs, item_fs = 16, 14

    total_rows = sum(len(cats) + 2 for cats, _, _ in legend_payload_by_construct.values())
    dy = 0.9 / max(1, total_rows)
    y_cursor = 0.96

    for cname, (cats, cols_no, cols_yes) in legend_payload_by_construct.items():
        ax_leg.text(left_x, y_cursor, str(cname), fontsize=header_fs, fontweight="bold", va="top")
        y_cursor -= dy * 1.45
        for j in range(len(cats)):
            lab = _shorten_freq_legend(cats[j]) if cname == "Event Frequency" else str(cats[j])
            y0 = y_cursor - dy * 0.35
            ax_leg.add_patch(Rectangle((left_x, y0), sw_w, dy * 0.6, facecolor=cols_no[j], edgecolor="none"))
            ax_leg.add_patch(Rectangle((left_x + sw_w + gap_xy, y0), sw_w, dy * 0.6, facecolor=cols_yes[j], edgecolor="none"))
            ax_leg.text(text_x, y0 + dy * 0.30, lab, va="center", fontsize=item_fs)
            y_cursor -= dy * 0.90
        y_cursor -= dy * 0.8

    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=500, bbox_inches="tight")
    return fig, rows


__all__ = [
    "patch_semopy_for_scipy20",
    "polychoric_semopy",
    "plot_practices_heatmap",
    "plot_practices_stacked",
    "prep_target",
    "plot_binarized",
    "plot_stacked_vars"
]