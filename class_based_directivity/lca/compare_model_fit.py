# ===========================================================
# compare_model_fit.py
# -----------------------------------------------------------
# Purpose
#   Compare LCA model fits across numbers of classes (K) and
#   models (folders). Extract AIC/BIC/saBIC/Entropy/VLMR/LMR
#   from Mplus .out files, build a tidy table, and plot curves.
#
# Public API
#   - collect_fit_indices(base_dirs)
#   - format_fit_table(df)
#   - plot_fit_indices(df, metrics=None, out_dir=None)
#   - build_comparison(base_dirs, metrics=None, out_dir=None)
#
# Notes
#   - "base_dirs" can be a single path or a list of paths.
#   - Plots one curve per "model" (folder name).
# ===========================================================

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import pandas as pd
import matplotlib.pyplot as plt

from .utils import find_out_files, parse_out_file

# -----------------------------------------------------------
# Helpers
# -----------------------------------------------------------

def _normalize_roots(base_dirs: Union[str, Path, Sequence[Union[str, Path]]]) -> list[Path]:
    """
    Normalize a single root or a list of roots into a list[Path].
    """
    if isinstance(base_dirs, (str, Path)):
        return [Path(base_dirs)]
    return [Path(p) for p in base_dirs]


# -----------------------------------------------------------
# Public: build fit table across roots
# -----------------------------------------------------------

def collect_fit_indices(base_dirs: Union[str, Path, Sequence[Union[str, Path]]]) -> pd.DataFrame:
    """
    Scan `base_dirs` recursively for .out files and parse fit indices.

    Returns a DataFrame with columns including:
      - root, file, model, classes (Int64)
      - AIC, BIC, saBIC, Entropy (if present)
      - VLMR_p, LMR_adj_p (if present)
    """
    roots = _normalize_roots(base_dirs)

    rows: list[dict] = []
    for root in roots:
        paths = find_out_files(root)
        for p in paths:
            rec = parse_out_file(Path(p))
            if rec is not None:
                rec["root"] = root.name
                rows.append(rec)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Types
    if "classes" in df.columns:
        df["classes"] = pd.to_numeric(df["classes"], errors="coerce").astype("Int64")

    # 1) Compute completeness across metrics (ICs, p-values, log-likelihoods if present)
    metric_cols = [c for c in ["AIC", "BIC", "saBIC", "Entropy", "VLMR_p", "LMR_adj_p"] if c in df.columns]
    if metric_cols:
        df["__non_na__"] = df[metric_cols].notna().sum(axis=1).astype("Int64")
        # 2) Drop rows that have zero information (prevents empty duplicates)
        df = df[df["__non_na__"] > 0]
    else:
        df["__non_na__"] = 0

    # 3) Prefer rows with more filled metrics, then stable sort by keys
    key_cols = [c for c in ["root", "model", "classes"] if c in df.columns]
    df = df.sort_values(key_cols + ["__non_na__"], ascending=[True] * len(key_cols) + [False])

    # 4) Deduplicate per (root, model, classes), keep the most complete one
    if key_cols:
        df = df.drop_duplicates(subset=key_cols, keep="first")

    # 5) Final clean sort and tidy
    df = df.sort_values(key_cols).reset_index(drop=True)
    df = df.drop(columns=["__non_na__"], errors="ignore")
    return df


def format_fit_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and reorder the fit table for display.
    """
    # 1) Column order
    cols_order = [
        "root",
        "model",
        "classes",
        "AIC",
        "BIC",
        "saBIC",
        "Entropy",
        "VLMR_p",
        "LMR_adj_p",
        "file",
    ]
    keep = [c for c in cols_order if c in df.columns]
    out = df[keep].copy()

    # 2) Round numerics for readability
    for c in ["AIC", "BIC", "saBIC", "Entropy", "VLMR_p", "LMR_adj_p"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").round(4)
    return out


# -----------------------------------------------------------
# Public: plotting
# -----------------------------------------------------------

def plot_fit_indices(
    df: pd.DataFrame,
    metrics: Optional[Sequence[str]] = None,
    out_dir: Optional[Union[str, Path]] = None,
) -> Optional[list[Path]]:
    """
    Plot metric vs. number of classes for each model.
    If out_dir is None: show plots and return None.
    Otherwise: save PNGs and return list of saved paths.
    """
    # 1) Handle empty
    if df.empty:
        print("No fit indices found. Nothing to plot.")
        return None if out_dir is None else []

    # 2) Choose available metrics
    cand = ["BIC", "saBIC", "AIC", "Entropy"]
    metrics = [m for m in (metrics or cand) if m in df.columns and df[m].notna().any()]

    # 3) Ensure out_dir
    saved: list[Path] = []
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    # 4) Plot
    for m in metrics:
        plt.figure(figsize=(5, 3.5), dpi=150)
        for (root, model), grp in df.groupby([c for c in ["root", "model"] if c in df.columns]):
            grp = grp.sort_values("classes")
            x = grp["classes"].values
            y = grp[m].values
            label = f"{root}/{model}" if "root" in df.columns else str(model)
            plt.plot(x, y, marker="o", linewidth=1.5, label=label)
        plt.title(m, fontsize=12)
        plt.xlabel("Number of classes", fontsize=10)
        plt.xticks(sorted(df["classes"].dropna().unique()))
        plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
        plt.tight_layout()

        if out_dir is None:
            plt.show()
        else:
            out_path = Path(out_dir) / f"fit_{m}.png"
            plt.savefig(out_path, bbox_inches="tight")
            plt.close()
            saved.append(out_path)

    return None if out_dir is None else saved
