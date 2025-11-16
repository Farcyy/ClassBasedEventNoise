# ===========================================================
# utils.py
# -----------------------------------------------------------
# Purpose
#   General utilities for:
#     (1) Numeric-like column coercion (strings -> floats)
#     (2) Per-class folder prefix discovery for CSVs
#     (3) DMS parsing and decimal-degree conversion
#
# Design
#   - Non-breaking refactor: behavior and outputs are preserved.
#   - Plain ASCII; concise prints; no execution on import.
#   - Small, self-contained functions with clear docstrings.
#
# Accessors to call from notebooks
#   - coerce_numeric_like_cols(df, decimal, thousands, include, exclude, report)
#   - build_prefix_map(base_dir)
# ===========================================================

from __future__ import annotations

# stdlib
import os
import glob
import math
import re
from typing import Dict, Iterable, List, Optional, Set, Tuple, Union

# third-party
import numpy as np
import pandas as pd
from pyproj import Proj

_NUMERIC_RE = re.compile(r'^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$')


# -----------------------------------------------------------
# Coerce numeric-like string columns
# -----------------------------------------------------------
def coerce_numeric_like_cols(
    df: pd.DataFrame,
    decimal: str = ",",
    thousands: Optional[str] = None,
    include: Optional[Iterable[str]] = None,
    exclude: Optional[Iterable[str]] = None,
    report: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, list]]:
    """
    Convert object-typed columns to float when all non-null values look numeric
    after normalization (replace decimal, drop thousands).

    Rules
      - Only attempts conversion on object/string dtype columns (plus `include`).
      - A column is converted only if every non-null token matches a numeric regex
        after cleaning.
      - `decimal` is replaced by "." before regex check (e.g., "," -> ".").
      - If `thousands` is provided, it is stripped out before the decimal fix.
      - `exclude` columns are never converted.
      - Returns (df, converted_cols) when report=True.

    Examples
      df = coerce_numeric_like_cols(df, decimal=",", thousands=".")
    """
    # 1) Copy to avoid mutating caller
    out = df.copy()
    excl: Set[str] = set(exclude or [])
    converted: list = []

    # 2) Build candidate list
    if include is not None:
        candidates = [c for c in include if c in out.columns]
    else:
        candidates = [c for c in out.columns if out[c].dtype == "object"]

    # 3) Scan candidates and convert full columns when safe
    for col in candidates:
        if col in excl:
            continue

        s = out[col]
        s_nonnull = s.dropna().astype(str).str.strip()
        if s_nonnull.empty:
            continue

        # 3a) Remove thousands separators (if any)
        s_norm = s_nonnull
        if thousands:
            s_norm = s_norm.str.replace(thousands, "", regex=False)

        # 3b) Replace decimal separator with "."
        if decimal and decimal != ".":
            s_norm = s_norm.str.replace(decimal, ".", regex=False)

        # 3c) Regex check: all tokens must be numeric
        if not s_norm.map(lambda x: bool(_NUMERIC_RE.match(x))).all():
            continue

        # 3d) Convert whole column using same normalization
        s_full = out[col].astype(str)
        if thousands:
            s_full = s_full.str.replace(thousands, "", regex=False)
        if decimal and decimal != ".":
            s_full = s_full.str.replace(decimal, ".", regex=False)

        out[col] = pd.to_numeric(s_full, errors="coerce")
        converted.append(col)

    # 4) Return per flag
    return (out, converted) if report else out


# -----------------------------------------------------------
# Build a robust prefix -> CSV map
# -----------------------------------------------------------
def build_prefix_map(base_dir: str) -> Dict[str, Dict[str, Optional[str]]]:
    """
    Scan base_dir for per-class subfolders and return a mapping:
      { 'C<number>': {'folder': <subdir>, 'h': <horizontal.csv>, 'v': <vertical.csv>} }

    Rules
      - The class prefix is the part before the first '_' (or the whole folder name if none).
      - Primary filenames are '<folder>_horizontal.csv' and '<folder>_vertical.csv'.
      - If primary files are missing, falls back to first '*horizontal*.csv' / '*vertical*.csv'.

    Parameters
      - base_dir: root directory containing class subfolders like 'C1_xxx', 'C2_xxx', ...

    Returns
      - Dict keyed by 'C<number>' with file paths (or None when not found).
    """
    # 1) Validate base directory
    if not os.path.isdir(base_dir):
        raise FileNotFoundError(f"Base directory not found: {base_dir}")

    out: Dict[str, Dict[str, Optional[str]]] = {}

    # 2) Walk direct children; keep only folders whose prefix starts with 'C'
    for d in os.listdir(base_dir):
        full = os.path.join(base_dir, d)
        if not os.path.isdir(full):
            continue

        prefix = d.split("_", 1)[0].strip().upper()
        if not prefix.startswith("C"):
            # Not a class folder; skip quietly
            continue

        # 3) Preferred naming pattern
        h_path = os.path.join(full, f"{d}_horizontal.csv")
        v_path = os.path.join(full, f"{d}_vertical.csv")

        # 4) Fallback to first matching file if preferred names are missing
        if not os.path.isfile(h_path):
            candidates = sorted(glob.glob(os.path.join(full, "*horizontal*.csv")))
            h_path = candidates[0] if candidates else None
        if not os.path.isfile(v_path):
            candidates = sorted(glob.glob(os.path.join(full, "*vertical*.csv")))
            v_path = candidates[0] if candidates else None

        # 5) Record in map
        out[prefix] = {"folder": d, "h": h_path, "v": v_path}

    return out


