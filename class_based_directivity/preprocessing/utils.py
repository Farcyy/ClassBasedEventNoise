from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Dict, List

def compare_csv_files(
    path_assignment: str,
    path_develop: str,
    id_col: str = "id"
) -> pd.DataFrame:
    """
    Build a sorted differences table between two CSVs with strict row order
    and tolerant column handling.

    Output columns: id, var, value_assignment, value_develop

    Behavior:
      - Requires the same number of rows and preserves row order (strict).
      - If column sets differ, it DOES NOT raise; it prints a warning and
        compares only the intersection of columns (excluding the id column).
      - Reports which columns are exclusive to each file.

    Parameters
    ----------
    path_assignment : str
        CSV path for the assignment file.
    path_develop : str
        CSV path for the develop file.
    id_col : str, optional
        Column name to use as identifier if present in the assignment file
        (default: "id"). If not present, a positional "__row_id__" is used.

    Returns
    -------
    pd.DataFrame
        Differences table sorted by [id, var]. Empty if no differences.
    """
    # 1) Read as strings for stable comparisons
    df_a = pd.read_csv(path_assignment, dtype=str).fillna("")
    df_d = pd.read_csv(path_develop, dtype=str).fillna("")

    # 2) Strict row-count check (row order is preserved inherently)
    if len(df_a) != len(df_d):
        raise ValueError(f"Different row counts: assignment {len(df_a)} vs develop {len(df_d)}")

    # 3) Ensure identifier column exists
    have_id = id_col in df_a.columns
    if not have_id:
        # create a stable positional id
        id_col = "__row_id__"
        df_a[id_col] = range(len(df_a))
        df_d[id_col] = range(len(df_d))

    # 4) Column reconciliation (tolerant)
    #    We will compare only the intersection, excluding the id column.
    cols_a = list(df_a.columns)
    cols_d = list(df_d.columns)

    only_in_assignment = sorted([c for c in cols_a if c not in cols_d and c != id_col])
    only_in_develop    = sorted([c for c in cols_d if c not in cols_a and c != id_col])

    if only_in_assignment or only_in_develop:
        print("[WARN] Column sets differ and will be reconciled on intersection.")
        if only_in_assignment:
            print(f"[WARN] Columns only in assignment: {only_in_assignment}")
        if only_in_develop:
            print(f"[WARN] Columns only in develop:   {only_in_develop}")

    # Intersection in the order they appear in the assignment file, excluding id_col
    common_cols = [c for c in cols_a if c in cols_d and c != id_col]

    if not common_cols:
        # No comparable columns at all
        print("[INFO] No common columns to compare (excluding id).")
        return pd.DataFrame(columns=["id", "var", "value_assignment", "value_develop"])

    sub_a = df_a[common_cols]
    sub_d = df_d[common_cols]

    # 5) Compute cell-level differences on common columns
    diff_mask = (sub_a != sub_d)

    if not diff_mask.any().any():
        # No differences -> return empty, correctly shaped table
        return pd.DataFrame(columns=["id", "var", "value_assignment", "value_develop"])

    # 6) Build tidy difference rows
    records = []
    for c in common_cols:
        # rows where this column differs
        idxs = diff_mask.index[diff_mask[c]].tolist()
        if not idxs:
            continue
        for i in idxs:
            records.append({
                "id": df_a.at[i, id_col],
                "var": c,
                "value_assignment": sub_a.at[i, c],
                "value_develop":   sub_d.at[i, c],
            })

    out = pd.DataFrame.from_records(records)

    # 7) Sort by id, then var, then value(s) for deterministic output
    sort_cols = ["id", "var", "value_assignment", "value_develop"]
    existing_sort_cols = [c for c in sort_cols if c in out.columns]
    out = out.sort_values(existing_sort_cols, kind="mergesort").reset_index(drop=True)

    return out

