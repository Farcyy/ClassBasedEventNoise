from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Dict, List

def build_descriptive_table(
    df: pd.DataFrame,
    basecols: List[str],
    multi_parents: List[str],
    bin_maps: List[Dict[str,str]],
    mean_vars: List[str],
    likert_vars: List[str],
    label_suffix: str,
    linebreak_values: bool = True
) -> pd.DataFrame:
    # map parent -> {binary_col: pretty_label}
    multi_map: Dict[str, Dict[str,str]] = {
        parent: mapping for parent, mapping in zip(multi_parents, bin_maps)
    }

    N = len(df)
    rows = []

    def fmt_completion(valid_n: int) -> str:
        return f"{valid_n/N:.1%} (n={valid_n}/{N})"

    def _to_numeric(s: pd.Series) -> pd.Series:
        return pd.to_numeric(s, errors='coerce')

    # --- Summaries ------------------------------------------------------------

    def summarize_singlechoice(var: str):
        labcol = f"{var}{label_suffix}"
        if labcol in df.columns:
            ser = df[labcol].astype(object).apply(lambda x: str(x).strip() if pd.notna(x) else x)
            desc = "Nominal (single-choice via labels)"
        else:
            raw = _to_numeric(df[var])
            uniq = set(raw.dropna().unique().tolist())
            if uniq.issubset({1, 2}) and len(uniq) > 0:
                ser = raw.map({1: "No", 2: "Yes"})
                desc = "Binary (1=No, 2=Yes)"
            else:
                ser = df[var]
                desc = "Nominal/Ordinal (coded)"

        valid = ser.dropna()
        if valid.empty:
            return None

        counts = valid.value_counts(dropna=False)
        denom = counts.sum()
        parts = [f"{str(k)}: {v/denom:.1%} (n={int(v)})" for k, v in counts.items()]
        joiner = "\n" if linebreak_values else " | "
        values = joiner.join(parts)
        return {
            "Variable/Descr": var,
            "Values / %": values,
            "Description": desc,
            "Completion Rate": fmt_completion(len(valid))
        }

    def summarize_likert(var: str):
        v = _to_numeric(df[var])
        valid = v.dropna()
        if valid.empty:
            return None

        vmin, vmax = valid.min(), valid.max()
        desc = f"Likert (observed range {vmin:g}..{vmax:g})"

        # Get label mapping for this variable, if available
        labels = var_labels.get(var, {}) if 'var_labels' in globals() else {}
        
        # Apply labels if mapping exists
        if labels:
            ser = valid.map(labels).fillna(valid)  # fall back to numeric if no label
        else:
            ser = valid

        counts = ser.value_counts().sort_index()
        denom = counts.sum()

        parts = []
        for k, count in counts.items():
            pct = count / denom
            parts.append(f"{k}: {pct:.1%} (n={int(count)})")

        joiner = "\n" if linebreak_values else " | "

        # Add mean to top, but mean is calculated on numeric version
        values = joiner + joiner.join(parts)

        return {
            "Variable/Descr": var,
            "Values / %": values,
            "Description": desc,
            "Completion Rate": fmt_completion(len(valid))
        }

    def summarize_birthyear():
        s = df['Birthyea']
        if np.issubdtype(s.dtype, np.number):
            years = s
        else:
            dt = pd.to_datetime(s, errors='coerce')
            years = dt.dt.year
            if years.isna().all():
                years = pd.to_numeric(s, errors='coerce')

        valid = years.dropna()
        if valid.empty:
            return None

        values = f"Mean year = {valid.mean():.1f} (N={len(valid)})"
        return {
            "Variable/Descr": "Birthyea",
            "Values / %": values,
            "Description": "Year (numeric)",
            "Completion Rate": fmt_completion(len(valid))
        }

    def summarize_multiselect(parent: str):
        mapping = multi_map[parent]
        subcols = [c for c in mapping.keys() if c in df.columns]
        if not subcols:
            return None

        subdf = df[subcols]
        subnum = subdf.apply(_to_numeric)

        # answered row = any sub-item in {1,2}
        answered_mask = (subnum.isin([1, 2])).any(axis=1)
        denom = int(answered_mask.sum())
        if denom == 0:
            return None

        parts = []
        for sc in subcols:
            col = _to_numeric(subdf[sc])
            yes_count = int(((col == 2) & answered_mask).sum())  # Yes == 2
            pct = yes_count / denom
            parts.append((mapping[sc], pct, yes_count))

        parts.sort(key=lambda x: x[1], reverse=True)
        entries = [f"{lab}: {pct:.1%} (n={cnt})" for lab, pct, cnt in parts]
        joiner = "\n" if linebreak_values else " | "
        values = joiner.join(entries)
        return {
            "Variable/Descr": parent,
            "Values / %": values,
            "Description": "Multiple response (yes=2, no=1). Prevalence among answered rows.",
            "Completion Rate": fmt_completion(denom)
        }

    def summarize_mean_var(var: str):
        v = _to_numeric(df[var])
        if var in ('SC_DifV', 'SC_DifH'):
            mask = v.notna() & (v != 0)  # exclude category 0
            valid = v[mask]
            desc_extra = " (mean excluding category 0)"
            comp_n = int(mask.sum())
        else:
            valid = v.dropna()
            desc_extra = ""
            comp_n = len(valid)

        if valid.empty:
            return None

        values = f"Mean = {valid.mean():.2f} (N={len(valid)})"
        return {
            "Variable/Descr": var,
            "Values / %": values,
            "Description": f"Numeric mean{desc_extra}",
            "Completion Rate": fmt_completion(comp_n)
        }

    # --- Main loop: preserve BASECOLS order, ignore ID ------------------------
    for var in [c for c in basecols if c in df.columns and c != 'ID']:
        if var in multi_map:
            row = summarize_multiselect(var)
        elif var in mean_vars:
            row = summarize_mean_var(var)
        elif var in likert_vars:
            row = summarize_likert(var)
        elif var == 'Birthyea':
            row = summarize_birthyear()
        else:
            row = summarize_singlechoice(var)
        if row is not None:
            rows.append(row)

    out = pd.DataFrame(rows, columns=[
        "Variable/Descr", "Values / %", "Description", "Completion Rate"
    ])
    return out
