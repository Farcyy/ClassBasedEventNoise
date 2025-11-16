# ===========================================================
# aux_vars.py
# -----------------------------------------------------------
# Build notebook-friendly auxiliary summary tables for LCA class reporting:
#     (1) Construct Top-3 (%Yes) per class from dummy-coded blocks
#     (2) Ordinal modes (label + share)
#     (3) Likert blocks: mean and mode+share (when *_labels exist)
#     (4) Binary variables: robust %Yes by class (0/1, 1/2, text yes/no)
#
# BCH integration:
#   - merge_bch_means(df, base_folder, model_number, class_number)
#       -> parses "EQUALITY TESTS OF MEANS ACROSS CLASSES USING THE BCH PROCEDURE"
#          from the Mplus .out and merges <var>_bch_mean columns by CLASS.
#   - All builders prefer <var>_bch_mean when present; otherwise fall back.
#
# Global:
#   - EXCLUDE_VARS can be overridden by the caller.
# ===========================================================

from __future__ import annotations
from pathlib import Path
import re
import numpy as np
import pandas as pd


# Caller can override
EXCLUDE_VARS: set[str] = set()

# Variables that appear in the BCH equality-of-means section (after mapping to df column names).
BCH_VARS: set[str] = set()

# =========================
# BCH parsing and merge
# =========================
def _guess_out_path(base_folder: str | Path, model_number: int) -> Path:
    """
    Mplus path pattern used in this project:
      <base>/LCA_fullModel_model{m}_lca/05_LCA_fullModel_model{m}_lca.out
    """
    base = Path(base_folder)
    sub = f"LCA_fullModel_model{model_number}_lca"
    return base / sub / f"05_{sub}.out"

def _parse_bch_equality_means(out_file_path: str | Path) -> pd.DataFrame:
    """
    Parse 'EQUALITY TESTS OF MEANS ACROSS CLASSES USING THE BCH PROCEDURE'
    section. Returns tidy rows: variable | CLASS | bch_mean | bch_se
    """
    p = Path(out_file_path)
    if not p.exists():
        return pd.DataFrame(columns=["variable", "CLASS", "bch_mean", "bch_se"])

    text = p.read_text(errors="ignore")
    head = "EQUALITY TESTS OF MEANS ACROSS CLASSES USING THE BCH PROCEDURE"
    if head not in text:
        return pd.DataFrame(columns=["variable", "CLASS", "bch_mean", "bch_se"])

    tail = text.split(head, 1)[1]
    rows: list[dict] = []
    var_name: str | None = None
    in_var = False
    saw_means_header = False

    cls_pair_re = re.compile(
        r"""
        ^\s*Class\s+(\d+)\s+([\-0-9\.]+)\s+([\-0-9\.]+)
        (?:\s+Class\s+(\d+)\s+([\-0-9\.]+)\s+([\-0-9\.]+))?
        \s*$
        """,
        re.VERBOSE,
    )

    for raw in tail.splitlines():
        ln = raw.rstrip("\n")

        # Variable header: single ALLCAPS token line
        if ln.strip() and ln.strip().isupper() and " " not in ln.strip():
            var_name = ln.strip()
            in_var = True
            saw_means_header = False
            continue

        if not in_var:
            continue

        if "Mean" in ln and "S.E." in ln:
            saw_means_header = True
            continue

        if "Chi-Square" in ln:
            in_var = False
            var_name = None
            continue

        if not ln.strip():
            continue

        if saw_means_header:
            m = cls_pair_re.match(ln)
            if m and var_name:
                c1, m1, se1, c2, m2, se2 = m.groups()
                v1 = float(m1); v2 = float(m2) if c2 is not None else None
                # Treat Mplus sentinel 999 as missing
                if v1 == 999.0: v1 = float("nan")
                if v2 is not None and v2 == 999.0: v2 = float("nan")
                rows.append({"variable": var_name, "CLASS": int(c1), "bch_mean": v1, "bch_se": float(se1)})
                if c2 is not None:
                    rows.append({"variable": var_name, "CLASS": int(c2), "bch_mean": v2, "bch_se": float(se2)})

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["variable", "CLASS"], keep="first")
    return df

def _align_bch_names_to_df(df_bch: pd.DataFrame, input_cols: list[str]) -> pd.DataFrame:
    """
    Map Mplus ALLCAPS variable names to the canonical column names in the dataframe.
    """
    up2canon = {c.upper(): c for c in input_cols}
    out = df_bch.copy()
    out["variable"] = out["variable"].map(lambda v: up2canon.get(str(v).upper(), v))
    return out

def merge_bch_means(input_classifier_df: pd.DataFrame,
                    base_folder: str | Path,
                    model_number: int,
                    class_number: int) -> pd.DataFrame:
    """
    Attach BCH means from .out as <var>_bch_mean columns by CLASS.
    Returns a new dataframe (does not modify in-place).
    """
    out_path = _guess_out_path(base_folder, model_number)
    df_bch = _parse_bch_equality_means(out_path)
    if df_bch.empty:
        return input_classifier_df

    df_bch = _align_bch_names_to_df(df_bch, list(input_classifier_df.columns))
    # Track which variables are covered by BCH
    global BCH_VARS
    BCH_VARS = set(df_bch["variable"].unique())
    # Defensive: ensure 999 -> NaN
    df_bch["bch_mean"] = df_bch["bch_mean"].mask(df_bch["bch_mean"] == 999.0, other=np.nan)
    wide = df_bch.pivot(index="CLASS", columns="variable", values="bch_mean")
    if wide.empty:
        return input_classifier_df

    wide.columns = [f"{c}_bch_mean" for c in wide.columns]
    wide = wide.reset_index()
    return input_classifier_df.merge(wide, on="CLASS", how="left")


# =========================
# Utilities
# =========================
def _existing(df: pd.DataFrame, cols: list[str]) -> list[str]:
    return [c for c in cols if c in df.columns]

def _mode_or_na(s: pd.Series):
    s = s.dropna()
    if s.empty:
        return pd.NA
    m = s.mode()
    return m.iat[0] if not m.empty else pd.NA

def _strip_first_colon(x):
    if x is pd.NA or x is None:
        return ""
    return str(x).split(':', 1)[0]

def _is_other_like(text: str) -> bool:
    if text is None:
        return False
    t = str(text).strip().lower()
    return ("other" in t) or (t in {"ausser", "other"})

def _has_bch(df: pd.DataFrame, v: str) -> bool:
    return f"{v}_bch_mean" in df.columns

def _pick_numeric_series(df: pd.DataFrame, v: str) -> pd.Series:
    """
    Prefer BCH mean when present; else raw numeric column; else NaNs.
    """
    if _has_bch(df, v):
        return pd.to_numeric(df[f"{v}_bch_mean"], errors="coerce")
    return pd.to_numeric(df[v], errors="coerce") if v in df.columns else pd.Series(index=df.index, dtype=float)

def _pct_yes_for_binary(col: pd.Series) -> pd.Series:
    """
    ALWAYS treat binaries as 1/2-coded (1=No, 2=Yes).
    If numeric values drift below 1 or above 2 (e.g., BCH artifacts), clamp directly to 1 or 2.
    Text yes/no values are mapped to 2/1 accordingly before conversion.
    Output is %Yes on [0,100].
    """
    num = pd.to_numeric(col, errors='coerce')

    # Map textual values to 1/2 coding where numeric is missing
    def _map_txt_to_12(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return np.nan
        t = str(v).strip().lower()
        if t in {"yes", "ja", "true", "y", "1"}:  # map Yes -> 2
            return 2.0
        if t in {"no", "nein", "false", "n", "0"}:  # map No -> 1
            return 1.0
        return np.nan

    txt12 = col.map(_map_txt_to_12)
    x = num.fillna(txt12)

    # Clamp strictly to [1,2] and convert to %Yes
    x = x.clip(lower=1.0, upper=2.0)
    return (x - 1.0) * 100.0

def _pct_yes_from_mean_value(m: float) -> float:
    """
    ALWAYS assume 1/2 coding with strict clamping.
    """
    if pd.isna(m):
        return np.nan
    m = float(np.clip(m, 1.0, 2.0))
    return 100.0 * (m - 1.0)


# ========== BCH/means helpers ==========
def _class_means(df: pd.DataFrame, vars_list: list[str]) -> pd.DataFrame:
    X = pd.DataFrame({v: pd.to_numeric(df[v], errors="coerce") for v in vars_list if v in df.columns})
    return X.join(df["CLASS"]).groupby("CLASS", dropna=False).mean(numeric_only=True)

def _class_means_bch_and_mask(df: pd.DataFrame, vars_list: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Returns (means, mask) with rows=CLASS, cols=vars. mask=True where BCH was available.
    cols = [v for v in vars_list if f"{v}_bch_mean" in df.columns]
    if not cols:
        return (pd.DataFrame(index=pd.Index(df["CLASS"].dropna().unique(), name="CLASS")),
                pd.DataFrame(index=pd.Index(df["CLASS"].dropna().unique(), name="CLASS")))
    X = pd.DataFrame({v: pd.to_numeric(df[f"{v}_bch_mean"], errors="coerce") for v in cols})
    means = X.join(df["CLASS"]).groupby("CLASS", dropna=False).mean(numeric_only=True)
    mask = ~means.isna()
    # Ensure all requested vars are present as columns
    for v in vars_list:
        if v not in means.columns:
            means[v] = np.nan
            mask[v] = False
    means = means[vars_list]
    mask = mask[vars_list]
    return means, mask

def _rounded_category_label(input_df: pd.DataFrame, var: str, cls, rounded_val: int) -> str:
    lab_col = f"{var}_labels"
    if lab_col not in input_df.columns or var not in input_df.columns:
        return ""
    num = pd.to_numeric(input_df[var], errors="coerce")
    lab = input_df[lab_col].astype(str)
    sub = input_df["CLASS"] == cls
    # pick labels among observations whose numeric equals the rounded value
    sel = sub & num.notna() & (np.rint(num).astype("Int64") == int(rounded_val))
    candidates = lab[sel].dropna().astype(str).str.strip().str.split(":", n=1, expand=False).str[0]
    if candidates.empty:
        # fallback: any label for that rounded value ignoring class
        sel_any = num.notna() & (np.rint(num).astype("Int64") == int(rounded_val))
        candidates = lab[sel_any].dropna().astype(str).str.strip().str.split(":", n=1, expand=False).str[0]
        if candidates.empty:
            return ""
    return candidates.value_counts().idxmax()


# =========================
# Builders
# =========================
def build_constructs_from_mappings(input_df: pd.DataFrame,
                                   mappings_list: list[dict],
                                   construct_names: list[str]):
    """
    Returns:
      - binarized_label_mapping: dict of code -> nice label
      - constructs: dict of {Construct Name: [existing cols]}
    """
    if len(mappings_list) != len(construct_names):
        raise ValueError("CONSTRUCT_NAMES must align in length with BINARIZE_MAPPINGS_LIST")

    binarized_label_mapping: dict[str, str] = {}
    constructs: dict[str, list[str]] = {}
    for name, d in zip(construct_names, mappings_list):
        binarized_label_mapping.update(d)
        cols = list(d.keys())
        exist = _existing(input_df, cols)
        # Only keep variables that are present in BCH results (when available)
        if BCH_VARS:
            exist = [c for c in exist if c in BCH_VARS]
        if exist:
            constructs[name] = exist
    return binarized_label_mapping, constructs


def build_top3_table(input_df: pd.DataFrame,
                     constructs: dict,
                     label_map: dict,
                     class_name_map: dict) -> pd.DataFrame:
    # limit to BCH-covered variables if BCH_VARS available
    filtered_constructs = {}
    for k, cols in constructs.items():
        keep = [c for c in cols if c in input_df.columns and c not in EXCLUDE_VARS and ((not BCH_VARS) or (c in BCH_VARS))]
        if keep:
            filtered_constructs[k] = keep
    if not filtered_constructs:
        return pd.DataFrame()

    # Precompute BCH means and fallback means (both class x var)
    all_bins = sorted({c for cols in filtered_constructs.values() for c in cols})
    bch_means, bch_mask = _class_means_bch_and_mask(input_df, all_bins)
    fallback_means = _class_means(input_df, all_bins)

    def pct_map_frame(M: pd.DataFrame) -> pd.DataFrame:
        out = M.copy()
        for v in M.columns:
            out[v] = out[v].map(_pct_yes_from_mean_value)
        return out

    pct_bch = pct_map_frame(bch_means)
    pct_fb  = pct_map_frame(fallback_means)

    result = {}
    for construct, cols in filtered_constructs.items():
        result[construct] = {}
        for cls in (pct_bch.index if not pct_bch.empty else pct_fb.index):
            # BCH candidates first
            scored_bch = []
            for v in cols:
                pretty = label_map.get(v, v)
                if _is_other_like(pretty): 
                    continue
                val = pct_bch.at[cls, v] if (v in pct_bch.columns and cls in pct_bch.index) else np.nan
                if pd.notna(val):
                    scored_bch.append((pretty, float(val), False))  # not starred
            scored_bch.sort(key=lambda x: x[1], reverse=True)
            picks = scored_bch[:3]

            if len(picks) < 3:
                # Use fallback for remaining, starred
                remain_vars = [v for v in cols if (label_map.get(v, v) not in [p[0] for p in picks]) and not _is_other_like(label_map.get(v, v))]
                scored_fb = []
                for v in remain_vars:
                    val = pct_fb.at[cls, v] if (v in pct_fb.columns and cls in pct_fb.index) else np.nan
                    if pd.notna(val):
                        scored_fb.append((label_map.get(v, v), float(val), True))
                scored_fb.sort(key=lambda x: x[1], reverse=True)
                picks.extend(scored_fb[: (3 - len(picks))])

            # format string with optional star on % value
            disp = [f"{name} ({val:.1f}%{'*' if star else ''})" for name, val, star in picks]
            result[construct][cls] = ", ".join(disp)

    out = pd.DataFrame(result).T
    out.index.name = "Construct"
    out.rename(columns=class_name_map, inplace=True)
    ordered_cols = [class_name_map[k] for k in class_name_map]
    out = out.reindex(columns=ordered_cols)
    return out


def summarize_likert_full(input_df: pd.DataFrame, vars_list: list[str], class_name_map: dict) -> pd.DataFrame:
    # Limit to existing & not excluded
    vars_list = [v for v in vars_list if v in input_df.columns and v not in EXCLUDE_VARS]
    # Keep only variables that appear in BCH (when available)
    if BCH_VARS:
        vars_list = [v for v in vars_list if v in BCH_VARS]
    if not vars_list:
        return pd.DataFrame()

    # BCH means and mask; fallback means
    bch_means, bch_mask = _class_means_bch_and_mask(input_df, vars_list)
    fb_means = _class_means(input_df, vars_list)

    # assemble cells "mean (RoundedLabel)" with star on fallback
    classes = (bch_means.index if not bch_means.empty else fb_means.index)
    out = pd.DataFrame(index=vars_list, columns=classes)
    for v in vars_list:
        for cls in classes:
            use_bch = False
            m = np.nan
            if (v in bch_means.columns) and (cls in bch_means.index) and pd.notna(bch_means.at[cls, v]):
                m = bch_means.at[cls, v]; use_bch = True
            else:
                if (v in fb_means.columns) and (cls in fb_means.index):
                    m = fb_means.at[cls, v]
            if pd.isna(m):
                out.at[v, cls] = "NA"
                continue
            rounded = int(np.floor(m + 0.5))
            label = _rounded_category_label(input_df, v, cls, rounded)
            star = "" if use_bch else "*"
            out.at[v, cls] = f"{m:.2f}{star}" + (f" ({label})" if label else "")

    out.rename(columns=class_name_map, inplace=True)
    ordered_cols = [class_name_map[k] for k in class_name_map]
    out = out.reindex(columns=ordered_cols)
    return out


def build_ordinal_modes(input_df: pd.DataFrame, ord_vars: list[str], class_name_map: dict) -> pd.DataFrame:
    """
    For each ordinal variable and class, report the single mode category and its share.
    Uses *_labels when available. Excludes 'other-like' categories.
    Output cell: "<label> (xx%)"
    """
    ord_vars = [v for v in ord_vars if v in input_df.columns and v not in EXCLUDE_VARS]
    if not ord_vars:
        return pd.DataFrame()

    lbl_cols = {v: (v + "_labels") for v in ord_vars if (v + "_labels") in input_df.columns}
    rows = {}
    for v in ord_vars:
        labels = input_df[lbl_cols[v]] if v in lbl_cols else input_df[v].astype(object)
        per_class = {}
        for cls, sub in input_df.groupby("CLASS", dropna=False):
            s = labels.loc[sub.index].dropna().astype(str).str.strip()
            if s.empty:
                per_class[cls] = ""; continue
            s = s[~s.map(_is_other_like)]
            if s.empty:
                per_class[cls] = ""; continue
            counts = s.value_counts()
            mode_label = counts.idxmax()
            pct = (counts.max() / counts.sum()) * 100.0
            per_class[cls] = f"{mode_label.split(':',1)[0]} ({pct:.0f}%)"
        rows[v] = per_class

    out = pd.DataFrame(rows).T
    out.rename(columns=class_name_map, inplace=True)
    out.index.name = "Ordinal variable"
    ordered_cols = [class_name_map[k] for k in class_name_map]
    out = out.reindex(columns=ordered_cols)
    return out


def build_aux_var_df(input_df: pd.DataFrame, class_defs: dict,
                     binarized_label_mapping: dict, constructs: dict,
                     include_constructs: list[str] | None = None,
                     ordinal_vars_override: list[str] | None = None) -> pd.DataFrame:

    class_name_map = {cls: info["name"] for cls, info in class_defs.items()}

    # --- Construct Top-3 (%Yes) ---
    default_constructs_to_percent = [
        'Second Speaker Model',
        'Second Speaker Rotation',
        'Other Power Sources',
        'Location Type',
        'Season',
        'Music Genre',
        'Stage Type'
    ]
    constructs_to_percent = include_constructs if include_constructs is not None else default_constructs_to_percent
    construct_top3 = build_top3_table(
        input_df,
        {k: v for k, v in constructs.items() if k in constructs_to_percent},
        binarized_label_mapping,
        class_name_map
    )

    # --- Ordinal modes (single most common category) ---
    ord_vars_default = ['Frequenc','Professi','Audience','NumberCo','SC_DifH','SC_DifV','N_MAIN','SWctHI']
    ord_vars = ordinal_vars_override if ordinal_vars_override is not None else ord_vars_default
    ord_vars = [v for v in ord_vars if v in input_df.columns]
    ordinal_modes = build_ordinal_modes(input_df, ord_vars, class_name_map)

    # --- Likert ALL variables (mean + mode share if labels exist) ---
    likert_comm = [v for v in ['PARTIC','NOPROF','FAMATM','NOWADV','INTCOM','NOFEE','PRIVAT','SELFOR'] if v in input_df.columns]
    likert_prac = [v for v in ['Phase','Limiter','Reducing','Orientat','FOHMeasu','DistrMea','Continge','Communic','Prognosi'] if v in input_df.columns]
    likert_comm_full = summarize_likert_full(input_df, likert_comm, class_name_map) if likert_comm else pd.DataFrame()
    likert_prac_full = summarize_likert_full(input_df, likert_prac, class_name_map) if likert_prac else pd.DataFrame()

    # --- Binary Vars (%Yes) – prefer BCH means when present (and star fallback) ---
    dummy_cols = set([c for cols in constructs.values() for c in cols])
    seed_binaries = [c for c in ['NOIS_APL'] if c in input_df.columns]
    candidates = []
    for c in input_df.columns:
        if c in dummy_cols or c in seed_binaries or c in ['CLASS','ID'] or c in EXCLUDE_VARS:
            continue
        s = pd.to_numeric(input_df[c], errors='coerce')
        vals = set(pd.unique(s.dropna()))
        if vals and (vals <= {0,1} or vals <= {1,2}):
            candidates.append(c)
    binary_vars = sorted(set(seed_binaries + candidates))
    # Keep only BCH-covered binaries when BCH vars are known
    if BCH_VARS:
        binary_vars = [v for v in binary_vars if v in BCH_VARS]

    bin_disp = pd.DataFrame()
    if binary_vars:
        bch_means, bch_mask = _class_means_bch_and_mask(input_df, binary_vars)
        fb_means = _class_means(input_df, binary_vars)

        classes = (bch_means.index if not bch_means.empty else fb_means.index)
        disp = pd.DataFrame(index=binary_vars, columns=classes)
        for v in binary_vars:
            for cls in classes:
                use_bch = False
                m = np.nan
                if (v in bch_means.columns) and (cls in bch_means.index) and pd.notna(bch_means.at[cls, v]):
                    m = bch_means.at[cls, v]; use_bch = True
                else:
                    if (v in fb_means.columns) and (cls in fb_means.index):
                        m = fb_means.at[cls, v]
                if pd.isna(m):
                    disp.at[v, cls] = ""
                    continue
                pct = _pct_yes_from_mean_value(m)
                disp.at[v, cls] = f"{pct:.1f}%{'' if use_bch else '*'}"

        bin_disp = disp
        bin_disp.rename(columns=class_name_map, inplace=True)
        ordered_cols = [class_name_map[k] for k in class_name_map]
        bin_disp = bin_disp.reindex(columns=ordered_cols)

    # --- Assemble stacked table ---
    sections = []
    if not construct_top3.empty:
        sections.append(pd.concat({"Construct Top-3 (%Yes)": construct_top3}, axis=0))
    if not ordinal_modes.empty:
        sections.append(pd.concat({"Ordinals (mode)": ordinal_modes}, axis=0))
    if not likert_comm_full.empty:
        sections.append(pd.concat({"Commerciality (Likert)": likert_comm_full}, axis=0))
    if not likert_prac_full.empty:
        sections.append(pd.concat({"Practices (Likert)": likert_prac_full}, axis=0))
    if not bin_disp.empty:
        sections.append(pd.concat({"Binary Vars (%Yes)": bin_disp}, axis=0))

    return (pd.concat(sections, axis=0) if sections else pd.DataFrame())