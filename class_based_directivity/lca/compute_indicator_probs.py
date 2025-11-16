# ===========================================================
# compute_indicator_probs.py
# -----------------------------------------------------------
# Purpose
#   Utilities to parse Mplus LCA outputs (.out, .dat), merge
#   case-level class probabilities (CPROBs), reconstruct full
#   item-response probabilities for nominal/ordinal indicators,
#   compute compact class summaries, and enrich a classifier
#   DataFrame. The public interface preserves the previous
#   function signature and output of `enrich_classifier_df`.
#
# Public entry points (stable):
#   - enrich_classifier_df(...)
#   - parse_savedata_info(...)
#   - parse_dat_file(...)
#   - parse_model_results(...)
# ===========================================================

from __future__ import annotations

from .utils import locate_model_documents
import re
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit

# -----------------------------------------------------------
# Savedata (.out, .dat) parsing
# -----------------------------------------------------------

def parse_savedata_info(out_file_path: str) -> list[str]:
    """
    Parse variable names from the 'Order and format of variables' block in Mplus .out.

    Behavior:
      - Case-insensitive search for the header.
      - Reads subsequent non-blank lines; takes first token on each line as the name.
      - Raises ValueError if header or names cannot be found.
    """
    with open(out_file_path, "r") as f:
        lines = f.readlines()

    # 1) Find header (case-insensitive)
    header_idx = None
    for i, line in enumerate(lines):
        if "order and format of variables" in line.lower():
            header_idx = i
            break
    if header_idx is None:
        raise ValueError(
            f"Could not find 'Order and format of variables' in {out_file_path}"
        )

    # 2) Skip blank lines after header
    j = header_idx + 1
    while j < len(lines) and not lines[j].strip():
        j += 1

    # 3) Collect variable names while lines are non-blank
    var_block: list[str] = []
    while j < len(lines) and lines[j].strip():
        name = lines[j].strip().split()[0]
        var_block.append(name)
        j += 1

    if not var_block:
        raise ValueError(
            f"Could not parse any variable names after header in {out_file_path}"
        )
    return var_block


def parse_dat_file(dat_file_path: str, var_names: Sequence[str]) -> pd.DataFrame:
    """
    Read Mplus savedata .dat (whitespace-delimited) with given column names.

    Rules:
      - Interprets CLASS and ID as floats on load, then casts to int.
      - Returns a DataFrame with the provided column order.
    """
    df = pd.read_csv(
        dat_file_path,
        delim_whitespace=True,
        header=None,
        names=list(var_names),
        dtype={"CLASS": float, "ID": float},
    )
    df["CLASS"] = df["CLASS"].astype(int)
    df["ID"] = df["ID"].astype(int)
    return df

def parse_model_results(out_file_path: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Parse 'MODEL RESULTS' and 'RESULTS IN PROBABILITY SCALE' sections from Mplus .out.

    Returns:
      - df_means:       class-specific nominal intercepts (logits), cols: CLASS, variable, estimate, se, pvalue
      - df_thresholds:  class-specific ordinal thresholds,          cols: CLASS, variable, threshold, estimate, se, pvalue
      - df_probs:       probability-scale item probabilities,       cols: CLASS, variable, category, prob, se, z, pvalue

    Notes:
      - 'Means' blocks are interpreted as nominal logits for categories 1..K-1; the reference (K-th) logit is 0.
      - Ordinal thresholds are used later to reconstruct full category probabilities.
    """
    text = open(out_file_path, "r").read()

    # 1) MODEL RESULTS block (truncate before 'Categorical Latent Variables' if present)
    try:
        model_txt = text.split("MODEL RESULTS", 1)[1]
    except IndexError:
        raise ValueError("No 'MODEL RESULTS' section found in .out file")
    if "Categorical Latent Variables" in model_txt:
        model_txt = model_txt.split("Categorical Latent Variables", 1)[0]

    # 2) Split by Latent Class
    splits = re.split(r"Latent Class\s+(\d+)", model_txt)[1:]
    means_rows: list[dict] = []
    thr_rows: list[dict] = []

    for idx in range(0, len(splits), 2):
        class_no = int(splits[idx])
        block = splits[idx + 1]

        # 2a) Means (until 'Thresholds' or 'Variances')
        if "Means" in block:
            end_marker = "Thresholds" if "Thresholds" in block else "Variances"
            means_txt = block.split("Means", 1)[1].split(end_marker, 1)[0]
            for ln in means_txt.strip().splitlines():
                parts = ln.split()
                if len(parts) >= 5:
                    var, est, se, _, p = parts[0], parts[1], parts[2], parts[3], parts[4]
                    means_rows.append(
                        {
                            "CLASS": class_no,
                            "variable": var,
                            "estimate": float(est),
                            "se": float(se),
                            "pvalue": float(p),
                        }
                    )

        # 2b) Thresholds
        if "Thresholds" in block:
            thr_txt = block.split("Thresholds", 1)[1]
            for ln in thr_txt.strip().splitlines():
                parts = ln.split()
                if len(parts) >= 5:
                    var_est = parts[0]  # e.g., SW_CONF$1
                    if "$" in var_est:
                        var, thr = var_est.split("$", 1)
                        thr = int(thr)
                    else:
                        var, thr = var_est, None
                    est, se, _, p = parts[1], parts[2], parts[3], parts[4]
                    thr_rows.append(
                        {
                            "CLASS": class_no,
                            "variable": var,
                            "threshold": thr,
                            "estimate": float(est),
                            "se": float(se),
                            "pvalue": float(p),
                        }
                    )

    df_means = pd.DataFrame(means_rows)
    df_thresholds = pd.DataFrame(thr_rows)

    # 3) RESULTS IN PROBABILITY SCALE block (trim out odds-ratio section if present)
    try:
        prob_txt = text.split("RESULTS IN PROBABILITY SCALE", 1)[1]
    except IndexError:
        raise ValueError("No 'RESULTS IN PROBABILITY SCALE' section found in .out file")

    if "LATENT CLASS ODDS RATIO RESULTS" in prob_txt:
        prob_txt = prob_txt.split("LATENT CLASS ODDS RATIO RESULTS", 1)[0]

    # Keep only from first 'Latent Class'
    prob_txt = prob_txt.split("Latent Class", 1)[-1]
    splits = re.split(r"Latent Class\s+(\d+)", prob_txt)[1:]

    prob_rows: list[dict] = []
    for idx in range(0, len(splits), 2):
        class_no = int(splits[idx])
        block = splits[idx + 1]
        current_var: Optional[str] = None

        for ln in block.splitlines():
            stripped = ln.strip()
            if not stripped:
                continue
            parts = stripped.split()
            # Variable header line (single token)
            if len(parts) == 1:
                current_var = parts[0]
                continue
            # Category line like: 'Category 1  0.123  0.045  2.7  0.01'
            if parts[0].startswith("Category"):
                # Some formats include 'Category > 1'; skip those gracefully
                try:
                    cat = int(parts[1])
                except ValueError:
                    continue
                est = float(parts[2])
                se = float(parts[3])
                z = float(parts[4])
                p = float(parts[5])
                prob_rows.append(
                    {
                        "CLASS": class_no,
                        "variable": current_var,
                        "category": cat,
                        "prob": est,
                        "se": se,
                        "z": z,
                        "pvalue": p,
                    }
                )

    df_probs = pd.DataFrame(prob_rows)
    return df_means, df_thresholds, df_probs


# -----------------------------------------------------------
# Label lookup from input classifier df
# -----------------------------------------------------------

def _first_label_mapping(df_like: pd.DataFrame, var_name: str) -> Optional[dict[int, str]]:
    """
    Find a column named '{var}_labels' (case-insensitive) in df_like and
    return the first-row mapping as {category:int -> label:str}. Supports:
      - dict styles {int->str}
      - list/tuple with 1-based categories
      - JSON-encoded dict strings
    Returns None if not found or not parseable.
    """
    target = f"{var_name.lower()}_labels"
    for col in df_like.columns:
        if col.lower() == target:
            val = df_like[col].dropna()
            if val.empty:
                return None
            mapping = val.iloc[0]
            if isinstance(mapping, dict):
                return {int(k): str(v) for k, v in mapping.items()}
            if isinstance(mapping, (list, tuple)):
                return {i + 1: str(lbl) for i, lbl in enumerate(mapping)}
            # Try JSON parse if string
            try:
                import json

                parsed = json.loads(mapping)
                if isinstance(parsed, dict):
                    return {int(k): str(v) for k, v in parsed.items()}
            except Exception:
                pass
    return None


# -----------------------------------------------------------
# Probability reconstruction helpers
# -----------------------------------------------------------

def _infer_nominal_basevars(df_means: pd.DataFrame) -> list[str]:
    """
    Infer nominal base variable names from df_means entries of the form 'VAR#k'.
    """
    return sorted(df_means["variable"].str.split("#").str[0].unique())


def _collect_logits_for_class(df_means: pd.DataFrame, var: str, cls: int) -> Optional[np.ndarray]:
    """
    Collect logits for a nominal variable for a given class.
    Rules:
      - Expects entries like 'VAR#1',..., 'VAR#(K-1)'.
      - Constructs a length-K vector with last logit fixed to 0.
      - Returns None if no rows are found for the class.
    """
    sub = df_means[(df_means["CLASS"] == cls) & (df_means["variable"].str.startswith(f"{var}#"))]
    if sub.empty:
        return None
    cats = sub["variable"].str.extract(r"#(\d+)$").astype(int)[0]
    K = int(cats.max()) + 1
    logits = np.full(K, -1e9)
    for k in range(1, K):
        row = sub[sub["variable"] == f"{var}#{k}"]
        if not row.empty:
            logits[k - 1] = float(row["estimate"].iloc[0])
    logits[-1] = 0.0
    return logits


def _softmax(x: Iterable[float]) -> np.ndarray:
    """
    Numerically stable softmax.
    """
    x = np.asarray(x, dtype=float)
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / ex.sum()


def _ordinal_probs_from_thresholds(df_thr: pd.DataFrame, ord_vars: Sequence[str]) -> pd.DataFrame:
    """
    Reconstruct ordinal category probabilities from thresholds using the logistic CDF.

    Returns rows with columns: CLASS, variable, category, prob.
    """
    rows: list[dict] = []
    for (cls, var), g in df_thr.groupby(["CLASS", "variable"]):
        if var not in ord_vars:
            continue
        g = g.sort_values("threshold")
        prev = 0.0
        for k, alpha in enumerate(g["estimate"], start=1):
            cdf = expit(alpha)
            rows.append({"CLASS": cls, "variable": var, "category": k, "prob": float(cdf - prev)})
            prev = cdf
        K = int(g["threshold"].max()) + 1
        rows.append({"CLASS": cls, "variable": var, "category": K, "prob": float(1 - prev)})
    return pd.DataFrame(rows)


def _build_tidy_probabilities(
    df_means: pd.DataFrame,
    df_thresholds: pd.DataFrame,
    df_probs: pd.DataFrame,
    ordinal_inds: Optional[Sequence[str]],
    nominal_inds: Optional[Sequence[str]],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """
    Build a tidy probability table combining:
      - Mplus probability-scale outputs if available
      - Nominal probabilities reconstructed via softmax of logits
      - Ordinal probabilities reconstructed from thresholds

    Returns:
      - tidy: rows (CLASS, variable, category, prob)
      - ordinal_list: resolved list of ordinal variables
      - nominal_list: resolved list of nominal variables
    """
    # 1) Start from Mplus probability-scale outputs
    tidy = df_probs[["CLASS", "variable", "category", "prob"]].copy()

    # 2) Add missing nominals via softmax of logits
    nominal_all = _infer_nominal_basevars(df_means)
    already_vars = tidy["variable"].unique().tolist()
    nominal_only = [v for v in nominal_all if v not in already_vars]

    extras: list[dict] = []
    classes = sorted(df_means["CLASS"].unique())
    for var in nominal_only:
        sub_all = df_means[df_means["variable"].str.startswith(f"{var}#")]
        if sub_all.empty:
            continue
        K = int(sub_all["variable"].str.extract(r"#(\d+)$").astype(int)[0].max()) + 1
        for cls in classes:
            logits = _collect_logits_for_class(df_means, var, cls)
            if logits is None:
                continue
            p = _softmax(logits)
            for k in range(1, K + 1):
                extras.append({"CLASS": cls, "variable": var, "category": k, "prob": float(p[k - 1])})
    if extras:
        tidy = pd.concat([tidy, pd.DataFrame(extras)], ignore_index=True)

    # 3) Replace ordinals with threshold-based reconstruction
    if ordinal_inds is None:
        ordinal_inds = sorted(df_thresholds["variable"].unique())
    df_ord = _ordinal_probs_from_thresholds(df_thresholds, ordinal_inds)
    tidy = tidy[~tidy["variable"].isin(ordinal_inds)]
    tidy = pd.concat([tidy, df_ord], ignore_index=True)

    # 4) Normalize within (CLASS, variable)
    tidy = (
        tidy.groupby(["CLASS", "variable"], group_keys=False)
        .apply(lambda g: g.assign(prob=g["prob"] / g["prob"].sum()))
        .reset_index(drop=True)
    )

    # 5) Resolve nominal list if not provided
    inferred_ord = set(df_thresholds["variable"])  # from thresholds
    if nominal_inds is None:
        nominal_inds = [v for v in nominal_all if v not in inferred_ord]
    if ordinal_inds is None:
        ordinal_inds = sorted(inferred_ord)

    return tidy, list(ordinal_inds), list(nominal_inds)


# -----------------------------------------------------------
# Wide pivots and summaries
# -----------------------------------------------------------

def _pivot_means_thresholds_probs(
    df_means: pd.DataFrame, df_thresholds: pd.DataFrame, df_probs: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Make wide tables exactly as before for means, thresholds, and Mplus probs.
    Column naming is preserved to keep downstream compatibility.
    """
    # 1) Means wide
    means_wide = df_means.pivot_table(index="CLASS", columns="variable", values=["estimate", "se", "pvalue"])
    means_wide.columns = [f"{var}_mean_{stat}" for stat, var in means_wide.columns]
    means_wide.reset_index(inplace=True)

    # 2) Thresholds wide
    thr_wide = df_thresholds.pivot_table(
        index="CLASS", columns=["variable", "threshold"], values=["estimate", "se", "pvalue"]
    )
    thr_wide.columns = [f"{var}_thr{thr}_{stat}" for stat, var, thr in thr_wide.columns]
    thr_wide.reset_index(inplace=True)

    # 3) Probability-scale wide (Mplus)
    probs_wide_mplus = df_probs.pivot_table(
        index="CLASS", columns=["variable", "category"], values=["prob", "se", "z", "pvalue"]
    )
    probs_wide_mplus.columns = [f"{var}_cat{cat}_{stat}" for stat, var, cat in probs_wide_mplus.columns]
    probs_wide_mplus.reset_index(inplace=True)

    return means_wide, thr_wide, probs_wide_mplus


def _pivot_all_probs_wide(tidy: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot tidy probabilities to wide format with columns '{var}_cat{cat}_prob'.
    """
    probs_wide_all = tidy.pivot_table(index="CLASS", columns=["variable", "category"], values="prob")
    probs_wide_all.columns = [f"{var}_cat{cat}_prob" for var, cat in probs_wide_all.columns]
    probs_wide_all.reset_index(inplace=True)
    return probs_wide_all


def _normalized_entropy(p: np.ndarray) -> float:
    """
    Normalized entropy complement in [0,1]. Returns 0 if degenerate or single-category.
    """
    p = p[(p > 0) & np.isfinite(p)]
    if len(p) <= 1:
        return 0.0
    H = -np.sum(p * np.log(p))
    return float(1 - H / np.log(len(p)))


def _median_category(p: np.ndarray, cats: np.ndarray) -> int:
    """
    Median category under discrete distribution p over ordered cats.
    """
    cdf = np.cumsum(p)
    return int(cats[np.searchsorted(cdf, 0.5)])


def _compute_summary_tables(
    tidy: pd.DataFrame,
    ordinal_inds: Sequence[str],
    nominal_inds: Sequence[str],
    input_classifier_df: pd.DataFrame,
) -> tuple[pd.DataFrame, ...]:
    """
    Compute per-variable class summaries and return a set of wide tables with
    suffixes matching the previous implementation.
    Returns (rep_type_w, rep_val_w, rep_lab_w, mode_cat_w, mode_lab_w, mode_prob_w,
             margin_w, cert_w, median_w, exp_w, sd_w).
    """
    ord_set = set(ordinal_inds)

    # 1) Build summary rows
    summary: list[dict] = []
    label_cache: dict[str, Optional[dict[int, str]]] = {}

    for (cls, var), g in tidy.groupby(["CLASS", "variable"]):
        g = g.sort_values("category")
        cats = g["category"].to_numpy()
        p = g["prob"].to_numpy()

        i_max = int(np.argmax(p))
        mode_cat = int(cats[i_max])
        mode_p = float(p[i_max])
        top2 = float(np.sort(p)[-2]) if len(p) > 1 else 0.0
        cert = _normalized_entropy(p)
        median = _median_category(p, cats)

        if var not in label_cache:
            label_cache[var] = _first_label_mapping(input_classifier_df, var)
        labmap = label_cache[var]
        mode_lab = labmap.get(mode_cat) if isinstance(labmap, dict) else None

        if var in ord_set:
            exp = float((cats * p).sum())
            sd = float(np.sqrt((cats ** 2 * p).sum() - exp ** 2))
            rep_type, rep_val, rep_lab = "expectation", exp, None
        else:
            exp, sd = np.nan, np.nan
            rep_type, rep_val, rep_lab = "mode", mode_cat, mode_lab

        summary.append(
            {
                "CLASS": cls,
                "variable": var,
                "mode_cat": mode_cat,
                "mode_label": mode_lab,
                "mode_prob": mode_p,
                "top2_margin": top2,
                "certainty": cert,
                "median_cat": median if var in ord_set else np.nan,
                "expectation": exp if var in ord_set else np.nan,
                "sd_score": sd if var in ord_set else np.nan,
                "rep_type": rep_type,
                "rep_value": rep_val,
                "rep_label": rep_lab,
            }
        )

    summary_df = pd.DataFrame(summary)

    # 2) Wide helpers
    def _wide(df_: pd.DataFrame, col: str) -> pd.DataFrame:
        w = df_.pivot(index="CLASS", columns="variable", values=col)
        w.columns = [f"{v}_{col}" for v in w.columns]
        return w.reset_index()

    rep_type_w = _wide(summary_df, "rep_type")
    rep_val_w = _wide(summary_df, "rep_value")
    rep_lab_w = _wide(summary_df, "rep_label")
    mode_cat_w = _wide(summary_df, "mode_cat")
    mode_lab_w = _wide(summary_df, "mode_label")
    mode_prob_w = _wide(summary_df, "mode_prob")
    margin_w = _wide(summary_df, "top2_margin")
    cert_w = _wide(summary_df, "certainty")
    median_w = _wide(summary_df, "median_cat")
    exp_w = _wide(summary_df, "expectation")
    sd_w = _wide(summary_df, "sd_score")

    return (
        rep_type_w,
        rep_val_w,
        rep_lab_w,
        mode_cat_w,
        mode_lab_w,
        mode_prob_w,
        margin_w,
        cert_w,
        median_w,
        exp_w,
        sd_w,
    )


# -----------------------------------------------------------
# Duplicate probability columns cleanup
# -----------------------------------------------------------

def _cleanup_prob_suffixes(df_out: pd.DataFrame) -> pd.DataFrame:
    """
    Drop or rename duplicate probability columns of the form '{base}_{x|y|z}'.

    Rules:
      - Pattern: ^(.+_cat\d+_prob)_([xyz])$
      - Drop the '_x' variant, rename '_y' and '_z' to the base.
    """
    dup_re = re.compile(r"^(.+_cat\d+_prob)_([xyz])$")
    for col in list(df_out.columns):
        m = dup_re.match(col)
        if not m:
            continue
        base, suf = m.group(1), m.group(2)
        if suf == "x":
            df_out.drop(columns=[col], inplace=True)
        else:
            df_out.rename(columns={col: base}, inplace=True)
    return df_out


# -----------------------------------------------------------
# Public orchestrator
# -----------------------------------------------------------

def get_item_probabilities(
    input_classifier_df: pd.DataFrame,
    base_folder: str,
    model_number: int,
    class_number: int,
    ordinal_inds: Optional[Sequence[str]] = None,
    nominal_inds: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    Enrich the classifier DataFrame with LCA artifacts and summaries.

    Steps:
      1) Locate Mplus artifacts (.out, .dat) for the given model and class.
      2) Read savedata (.dat) and merge ID, CLASS, and CPROB* columns.
      3) Parse model results (.out): means (logits), thresholds, and probability-scale outputs.
      4) Pivot means/thresholds/probability-scale to wide tables with stable names.
      5) Build tidy probabilities combining Mplus outputs with softmaxed nominals and ordinal reconstructions.
      6) Pivot all probabilities to wide ('..._cat#_prob').
      7) Compute summary tables (mode, expectation, certainty, etc.) and pivot wide.
      8) Merge everything back into the classifier df by CLASS.
      9) Clean up duplicate probability columns ('_x','_y','_z' suffixes).

    Returns:
      - DataFrame identical in columns and values to the previous implementation.
    """
    # 1) Locate artifacts
    _, out_file, dat_file = locate_model_documents(base_folder, model_number, class_number)

    # 2) Read savedata and merge CPROB columns
    var_names = parse_savedata_info(out_file)
    df_dat = parse_dat_file(dat_file, var_names)
    cprob_cols = [c for c in df_dat.columns if c.upper().startswith("CPROB")]

    df = input_classifier_df.merge(df_dat[["ID", "CLASS"] + cprob_cols], on="ID", how="left")

    # 3) Parse model results
    df_means, df_thresholds, df_probs = parse_model_results(out_file)

    # 4) Pivot wide blocks (means, thresholds, Mplus probs)
    means_wide, thr_wide, probs_wide_mplus = _pivot_means_thresholds_probs(
        df_means, df_thresholds, df_probs
    )

    # 5) Build tidy probabilities, resolve ordinal/nominal lists
    tidy, ordinal_resolved, nominal_resolved = _build_tidy_probabilities(
        df_means, df_thresholds, df_probs, ordinal_inds, nominal_inds
    )

    # 6) Wide probabilities for all vars
    probs_wide_all = _pivot_all_probs_wide(tidy)

    # 7) Summary tables (wide)
    (
        rep_type_w,
        rep_val_w,
        rep_lab_w,
        mode_cat_w,
        mode_lab_w,
        mode_prob_w,
        margin_w,
        cert_w,
        median_w,
        exp_w,
        sd_w,
    ) = _compute_summary_tables(tidy, ordinal_resolved, nominal_resolved, input_classifier_df)

    # 8) Final merge on CLASS
    df_out = (
        df.merge(means_wide, on="CLASS", how="left")
        .merge(thr_wide, on="CLASS", how="left")
        .merge(probs_wide_mplus, on="CLASS", how="left")
        .merge(probs_wide_all, on="CLASS", how="left")
        .merge(rep_type_w, on="CLASS", how="left")
        .merge(rep_val_w, on="CLASS", how="left")
        .merge(rep_lab_w, on="CLASS", how="left")
        .merge(mode_cat_w, on="CLASS", how="left")
        .merge(mode_lab_w, on="CLASS", how="left")
        .merge(mode_prob_w, on="CLASS", how="left")
        .merge(margin_w, on="CLASS", how="left")
        .merge(cert_w, on="CLASS", how="left")
        .merge(median_w, on="CLASS", how="left")
        .merge(exp_w, on="CLASS", how="left")
        .merge(sd_w, on="CLASS", how="left")
    )

    # 9) Duplicate probability columns cleanup
    df_out = _cleanup_prob_suffixes(df_out)

    return df_out