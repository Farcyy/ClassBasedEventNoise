# ===========================================================
# assign_reference_speaker.py
# -----------------------------------------------------------
# Purpose
#   Build numeric speaker features, fit normalization+imputation
#   on the reference catalog, reduce dimensionality with PCA,
#   and assign each survey speaker to its single nearest reference
#   model in PCA space (1-NN). Includes utilities for evaluation
#   and merging results back into event sheets.
#
# Contents (order)
#   1) Parse & feature prep
#      - parse_driver_size
#      - create_speaker_feature_columns
#      - split_by_speaker_type
#   2) Normalize & impute (fit on reference, apply to new)
#      - fit_normalize_impute
#      - apply_normalize_impute
#   3) PCA on reference
#      - fit_pca
#   4) 1-NN assignment helpers
#      - predict_knn                
#      - compute_rmse_to_assigned   
#   5) Reporting / summaries
#      - ref_ref_rmse_stats
#      - build_assignment_summary
#   6) Merge back to main df
#      - merge_reference_speakers
# ===========================================================

from __future__ import annotations

import re
from typing import Iterable, Tuple, List, Optional, Sequence, Dict
import numpy as np
import pandas as pd
from pandas import DataFrame

from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import QuantileTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier

import matplotlib.pyplot as plt


# -----------------------------------------------------------
# 1) Parse and prepare helpers
# -----------------------------------------------------------

def parse_driver_size(text: object) -> float:
    """
    Parse largest numeric token in driver size text.
    Behavior:
      - Extract first floating number (e.g., 12 or 12.5) from any string.
      - Return np.nan if no number is found or value is NA.
    Rules:
      - Input may be mixed text like '12" LF + 1" HF'.
    """
    # 1) Fast NA guard
    if pd.isna(text):
        return np.nan
    # 2) Regex for first numeric token
    m = re.search(r"(\d+(?:\.\d+)?)", str(text))
    return float(m.group(1)) if m else np.nan

def create_speaker_feature_columns(df_raw: DataFrame) -> DataFrame:
    """
    Build a modeling-ready DataFrame with numeric features.
    Behavior:
      - Select and rename core columns.
      - Parse driver size to float.
      - Convert H/V directivity (deg) into coverage factors 1 - angle/360.
    Rules:
      - Returns new DataFrame with stable column names.
    """
    # 1) Select columns and coerce numerics
    df = pd.DataFrame({
        "Brand":   df_raw.get("Brand"),
        "Model":   df_raw.get("Model"),
        "SpkType": df_raw["Speaker Type"],
        "RMSnormW": pd.to_numeric(df_raw["Continuous_RMS_norm_W"], errors="coerce"),
        "DrvSizeRaw": df_raw["Driver Size (largest in inch)"],
        "SPLnormB": pd.to_numeric(df_raw["Max_SPL_norm_dB"], errors="coerce"),
        "SensNorm": pd.to_numeric(df_raw["Sensitivity_norm_dB"], errors="coerce"),
        "VDirVert": pd.to_numeric(df_raw["Vertical Directivity"], errors="coerce"),
        "HDirHorz": pd.to_numeric(df_raw["Horizontal Directivity"], errors="coerce"),
        "LowFq3dB": pd.to_numeric(df_raw["Low-frequency response (-3dB)"], errors="coerce"),
        "CabVol":   pd.to_numeric(df_raw["Cabinet Volume"], errors="coerce"),
    })

    # 2) Feature engineering
    df["DrvSize"]  = df["DrvSizeRaw"].map(parse_driver_size)            # 2a) parse driver inches
    df["VDirVert"] = 1.0 - (df["VDirVert"] / 360.0)                     # 2b) vertical coverage factor
    df["HDirHorz"] = 1.0 - (df["HDirHorz"] / 360.0)                     # 2c) horizontal coverage factor

    # 3) Drop raw helper
    return df.drop(columns=["DrvSizeRaw"])

def split_by_speaker_type(df: DataFrame) -> Tuple[DataFrame, DataFrame]:
    """
    Split table into (tops+line arrays, subwoofers).
    Behavior:
      - Return a tuple: (df_mains, df_subs).
    Rules:
      - Preserves original columns and index.
    """
    # 1) Filter for mains (line arrays + top speakers)
    mains = df[df["SpkType"].isin(["LineArray", "TopSpeaker"])].copy()
    # 2) Filter for subs
    subs = df[df["SpkType"] == "SubWoofer"].copy()
    return mains, subs

# Exclude Speaker Model
def exclude_speaker_models(
    df: pd.DataFrame,
    *,
    col: str = "Model",
    exact: list[str] | None = None,
    contains: list[str] | None = None,
    regex: list[str] | None = None,
    case: bool = False
) -> pd.DataFrame:
    """
    Return df with rows removed where df[col] matches any of:
      - exact: exact string equality
      - contains: substring checks (case-insensitive by default)
      - regex: regular expressions (case-insensitive by default)

    Notes
      - Silently ignores missing 'col' and returns df unchanged.
      - Prints a short summary of what was excluded.
    """
    if col not in df.columns:
        print(f"[Ref] Column '{col}' not found; no exclusions applied.")
        return df

    s = df[col].astype(str)
    mask = pd.Series(False, index=df.index)

    if exact:
        mask |= s.isin(exact)

    if contains:
        parts = [s.str.contains(pat, case=case, na=False) for pat in contains]
        if parts:
            mask |= np.logical_or.reduce(parts)

    if regex:
        flags = 0 if case else re.IGNORECASE
        parts = [s.str.contains(pat, case=case, na=False, regex=True, flags=flags) for pat in regex]
        if parts:
            mask |= np.logical_or.reduce(parts)

    n_drop = int(mask.sum())
    if n_drop:
        dropped = sorted(s[mask].unique().tolist())
        print(f"[Ref] Excluding {n_drop} row(s) by '{col}': {dropped}")
        return df.loc[~mask].copy()

    print("[Ref] No model exclusions applied.")
    return df

# -----------------------------------------------------------
# 2) Reference normalization and imputation
# -----------------------------------------------------------

def fit_normalize_impute(
    ref_df: DataFrame,
    feat_list: Iterable[str],
    random_state: int = 42
) -> Tuple[np.ndarray, QuantileTransformer, IterativeImputer]:
    """
    Fit quantile-to-normal transform and iterative imputer on reference set.
    Behavior:
      - QuantileTransformer maps marginals to Normal(0,1) by ranks.
      - IterativeImputer(RandomForest) imputes missing values.
    Rules:
      - Returns (X_ref_imp, qt, imp) for reuse on new data.
    """
    # 1) Slice reference features
    X = ref_df[list(feat_list)]
    # 2) Rank-based normal transform
    qt = QuantileTransformer(output_distribution="normal", random_state=random_state)
    X_qn = qt.fit_transform(X)
    # 3) Iterative imputation with RF base estimator
    imp = IterativeImputer(
        estimator=RandomForestRegressor(
            n_estimators=250, min_samples_leaf=5, random_state=random_state, n_jobs=-1
        ),
        random_state=random_state,
        max_iter=10,
        sample_posterior=False,
    )
    X_imp = imp.fit_transform(X_qn)
    return X_imp, qt, imp

def apply_normalize_impute(
    df: DataFrame,
    feat_list: Iterable[str],
    qt: QuantileTransformer,
    imp: IterativeImputer
) -> np.ndarray:
    """
    Apply fitted normalizer and imputer to new data.
    Behavior:
      - Transform columns in feat_list using qt then imp.
    Rules:
      - Returns numpy array with same column order as feat_list.
    """
    # 1) Quantile-to-normal transform
    X_qn = qt.transform(df[list(feat_list)])
    # 2) Impute
    X_imp = imp.transform(X_qn)
    return X_imp

# -----------------------------------------------------------
# 3) PCA fitting and diagnostics
# -----------------------------------------------------------

def fit_pca(
    X_ref: np.ndarray,
    var_threshold: float = 0.90,
    whiten: bool = True,
    random_state: int = 42
) -> Tuple[PCA, PCA, int, np.ndarray]:
    """
    Fit PCA and select number of components by cumulative variance.
    Behavior:
      - Fit full PCA to get explained variance ratios.
      - Choose smallest n with cumvar >= var_threshold.
      - Refit PCA with n_components.
    Rules:
      - Returns (pca, pca_full, n_components, cum_var).
    """
    # 1) Full PCA for spectrum
    pca_full = PCA(random_state=random_state, whiten=whiten).fit(X_ref)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    # 2) Choose n to hit threshold
    n_choose = int(np.searchsorted(cum_var, var_threshold) + 1)
    # 3) Refit compact PCA
    pca = PCA(n_components=n_choose, random_state=random_state, whiten=whiten).fit(X_ref)
    return pca, pca_full, n_choose, cum_var

def plot_pca_scree(pca_full: PCA, title: str = "PCA Scree") -> None:
    """
    Plot per-component and cumulative explained variance.
    Behavior:
      - Two simple line plots for quick inspection.
    Rules:
      - Uses default matplotlib styling.
    """
    # 1) Per-component variance
    var = pca_full.explained_variance_ratio_
    plt.figure(figsize=(6, 4))
    plt.plot(np.arange(1, len(var) + 1), var, "o-")
    plt.title(title)
    plt.xlabel("PC")
    plt.ylabel("Variance ratio")
    plt.grid(True)
    plt.show()

    # 2) Cumulative variance with 90 pct line
    cum = np.cumsum(var)
    plt.figure(figsize=(6, 4))
    plt.plot(np.arange(1, len(cum) + 1), cum, "o-")
    plt.axhline(0.90, color="gray", linestyle="--")
    plt.title(title + " (cumulative)")
    plt.xlabel("PC")
    plt.ylabel("Cumulative")
    plt.grid(True)
    plt.show()

def print_top_loadings(pca: PCA, feat_names: Iterable[str], top_k: int = 3) -> None:
    """
    Print strongest absolute loadings per component.
    Behavior:
      - For each PC, list top_k features by abs(loading).
    Rules:
      - ASCII only prints; no unicode arrows.
    """
    names = list(feat_names)
    for i, comp in enumerate(pca.components_, start=1):
        idx = np.argsort(np.abs(comp))[::-1][:top_k]
        print(f"PC{i}:")
        for j in idx:
            print(f"  {names[j]:>12s} -> {comp[j]:+0.3f}")
        print()

# -----------------------------------------------------------
# 4) kNN training and inference (simple 1-NN)
# -----------------------------------------------------------

def predict_knn(
    Z_ref: np.ndarray,
    ref_models: Iterable[object],
    Z_new: np.ndarray,
    *,
    metric: str = "euclidean",
    weights: str = "distance",
    ref_types: Optional[Iterable[object]] = None,
    new_types: Optional[Iterable[object]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Unified KNN-based assignment with optional type-restricted NN2 fallback.

    Modes
    -----
    1) Plain 1-NN (used when ref_types or new_types is None):
       - Fits KNeighborsClassifier(n_neighbors=1, weights=weights, metric=metric).
       - Returns:
           preds : (n_new,) object
           dists : (n_new,) float, distances to NN1
           idx   : (n_new,) int, indices of NN1 in Z_ref

    2) Global 1-NN with type fallback to NN2 (used when both ref_types and new_types provided):
       - Computes full pairwise squared distances in PCA space.
       - Picks NN1; if ref_type != desired new_type, falls back to NN2.
       - Returns:
           preds : (n_new,) object
           dists : (n_new,) float, distance to chosen neighbor (NN1 or NN2)
           idx   : (n_new,) int, index of chosen neighbor in Z_ref

    Notes
    -----
    - This function ALWAYS returns 1-D arrays for dists and idx.
    - Only metric='euclidean' is supported to keep legacy behavior identical.
    """
    # 1) Guard: match legacy behavior
    if metric != "euclidean":
        raise ValueError("predict_knn currently supports only metric='euclidean'.")

    # 2) Mode 2: global 1-NN with type fallback to NN2
    if (ref_types is not None) and (new_types is not None):
        ref_models_ser = pd.Series(list(ref_models)).reset_index(drop=True)
        ref_types_ser  = pd.Series(list(ref_types)).reset_index(drop=True)
        new_types_ser  = pd.Series(list(new_types)).reset_index(drop=True)

        n_new = int(Z_new.shape[0])
        preds  = np.empty(n_new, dtype=object)
        dists  = np.full(n_new, np.nan, dtype=float)
        ref_ix = np.full(n_new, -1, dtype=int)

        # 3) Pairwise squared distances (broadcasted): d2 shape (n_new, n_ref)
        diff = Z_new[:, None, :] - Z_ref[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)

        # 4) Choose NN1; if type mismatch and possible, fall back to NN2
        for i in range(n_new):
            order = np.argsort(d2[i])
            if order.size == 0:
                continue  # leave NaNs in outputs
            j_choice = int(order[0])
            want = new_types_ser.iloc[i]
            r_type = ref_types_ser.iloc[j_choice]
            if pd.notna(want) and pd.notna(r_type) and (str(r_type) != str(want)):
                if order.size >= 2:
                    j_choice = int(order[1])  # NN2 fallback

            preds[i]  = ref_models_ser.iloc[j_choice]
            dists[i]  = float(np.sqrt(d2[i, j_choice]))
            ref_ix[i] = j_choice

        return preds, dists, ref_ix

    # 5) Mode 1: plain 1-NN via scikit-learn
    y_ref_ser = pd.Series(list(ref_models))
    knn = KNeighborsClassifier(n_neighbors=1, weights=weights, metric=metric)
    knn.fit(Z_ref, y_ref_ser)

    preds = knn.predict(Z_new)
    d2, ix = knn.kneighbors(Z_new, n_neighbors=1, return_distance=True)

    # Flatten to 1-D for consistency
    dists_1d = np.asarray(d2).ravel()
    idx_1d   = np.asarray(ix).ravel()
    return preds, dists_1d, idx_1d

def compute_rmse_to_assigned(
    X_sur: np.ndarray,
    X_ref: np.ndarray,
    pred_labels: pd.Series,
    ref_models: pd.Series
) -> np.ndarray:
    """RMSE in normalized feature space between each survey row and its assigned reference model."""
    idx_map = {m: j for j, m in enumerate(ref_models)}
    out = np.full(len(pred_labels), np.nan, dtype=float)
    for i, lbl in enumerate(pred_labels):
        j = idx_map.get(lbl, None)
        if j is not None:
            diff = X_sur[i] - X_ref[j]
            out[i] = float(np.sqrt(np.mean(diff**2)))
    return out

# -----------------------------------------------------------
# 5) Reporting
# -----------------------------------------------------------

def ref_ref_rmse_stats(X_ref: np.ndarray) -> dict:
    """Pairwise RMSE stats (mean/median/std/min/max/n_pairs) across a reference matrix."""
    n = X_ref.shape[0]
    if n < 2:
        return {"mean": np.nan, "median": np.nan, "std": np.nan, "min": np.nan, "max": np.nan, "n_pairs": 0}
    vals: List[float] = []
    for i in range(n - 1):
        for j in range(i + 1, n):
            diff = X_ref[i] - X_ref[j]
            vals.append(float(np.sqrt(np.mean(diff**2))))
    vals_np = np.array(vals, dtype=float)
    return {
        "mean": float(np.mean(vals_np)),
        "median": float(np.median(vals_np)),
        "std": float(np.std(vals_np, ddof=1)) if vals_np.size > 1 else 0.0,
        "min": float(np.min(vals_np)),
        "max": float(np.max(vals_np)),
        "n_pairs": int(vals_np.size),
    }

def build_assignment_summary(out_assign: pd.DataFrame, reference_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a tidy summary grouped by assigned reference model:
      RefModel | Brand | SpkType | Count | MeanRefRMSE | MedianRefRMSE | StdRefRMSE | MinRefRMSE | MaxRefRMSE | MeanNN_Dist?
    """
    req = {"AssignedRefModel", "RefMatchRMSE"}
    missing = req - set(out_assign.columns)
    if missing:
        raise KeyError(f"out_assign missing required columns: {sorted(missing)}")

    aggs = {
        "AssignedRefModel": "size",
        "RefMatchRMSE": ["mean", "median", "std", "min", "max"],
    }
    has_nn = "NN_Dist" in out_assign.columns
    if has_nn:
        aggs["NN_Dist"] = ["mean"]

    grp = out_assign.groupby("AssignedRefModel").agg(aggs)
    # Flatten
    new_cols = []
    for c, s in grp.columns:
        if c == "AssignedRefModel" and s == "size": new_cols.append("Count")
        elif c == "RefMatchRMSE" and s == "mean":  new_cols.append("MeanRefRMSE")
        elif c == "RefMatchRMSE" and s == "median":new_cols.append("MedianRefRMSE")
        elif c == "RefMatchRMSE" and s == "std":   new_cols.append("StdRefRMSE")
        elif c == "RefMatchRMSE" and s == "min":   new_cols.append("MinRefRMSE")
        elif c == "RefMatchRMSE" and s == "max":   new_cols.append("MaxRefRMSE")
        elif c == "NN_Dist" and s == "mean":       new_cols.append("MeanNN_Dist")
        else: new_cols.append(f"{c}_{s}")
    grp.columns = new_cols
    grp = grp.reset_index().rename(columns={"AssignedRefModel": "RefModel"})

    # Merge metadata
    meta_cols = [c for c in ["Model", "Brand", "SpkType"] if c in reference_df.columns]
    meta = reference_df.loc[:, meta_cols].drop_duplicates(subset="Model").rename(columns={"Model": "RefModel"})
    summary = grp.merge(meta, on="RefModel", how="left")

    # Order & round
    ordered = ["RefModel"] + [c for c in ["Brand", "SpkType"] if c in summary.columns] + \
              ["Count", "MeanRefRMSE", "MedianRefRMSE", "StdRefRMSE", "MinRefRMSE", "MaxRefRMSE"]
    if has_nn:
        ordered += ["MeanNN_Dist"]

    summary = summary.loc[:, ordered].sort_values(["Count", "MeanRefRMSE"], ascending=[False, True]).reset_index(drop=True)
    num_cols = [c for c in summary.columns if c not in {"RefModel", "Brand", "SpkType"}]
    summary[num_cols] = summary[num_cols].astype(float).round(3)
    return summary

# -----------------------------------------------------------
# 6) Merge reference fields back master df
# -----------------------------------------------------------

def merge_reference_speakers(
    master_df: pd.DataFrame,
    speaker_df: pd.DataFrame,
    *,
    merge_fields: Optional[Sequence[str]] = None,
    exclude_fields: Sequence[str] = ("NN_Dist", "TypeMismatch"),
    speaker_types: Sequence[str] = ("TopSpeaker", "LineArray", "SubWoofer"),
    n_slots: int = 4,
    enable_contains_match: bool = True,
    alias_separators: str = r"[;,/|]"  # split multi-alias cells if present
) -> pd.DataFrame:
    """
    Merge technical/assignment data into a master event table that has slot-style columns like:
      * TopSpeakerBrand1, TopSpeakerModel1, ..., TopSpeakerBrand4, TopSpeakerModel4
      * LineArrayBrand#, LineArrayModel#, ...
      * SubWooferBrand#, SubWooferModel#, ...

    Matching order per slot:
      * exact (Brand, Model)
      * contains-based (if enable_contains_match=True): substring match on both brand and model
      * alias (exact, then contains) if an alias column exists in speaker_df

    Parameters
    ----------
    master_df : DataFrame
        Your master event table with slot columns.
    speaker_df : DataFrame
        Table that holds per-(Brand,Model) rows and the technical fields you want to pull in
        (e.g., from `out_assign`). Must contain columns for brand/model (case-insensitive).
        May include one or more alias columns (name contains 'alias', case-insensitive).
    merge_fields : list[str] or None
        Base fields to copy into each slot (not prefixed). If None, uses available defaults:
        ["AssignedRefModel", "RefMatchRMSE", "Cardioid Mode", "NN_Dist", "TypeMismatch"] ∩ speaker_df.columns.
    exclude_fields : sequence[str]
        Base fields to exclude from merging (default filters out 'NN_Dist' and 'TypeMismatch').
        Use exclude_fields=() to allow everything in merge_fields.
    speaker_types : sequence of str
        Types to iterate (prefix for slot columns).
    n_slots : int
        Number of slots per speaker type in master_df (default 4).
    enable_contains_match : bool
        If True, allow substring 'contains' fallback before alias lookup.
    alias_separators : regex str
        Delimiters used to split multi-alias cells in alias columns.

    Returns
    -------
    DataFrame
        A copy of master_df with new columns per slot:
        f"{Type}_{Field}{i}" for each Field in the final field list and i in 1..n_slots.

    Notes
    -----
    * By default, 'NN_Dist' and 'TypeMismatch' are excluded to avoid creating columns like
      'LineArray_NN_Dist1' or 'TopSpeaker_TypeMismatch4'. Override via exclude_fields.
    """
    df = master_df.copy()

    # 1) Detect brand/model/alias columns (case-insensitive)
    lc_cols = {c.lower(): c for c in speaker_df.columns}
    brand_col = next((lc_cols[c] for c in lc_cols if "brand" in c), None)
    model_col = next((lc_cols[c] for c in lc_cols if "model" in c), None)
    alias_cols = [lc_cols[c] for c in lc_cols if "alias" in c]
    if brand_col is None or model_col is None:
        raise KeyError("speaker_df must contain brand/model columns (case-insensitive match on 'brand' / 'model').")

    # 2) Decide which fields to merge (apply exclude_fields last)
    default_candidates = ["AssignedRefModel", "RefMatchRMSE", "Cardioid Mode", "NN_Dist", "TypeMismatch"]
    if merge_fields is None:
        want_fields = [f for f in default_candidates if f in speaker_df.columns]
    else:
        want_fields = [f for f in merge_fields if f in speaker_df.columns]
    blocked = set(map(str, exclude_fields or ()))
    merge_fields_final = [f for f in want_fields if f not in blocked]
    if not merge_fields_final:
        raise KeyError(
            "No mergeable fields after applying exclude_fields. "
            f"Requested={want_fields}, excluded={sorted(blocked)}, available={list(speaker_df.columns)}"
        )

    # 3) Deduplicate base rows and build lookups
    reference = speaker_df.drop_duplicates(subset=[brand_col, model_col], keep="first").copy()

    def canon(s: object) -> str:
        return str(s).strip().lower()

    # (a) Model lookup: (brand, model) -> (orig_key, tech_dict)
    model_lookup: Dict[Tuple[str, str], Tuple[Tuple[object, object], Dict[str, object]]] = {}
    for _, row in reference.iterrows():
        b, m = row[brand_col], row[model_col]
        if pd.isna(b) or pd.isna(m):
            continue
        key = (canon(b), canon(m))
        tech = {fld: row[fld] for fld in merge_fields_final}
        model_lookup[key] = ((b, m), tech)

    # (b) Alias lookup: (brand, alias) -> (orig_key, tech_dict)
    alias_lookup: Dict[Tuple[str, str], Tuple[Tuple[object, object], Dict[str, object]]] = {}
    if alias_cols:
        for _, row in reference.iterrows():
            b, m = row[brand_col], row[model_col]
            if pd.isna(b) or pd.isna(m):
                continue
            tech = {fld: row[fld] for fld in merge_fields_final}
            for ac in alias_cols:
                val = row.get(ac, pd.NA)
                if pd.isna(val):
                    continue
                parts = re.split(alias_separators, str(val)) if re.search(alias_separators, str(val)) else [str(val)]
                for alias in (p.strip() for p in parts if p.strip()):
                    alias_lookup[(canon(b), canon(alias))] = ((b, m), tech)

    # 4) Matching loop over slots
    matched_keys = set()
    exact_cnt = contains_cnt = alias_cnt = 0
    unmatched_rows: List[Dict[str, str]] = []

    for sp in speaker_types:
        for i in range(1, n_slots + 1):
            bcol, mcol = f"{sp}Brand{i}", f"{sp}Model{i}"
            if bcol not in df.columns or mcol not in df.columns:
                continue

            # Create only the destination columns we actually merge (after exclude_fields)
            for fld in merge_fields_final:
                dest = f"{sp}_{fld}{i}"
                if dest not in df.columns:
                    df[dest] = pd.NA

            subset = df.loc[:, [bcol, mcol]].rename(columns={bcol: "__B__", mcol: "__M__"})
            for idx, br, mo in subset.itertuples(index=True, name=None):
                if pd.isna(br) and pd.isna(mo):
                    continue

                br_s, mo_s = str(br), str(mo)
                key_exact = (canon(br_s), canon(mo_s))
                tech = None

                # (1) exact
                hit = model_lookup.get(key_exact)
                if hit is not None:
                    (bb, mm), tech = hit
                    matched_keys.add((bb, mm))
                    exact_cnt += 1
                else:
                    # (2) contains (substring on both brand and model)
                    if enable_contains_match:
                        br_low, mo_low = key_exact
                        for (b_key, m_key), (orig_key, tech_val) in model_lookup.items():
                            if b_key in br_low and m_key in mo_low:
                                tech = tech_val
                                matched_keys.add(orig_key)
                                contains_cnt += 1
                                break

                    # (3) alias (exact then contains)
                    if tech is None and alias_lookup:
                        hit_alias = alias_lookup.get(key_exact)
                        if hit_alias is not None:
                            orig_key, tech = hit_alias
                            matched_keys.add(orig_key)
                            alias_cnt += 1
                        else:
                            br_low, mo_low = key_exact
                            for (b_alias, m_alias), (orig_key, tech_val) in alias_lookup.items():
                                if b_alias in br_low and m_alias in mo_low:
                                    tech = tech_val
                                    matched_keys.add(orig_key)
                                    alias_cnt += 1
                                    break

                # (4) write or record unmatched
                if tech is None:
                    unmatched_rows.append({"Type": f"{sp}{i}", "Brand": br_s, "Model": mo_s})
                else:
                    for fld, val in tech.items():
                        df.at[idx, f"{sp}_{fld}{i}"] = val

    # 5) Reporting
    unmatched_df = pd.DataFrame(unmatched_rows, columns=["Type", "Brand", "Model"])
    all_ref_keys = {(b, m) for (b, m), _tech in model_lookup.values()}
    unused = [{"Brand": b, "Model": m} for (b, m) in all_ref_keys - matched_keys]

    print("\nExact_match_count:     ", exact_cnt)
    print("Contains_match_count:  ", contains_cnt)
    print("Alias_match_count:     ", alias_cnt)
    print("Unmatched slots count: ", len(unmatched_df))
    if unmatched_df.empty:
        print("\nAll speakers matched a technical documentation source.")
    else:
        print("\nNo technical documentation could be found for the following slots:")
        print(unmatched_df.to_string(index=False))

    print("\nUnused reference keys (present in speaker_df but never matched):")
    print(unused if unused else "- none -")

    return df
