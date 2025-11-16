# ===========================================================
# create_srs_indicators.py
# -----------------------------------------------------------
# Purpose
#   Build SRS (sound reinforcement system) indicator variables
#   from a cleaned survey dataframe. Indicators cover main/
#   secondary configuration, rotations, sub-array class and
#   placement, reference models, and noise-application status.
#
# Contents (order of code)
#   0) Constants and helpers
#      - BASECOLS, HARD_MAP
#      - _as_list, _yesno, _to_num, _nearest_rot_label
#   1) Init and data sync
#      - init_preproc(...)  <-- merges create_preproc_df + sync_missing_vars
#   2) Main configuration and second-speaker class
#      - compute_main_and_scnd_config(...)
#   3) Extra size flag
#      - compute_xra_size(...)
#   4) Element counts in mains
#      - compute_n_main(...)
#   5) Main speaker LR and HI
#      - compute_lr_hi_main(...)
#   6) Rotation prototypes (main and second)
#      - compute_rotations(...)
#   7) Sub arrays and placement
#      - compute_sub_conf_and_pos(...)
#   8) Reference model assignments
#      - assign_reference_models(...)
#   9) Noise-application status
#      - compute_noise_application(...)
#  10) Convenience
#      - build_all_indicators(...)
#
# Column conventions
#   - Speaker types: TopSpeaker, LineArray, SubWoofer
#   - Slot suffixes: 1, 2 for side pairs where relevant
#   - Yes/No flags read as strings: "Yes"/"No" or booleans
#   - Nullable integers use pandas Int64 dtype
#   - This module never hard-fails on missing optional columns
# ===========================================================

from __future__ import annotations
import pandas as pd

import ast
from typing import Sequence, Tuple, Dict, Optional
import numpy as np
from pandas import DataFrame, Series


# -----------------------------------------------------------
# 0) Constants and helpers
# -----------------------------------------------------------

BASECOLS = [
    "ID",
    "REF_MAIN", "REF_SUB", "ROT_MAIN", "CONF_SCD", "CONF_SUB",
    "HI_MAIN", "LR_MAIN", "N_SUB",
    "NOIS_APL",
    "REF_SCND", "XRA_SIZE", "SWACenLr", "ROT_SCD",
    "Role", "Workshop", "Bezirk", "Location", "Season", "MusicGen", "Stage", "OtherSou",
    "SC_DifV", "SC_DifH", "N_MAIN", "SWctHI", "Frequenc", "Professi", "NumberCo", "Audience",
    "Phase", "Limiter", "Reducing", "Orientat", "FOHMeasu", "DistrMea", "Continge", "Communic", "Prognosi",
    "PARTIC", "NOPROF", "FAMATM", "NOWADV", "INTCOM", "NOFEE", "PRIVAT", "SELFOR",
    "Birthyea", "Gender", "Educatio"
]

HARD_MAP = {
    "ID":        "id",
    "Role":      "Role",
    "Workshop":  "Workshops",
    "Bezirk":    "Bezirk",
    "Location":  "Location",
    "Season":    "Season",
    "MusicGen":  "MusicGenre",
    "Stage":     "Stage",
    "OtherSou":  "OtherSources",
    "Frequenc":  "Frequency",
    "Professi":  "Professionality",
    "NumberCo":  "NumberCollectives",
    "Audience":  "Audience",

    "Phase":     "Practices[Phase]",
    "Limiter":   "Practices[Limiter]",
    "Reducing":  "Practices[Reducing]",
    "Orientat":  "Practices[Orientation]",
    "FOHMeasu":  "Practices[FOHMeasure]",
    "DistrMea":  "Practices[DistrMeasure]",
    "Continge":  "Practices[Contingent]",
    "Communic":  "Practices[Communication]",
    "Prognosi":  "Practices[Prognosis]",

    "PARTIC":    "NonCommerciality[PARTIC]",
    "NOPROF":    "NonCommerciality[NOPROF]",
    "FAMATM":    "NonCommerciality[FAMATM]",
    "NOWADV":    "NonCommerciality[NOWADV]",
    "INTCOM":    "NonCommerciality[INTCOM]",
    "NOFEE":     "NonCommerciality[NOFEE]",
    "PRIVAT":    "NonCommerciality[PRIVAT]",
    "SELFOR":    "NonCommerciality[SELFOR]",

    "Gender":    "Gender",
    "Educatio":  "Education",
    "Birthyea":  "Birthyear",
}

def _as_list(x) -> list:
    """
    Coerce value to a list. Parse strings like "[...]" via ast if possible.
    Rules:
      - None/NaN -> []
      - list/tuple/set -> list
      - plain string -> [string] unless string is a parsable list
    """
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    if isinstance(x, (list, tuple, set)):
        return list(x)
    if isinstance(x, str):
        s = x.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                return list(ast.literal_eval(s))
            except Exception:
                return [s]
        return [s]
    return [x]

def _yesno(s: Series) -> Series:
    """
    Normalize series of Yes/No flags to uppercase strings "YES"/"NO".
    Any non-Yes value becomes "NO" only if explicitly False; else keep as-is.
    """
    out = s.astype(str).str.strip().str.upper().replace({"TRUE": "YES", "FALSE": "NO"})
    return out

def _to_num(s: Series) -> Series:
    """
    Fast numeric conversion with errors='coerce'.
    """
    return pd.to_numeric(s, errors="coerce")

def _nearest_rot_label(h: float, v: float,
                       proto_table: Sequence[Tuple[float, float]],
                       proto_labels: Sequence[str]) -> Tuple[Optional[str], float]:
    """
    Find nearest rotation prototype by squared Euclidean distance.
    Returns (label, d2). If h or v is NaN, returns (None, np.nan).
    """
    if np.isnan(h) or np.isnan(v):
        return (None, np.nan)
    d2 = [(v - pv) ** 2 + (h - ph) ** 2 for (pv, ph) in proto_table]
    idx = int(np.argmin(d2))
    return (proto_labels[idx], float(d2[idx]))


# -----------------------------------------------------------
# 1) Init and data sync
# -----------------------------------------------------------

def init_preproc(cleaned_df: DataFrame,
                 basecols: Sequence[str] = BASECOLS,
                 mapping: Dict[str, str] = HARD_MAP,
                 verbose: bool = True) -> DataFrame:
    """
    Create preproc frame and sync mapped variables from cleaned_df.
    Behavior:
      1) Ensure an ID column exists by copying cleaned_df['id'] if needed.
      2) Create empty DataFrame with all basecols.
      3) Insert ID values.
      4) For each mapping entry, fill preproc[col] from cleaned_df[src] where preproc is NaN.
      5) Never raise on missing source columns; print short notices when verbose.
    """
    # 1) Normalize ID
    df = cleaned_df.copy()
    if "ID" not in df.columns:
        if "id" in df.columns:
            df = df.rename(columns={"id": "ID"})
        else:
            raise KeyError("init_preproc requires an 'ID' or 'id' column in cleaned_df.")

    # 2) Pre-allocate columns
    pre = pd.DataFrame(index=df.index, columns=list(basecols))
    # 3) Set ID
    pre["ID"] = df["ID"].values

    # 4) Apply mapping
    applied = []
    missing = []
    for pre_col, src_col in mapping.items():
        if pre_col not in pre.columns:
            continue
        if src_col not in df.columns:
            missing.append((pre_col, src_col))
            continue
        miss_mask = pre[pre_col].isna()
        if miss_mask.any():
            pre.loc[miss_mask, pre_col] = df.loc[miss_mask, src_col]
            applied.append(pre_col)

    # Verbose summary
    if verbose:
        if applied:
            print("init_preproc filled:", ", ".join(applied))
        if missing:
            print("init_preproc missing sources:")
            for p, s in missing:
                print(f"  {p} <- {s}")

    return pre

# -----------------------------------------------------------
# 2) Second-speaker pair configuration
# -----------------------------------------------------------

def compute_conf_scnd(cleaned_df: DataFrame, pre: DataFrame,
                                 thr_align: float = 0.5,
                                 verbose: bool = True) -> DataFrame:
    """
    Compute MAIN_CON, SC_DifV, SC_DifH, and CONF_SCD.
    Rules:
      - MAIN_CON from TopSpeakerPairs and LineArrayPairs.
        Collapse to analysis combos: "1ts_0la", "2ts_0la", "0ts_1la", "1ts_1la".
      - SC_DifV/H computed only for "2ts_0la" and "1ts_1la".
      - CONF_SCD:
          SNGLPAIR for single pairs (1ts_0la, 0ts_1la)
          DELAY if delay present
          STACKED if abs diffs <= thr_align
          FRONFILL otherwise
      - Keep Float64 for diffs to preserve NA.
    """
    df = cleaned_df.copy()

    # 1) Counts
    ts_ct = _to_num(df.get("TopSpeakerPairs", pd.Series(np.nan, index=df.index))).fillna(0).astype(int)
    la_ct = _to_num(df.get("LineArrayPairs", pd.Series(np.nan, index=df.index))).fillna(0).astype(int)

    df["actual_combo"] = ts_ct.astype(str) + "ts_" + la_ct.astype(str) + "la"
    la_bin = la_ct.clip(upper=1)
    ts_map = np.where(la_bin.values == 0,
                      np.where(ts_ct.values <= 1, 1, 2),
                      np.minimum(ts_ct.values, 1))
    df["analysis_combo"] = pd.Series(ts_map, index=df.index).astype(str) + "ts_" + la_bin.astype(str) + "la"

    # 2) Expose MAIN_CON
    pre["MAIN_CON"] = df["analysis_combo"]

    if verbose:
        print("MAIN_CON counts:")
        print(pre["MAIN_CON"].value_counts(dropna=False))

    # 3) Diffs
    pre["SC_DifV"] = pd.Series(pd.NA, index=pre.index, dtype="Float64")
    pre["SC_DifH"] = pd.Series(pd.NA, index=pre.index, dtype="Float64")

    m_2ts_0la = pre["MAIN_CON"].eq("2ts_0la")
    m_1ts_1la = pre["MAIN_CON"].eq("1ts_1la")

    # 2ts_0la: ts2 - ts1
    if {"TopSpeakerHI1", "TopSpeakerHI2", "TopSpeakerLR1", "TopSpeakerLR2"}.issubset(df.columns):
        pre.loc[m_2ts_0la, "SC_DifV"] = (df.loc[m_2ts_0la, "TopSpeakerHI1"] - df.loc[m_2ts_0la, "TopSpeakerHI2"]).astype("Float64")
        pre.loc[m_2ts_0la, "SC_DifH"] = (df.loc[m_2ts_0la, "TopSpeakerLR1"] - df.loc[m_2ts_0la, "TopSpeakerLR2"]).astype("Float64")

    # 1ts_1la: la1 - ts1
    need_la = {"LineArrayHI1", "LineArrayLR1", "TopSpeakerHI1", "TopSpeakerLR1"}
    if need_la.issubset(df.columns):
        pre.loc[m_1ts_1la, "SC_DifV"] = (df.loc[m_1ts_1la, "LineArrayHI1"] - df.loc[m_1ts_1la, "TopSpeakerHI1"]).astype("Float64")
        pre.loc[m_1ts_1la, "SC_DifH"] = (df.loc[m_1ts_1la, "LineArrayLR1"] - df.loc[m_1ts_1la, "TopSpeakerLR1"]).astype("Float64")

    # 4) Delay flag if available
    if "TopSpeakerDLYN2" in df.columns:
        df["DL_YN"] = (_yesno(df["TopSpeakerDLYN2"]).eq("YES")).astype(int)
    else:
        df["DL_YN"] = 0

    # 5) CONF_SCD classification
    pre["CONF_SCD"] = pd.Series(pd.NA, index=pre.index, dtype="object")
    m_single = pre["MAIN_CON"].isin(["1ts_0la", "0ts_1la"])
    pre.loc[m_single, "CONF_SCD"] = "SNGLPAIR"

    m_keep = pre["MAIN_CON"].isin(["2ts_0la", "1ts_1la"])
    m_delay = m_keep & (~m_single) & (df["DL_YN"] == 1)
    pre.loc[m_delay, "CONF_SCD"] = "DELAY"

    m_eval = m_keep & (~m_delay) & pre["SC_DifV"].notna() & pre["SC_DifH"].notna()
    m_stacked = m_eval & (pre["SC_DifV"].abs() <= thr_align) & (pre["SC_DifH"].abs() <= thr_align)
    pre.loc[m_stacked, "CONF_SCD"] = "STACKED"
    pre.loc[m_eval & (~m_stacked), "CONF_SCD"] = "FRONFILL"

    return pre

# -----------------------------------------------------------
# 3) Extra size flag
# -----------------------------------------------------------

def compute_xra_size(cleaned_df: DataFrame, pre: DataFrame) -> DataFrame:
    """
    Flag systems where actual_combo differs from analysis_combo.
    Sets XRA_SIZE to "Yes" or "No".
    """
    df = cleaned_df.copy()
    ts_ct = _to_num(df.get("TopSpeakerPairs", pd.Series(np.nan, index=df.index))).fillna(0).astype(int)
    la_ct = _to_num(df.get("LineArrayPairs", pd.Series(np.nan, index=df.index))).fillna(0).astype(int)

    df["actual_combo"] = ts_ct.astype(str) + "ts_" + la_ct.astype(str) + "la"
    la_bin = la_ct.clip(upper=1)
    ts_map = np.where(la_bin.values == 0,
                      np.where(ts_ct.values <= 1, 1, 2),
                      np.minimum(ts_ct.values, 1))
    df["analysis_combo"] = pd.Series(ts_map, index=df.index).astype(str) + "ts_" + la_bin.astype(str) + "la"

    pre["XRA_SIZE"] = np.where(df["actual_combo"] != df["analysis_combo"], "Yes", "No")
    return pre

# -----------------------------------------------------------
# 4) Element counts
# -----------------------------------------------------------

def compute_n_main(cleaned_df: DataFrame, pre: DataFrame) -> DataFrame:
    """
    Compute N_MAIN (nullable Int64) from MAIN_CON and LineArrayNumber1.
    Rules:
      - 1ts_0la -> 1
      - 2ts_0la -> 2
      - 0ts_1la -> LineArrayNumber1
      - 1ts_1la -> LineArrayNumber1 + 2
      - Leave NA if inputs missing.
    """
    # 1) Local views
    df  = cleaned_df.copy()
    idx = pre.index

    # 2) Pull LA element count as Int64 (nullable)
    la1 = _to_num(df.get("LineArrayNumber1", pd.Series(np.nan, index=idx))).astype("Int64")

    # 3) Initialize output with NA
    out = pd.Series(pd.NA, index=idx, dtype="Int64")

    # 4) Set per MAIN_CON
    out.loc[pre["MAIN_CON"].eq("1ts_0la")] = 1
    out.loc[pre["MAIN_CON"].eq("2ts_0la")] = 2
    out.loc[pre["MAIN_CON"].eq("0ts_1la") & la1.notna()] = la1[pre["MAIN_CON"].eq("0ts_1la")]

    mask_1ts1la = pre["MAIN_CON"].eq("1ts_1la") & la1.notna()
    out.loc[mask_1ts1la] = (la1[mask_1ts1la] + 2).astype("Int64")

    # 5) Write back
    pre["N_MAIN"] = out
    return pre

def compute_n_sub(cleaned_df: DataFrame, pre: DataFrame,
                  prefer_pre_counts: bool = True,
                  verbose: bool = False) -> DataFrame:
    """
    Compute N_SUB (nullable Int64) for subwoofers.
    Sources (in order of preference):
      1) If prefer_pre_counts and both SWctWI and SWctHI are present in `pre`,
         then N_SUB = max(SWctWI, SWctHI) (elementwise).
      2) Otherwise, compute from raw fields (conservative rules):
         - swctwi = pairs*2 if no-array;
                    else wi_cnt*2 if SWArrayPosition is LR-only;
                    else wi_cnt
         - swcthi = 1 if no-array; else hi_cnt
         - N_SUB  = max(swctwi, swcthi)
    Notes:
      - Cast to pandas Int64 and keep NA if insufficient inputs.
      - This function does not modify SWctWI or SWctHI; it only sets N_SUB.
    """
    # 1) Early exit path if pre has SWctWI/SWctHI and caller prefers them
    have_wi = "SWctWI" in pre.columns
    have_hi = "SWctHI" in pre.columns
    if prefer_pre_counts and have_wi and have_hi:
        pre["N_SUB"] = pre[["SWctWI", "SWctHI"]].max(axis=1).astype("Int64")
        if verbose:
            print("compute_n_sub: used preexisting SWctWI/SWctHI.")
        return pre

    # 2) Fallback: compute from raw columns
    df  = cleaned_df.copy()
    idx = pre.index

    # 2a) Flags and positions
    swyn = _yesno(df.get("SubWooferArrayYN", pd.Series(index=idx)))
    pos  = df.get("SWArrayPosition", pd.Series(index=idx)).apply(_as_list)
    lr_only = pos.apply(lambda l: set(str(e).strip().lower() for e in l) == {"lr"})

    # 2b) Counts
    wi_cnt = _to_num(df.get("SWArrayCountWI", pd.Series(1, index=idx))).fillna(1).clip(lower=1)
    hi_cnt = _to_num(df.get("SWArrayCountHI", pd.Series(1, index=idx))).fillna(1).clip(lower=1)
    pairs  = _to_num(df.get("SubWooferPairs",  pd.Series(1, index=idx))).fillna(1)

    # 2c) Width/height group counts
    swctwi = np.where(swyn.eq("NO"), pairs * 2,
                      np.where(lr_only, wi_cnt * 2, wi_cnt))
    swcthi = np.where(swyn.eq("NO"), 1, hi_cnt)

    # 2d) Final N_SUB
    n_sub = np.maximum(swctwi, swcthi)
    pre["N_SUB"] = pd.Series(n_sub, index=idx).round().clip(lower=1).astype("Int64")

    if verbose:
        print("compute_n_sub: computed N_SUB from raw columns.")
    return pre

# -----------------------------------------------------------
# 5) Main speaker LR and HI
# -----------------------------------------------------------

def compute_lr_hi_main(cleaned_df: DataFrame, pre: DataFrame) -> DataFrame:
    """
    Compute LR_MAIN and HI_MAIN from slot-1 speakers based on MAIN_CON.
    """
    df = cleaned_df.copy()
    ts0 = pre["MAIN_CON"].isin(["1ts_0la", "2ts_0la"])
    la1 = pre["MAIN_CON"].isin(["1ts_1la", "0ts_1la"])

    lr = np.select(
        [ts0.values, la1.values],
        [df.get("TopSpeakerLR1", np.nan), df.get("LineArrayLR1", np.nan)],
        default=np.nan
    )
    hi = np.select(
        [ts0.values, la1.values],
        [df.get("TopSpeakerHI1", np.nan), df.get("LineArrayHI1", np.nan)],
        default=np.nan
    )
    pre["LR_MAIN"] = lr
    pre["HI_MAIN"] = hi
    return pre

# -----------------------------------------------------------
# 6) Rotation prototypes (main and second)
# -----------------------------------------------------------

def compute_rotations(cleaned_df: DataFrame, pre: DataFrame) -> DataFrame:
    """
    Assign ROT_MAIN and ROT_SCD using nearest-prototype matching.
    Main prototypes:
      PROTOS_MA = (V,H): (0,0), (0,15), (15,0), (15,15), (30,15)
      LABELS_MA = "V0_H0", "V0_H15", "V15_H0", "V15_H15", "V30_H15"
    Second prototypes:
      PROTOS_SC = (V,H): (0,15), (15,0), (15,15), (15,30)
      LABELS_SC = "V0_H15", "V15_H0", "V15_H15", "V15_H30"
    Rules:
      - If no data -> NA
      - If single pair (1ts_0la or 0ts_1la) -> ROT_SCD = "NO_SCND"
    """
    df = cleaned_df.copy()

    # 1) Main rotation slots
    mask_ts = pre["MAIN_CON"].isin(["1ts_0la", "2ts_0la"])
    mask_la = pre["MAIN_CON"].isin(["0ts_1la", "1ts_1la"])

    H1 = np.where(mask_ts,
                  df.get("TopSpeakerHorRot1", np.nan),
                  df.get("LineArrayHorRot1", np.nan))
    V1 = np.where(mask_ts,
                  df.get("TopSpeakerVerRot1", np.nan),
                  df.get("LineArrayVerRot1", np.nan))

    PROTOS_MA = [(0, 0), (0, 15), (15, 0), (15, 15), (30, 15)]
    LABELS_MA = ["V0_H0", "V0_H15", "V15_H0", "V15_H15", "V30_H15"]

    ma_labels = []
    for h, v in zip(H1, V1):
        lab, _ = _nearest_rot_label(h, v, PROTOS_MA, LABELS_MA)
        ma_labels.append(lab if lab is not None else np.nan)
    pre["ROT_MAIN"] = ma_labels

    # 2) Second rotation
    single = pre["MAIN_CON"].isin(["1ts_0la", "0ts_1la"])
    two    = pre["MAIN_CON"].isin(["2ts_0la", "1ts_1la"])

    # For 2ts_0la use TopSpeaker2, for 1ts_1la use TopSpeaker1 as second
    H2 = np.where(pre["MAIN_CON"].eq("2ts_0la"),
                  df.get("TopSpeakerHorRot2", np.nan),
                  np.where(pre["MAIN_CON"].eq("1ts_1la"),
                           df.get("TopSpeakerHorRot1", np.nan),
                           np.nan))
    V2 = np.where(pre["MAIN_CON"].eq("2ts_0la"),
                  df.get("TopSpeakerVerRot2", np.nan),
                  np.where(pre["MAIN_CON"].eq("1ts_1la"),
                           df.get("TopSpeakerVerRot1", np.nan),
                           np.nan))

    PROTOS_SC = [(0, 15), (15, 0), (15, 15), (15, 30)]
    LABELS_SC = ["V0_H15", "V15_H0", "V15_H15", "V15_H30"]

    sc_labels = []
    for is_single, is_two, h, v in zip(single, two, H2, V2):
        if is_single:
            sc_labels.append("NO_SCND")
        elif is_two:
            lab, _ = _nearest_rot_label(h, v, PROTOS_SC, LABELS_SC)
            sc_labels.append(lab if lab is not None else np.nan)
        else:
            sc_labels.append(np.nan)

    pre["ROT_SCD"] = sc_labels
    return pre

# -----------------------------------------------------------
# 7) Sub arrays and placement
# -----------------------------------------------------------

def compute_conf_sub(cleaned_df: DataFrame, pre: DataFrame,
                             verbose: bool = True) -> DataFrame:
    """
    Build CONF_SUB, SWctWI, SWctHI, N_SUB, and SWACenLr.
    Rules:
      - CONF_SUB in {"NO ARRAY","BROADSIDE","GRADIENT"}. Cardioid modes imply GRADIENT.
      - SWctWI and SWctHI are counts per width and height groups (nullable Int64).
      - SWACenLr is coded conservatively:
          1 = LR when there is explicit LR extent > 0 or token "lr" in SWArrayPosition
          2 = CENTER when token "cen" present or explicit LR extent == 0 or N_SUB == 1
          NA otherwise
    """
    df  = cleaned_df.copy()
    idx = pre.index

    # 1) Array type flags
    arr  = df.get("SWArrayTypes", pd.Series(index=idx)).apply(_as_list)
    swyn = _yesno(df.get("SubWooferArrayYN", pd.Series(index=idx)))
    yes  = swyn.eq("YES")

    pre["SWAbroad"] = np.where(
        yes & arr.apply(lambda l: any(str(x).strip().lower() == "broadside" for x in l)), 3,
        np.where(yes, 2, 1)
    ).astype("int64")

    pre["SWAgrad"] = np.where(
        yes & arr.apply(lambda l: any(str(x).strip().lower() == "gradient" for x in l)), 3,
        np.where(yes, 2, 1)
    ).astype("int64")

    conf_num  = np.select([pre["SWAgrad"].eq(3), pre["SWAbroad"].eq(3)], [3, 2], default=1)
    label_map = {1: "NO ARRAY", 2: "BROADSIDE", 3: "GRADIENT"}
    pre["CONF_SUB"] = pd.Series(conf_num, index=idx).map(label_map)

    # Cardioid override -> GRADIENT
    card_cols = [c for c in (f"SubWoofer_Cardioid Mode{i}" for i in range(1, 5)) if c in df.columns]
    if card_cols:
        mask_card = df[card_cols].apply(lambda c: _yesno(c).eq("YES")).any(axis=1)
        if verbose and (mask_card & pre["CONF_SUB"].ne("GRADIENT")).any():
            print(f"Cardioid override to GRADIENT for {(mask_card & pre['CONF_SUB'].ne('GRADIENT')).sum()} rows.")
        pre.loc[mask_card, "CONF_SUB"] = "GRADIENT"

    # 2) Counts (no N_SUB here)
    wi_cnt = _to_num(df.get("SWArrayCountWI", pd.Series(1, index=idx))).fillna(1).clip(lower=1)
    hi_cnt = _to_num(df.get("SWArrayCountHI", pd.Series(1, index=idx))).fillna(1).clip(lower=1)
    pairs  = _to_num(df.get("SubWooferPairs",  pd.Series(1, index=idx))).fillna(1)
    pos    = df.get("SWArrayPosition", pd.Series(index=idx)).apply(_as_list)
    lr_only = pos.apply(lambda l: set(str(e).strip().lower() for e in l) == {"lr"})

    swctwi = np.where(swyn.eq("NO"), pairs * 2,
                      np.where(lr_only, wi_cnt * 2, wi_cnt))
    pre["SWctWI"] = pd.Series(swctwi, index=idx).clip(lower=1).round().astype("Int64")

    swcthi = np.where(swyn.eq("NO"), 1, hi_cnt)
    pre["SWctHI"] = pd.Series(swcthi, index=idx).clip(lower=1).round().astype("Int64")

    # 3) SWACenLr coding (relies on pre["N_SUB"])
    has_lr_tok  = pos.apply(lambda l: any("lr"  in str(e).lower() for e in l))
    has_cen_tok = pos.apply(lambda l: any("cen" in str(e).lower() for e in l))

    lr_cols = [c for c in ["SubWooferLR1", "SubWooferLR2", "SubWooferLR3", "SubWooferLR4", "SWArrayLR"] if c in df.columns]
    if lr_cols:
        lr_num = df[lr_cols].apply(pd.to_numeric, errors="coerce")
        max_lr = lr_num.max(axis=1)
    else:
        max_lr = pd.Series(np.nan, index=idx)

    any_lr_extent  = max_lr.gt(0)
    zero_lr_extent = max_lr.eq(0)

    swacenlr = pd.Series(pd.NA, index=idx, dtype="Int64")
    swacenlr.loc[pre["N_SUB"].eq(1)] = 2
    unset = swacenlr.isna()

    swacenlr.loc[unset & any_lr_extent] = 1
    unset = swacenlr.isna()
    swacenlr.loc[unset & has_lr_tok]    = 1

    unset = swacenlr.isna()
    swacenlr.loc[unset & has_cen_tok]   = 2
    unset = swacenlr.isna()
    swacenlr.loc[unset & zero_lr_extent]= 2

    pre["SWACenLr"] = swacenlr
    pre["SWACenLR"] = pre["SWACenLr"]
    return pre

# -----------------------------------------------------------
# 8) Reference model assignments
# -----------------------------------------------------------

def assign_reference_models(cleaned_df: DataFrame, pre: DataFrame,
                            verbose: bool = True) -> DataFrame:
    """
    Assign REF_MAIN, REF_SCND, REF_SUB and their errors if present.
    Rules:
      - MAIN_CON in {1ts_0la, 2ts_0la} -> use TopSpeaker_AssignedRefModel1
      - MAIN_CON in {0ts_1la, 1ts_1la} -> use LineArray_AssignedRefModel1
      - REF_SCND:
          1ts_0la -> "No Speaker"
          2ts_0la -> TopSpeaker_AssignedRefModel2
          0ts_1la -> "No Speaker"
          1ts_1la -> TopSpeaker_AssignedRefModel1
      - REF_SUB from SubWoofer_AssignedRefModel1
      - Prints simple equality check stats for Top and Sub if both models exist
    """
    df = cleaned_df.copy()

    # MAIN
    mask_ts0la = pre["MAIN_CON"].isin(["1ts_0la", "2ts_0la"])
    mask_la1   = pre["MAIN_CON"].isin(["0ts_1la", "1ts_1la"])

    pre.loc[mask_ts0la, "REF_MAIN"] = df.get("TopSpeaker_AssignedRefModel1")
    pre.loc[mask_la1,   "REF_MAIN"] = df.get("LineArray_AssignedRefModel1")

    if "TopSpeaker_RefMatchRMSE1" in df:
        pre.loc[mask_ts0la, "REF_MAIN_SE"] = df["TopSpeaker_RefMatchRMSE1"]
    if "LineArray_RefMatchRMSE1" in df:
        pre.loc[mask_la1, "REF_MAIN_SE"] = df["LineArray_RefMatchRMSE1"]

    # SECOND
    pre.loc[pre["MAIN_CON"].eq("1ts_0la"), "REF_SCND"] = "No Speaker"
    m_2ts = pre["MAIN_CON"].eq("2ts_0la")
    pre.loc[m_2ts, "REF_SCND"] = df.get("TopSpeaker_AssignedRefModel2")
    if "TopSpeaker_RefMatchRMSE2" in df:
        pre.loc[m_2ts, "REF_SCND_SE"] = df["TopSpeaker_RefMatchRMSE2"]

    pre.loc[pre["MAIN_CON"].eq("0ts_1la"), "REF_SCND"] = "No Speaker"
    m_1ts1la = pre["MAIN_CON"].eq("1ts_1la")
    pre.loc[m_1ts1la, "REF_SCND"] = df.get("TopSpeaker_AssignedRefModel1")
    if "TopSpeaker_RefMatchRMSE1" in df:
        pre.loc[m_1ts1la, "REF_SCND_SE"] = df["TopSpeaker_RefMatchRMSE1"]

    # SUB
    pre["REF_SUB"] = df.get("SubWoofer_AssignedRefModel1")
    if "SubWoofer_RefMatchRMSE1" in df:
        pre["REF_SUB_SE"] = df["SubWoofer_RefMatchRMSE1"]

    # Quick equality stats
    if verbose:
        if {"TopSpeaker_AssignedRefModel1", "TopSpeaker_AssignedRefModel2"}.issubset(df.columns):
            m2 = df["TopSpeaker_AssignedRefModel2"].notna() & (df["TopSpeaker_AssignedRefModel2"] != "n/a")
            total = int(m2.sum())
            equal = int((df.loc[m2, "TopSpeaker_AssignedRefModel1"] == df.loc[m2, "TopSpeaker_AssignedRefModel2"]).sum())
            pct = (equal / total * 100.0) if total > 0 else 0.0
            print(f"Top ref equality: {equal}/{total} = {pct:.2f}%")
        if {"SubWoofer_AssignedRefModel1", "SubWoofer_AssignedRefModel2"}.issubset(df.columns):
            m2 = df["SubWoofer_AssignedRefModel2"].notna() & (df["SubWoofer_AssignedRefModel2"] != "n/a")
            total = int(m2.sum())
            equal = int((df.loc[m2, "SubWoofer_AssignedRefModel1"] == df.loc[m2, "SubWoofer_AssignedRefModel2"]).sum())
            pct = (equal / total * 100.0) if total > 0 else 0.0
            print(f"Sub ref equality: {equal}/{total} = {pct:.2f}%")

    return pre

# -----------------------------------------------------------
# 9) Noise-application status
# -----------------------------------------------------------

def compute_noise_application(cleaned_df: DataFrame, pre: DataFrame) -> DataFrame:
    """
    Build NOIS_APL from Antrag and Regulatory context.
    Rules:
      - Start from 'Antrag' column if present.
      - Map "No, but I plan to" -> "No".
      - If Regulatory is in the 'no registration needed' set, set to "No".
    """
    df = cleaned_df.copy()
    nois = df.get("Antrag", pd.Series(index=pre.index)).copy()

    # Map planned-no to No
    nois = nois.replace({"No, but I plan to": "No"})

    # Regulatory overrides
    no_reg_cases = {
        "Never: We do not apply for official permits at all.",
        "Not necessary: Registration with the district office is not required for our events (e.g., very small, informal gatherings, private property)."
    }
    reg = df.get("Regulatory", pd.Series(index=pre.index))
    mask_reg_no = reg.isin(no_reg_cases) if reg is not None else pd.Series(False, index=pre.index)

    nois.loc[mask_reg_no] = "No"
    pre["NOIS_APL"] = nois
    return pre
