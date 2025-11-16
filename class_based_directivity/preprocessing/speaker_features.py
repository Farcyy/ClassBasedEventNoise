# speaker_features.py
# -----------------------------------------------------------
# Purpose: Extract, normalize, and validate loudspeaker specs from mixed
#          manufacturer tables into comparable features for modeling.
# -----------------------------------------------------------

from __future__ import annotations
import re
import math
from typing import Tuple, Optional, List
import numpy as np
import pandas as pd

# -----------------------------------------------------------
# Helper functions (string cleaning, parsing, math)
# -----------------------------------------------------------

def ascii_normalize(text: object) -> str:
    """
    Make a best-effort ASCII-only string.
    Behavior:
      - Replace common unicode separators with ASCII (x, -, ").
      - Drop remaining non-ASCII chars.
    Rules:
      - Safe for any input; always returns str.
    """
    s = "" if text is None or (isinstance(text, float) and math.isnan(text)) else str(text)
    # 1) Normalize known separators via unicode names (keeps source ASCII-only)
    s = s.replace("\N{MULTIPLICATION SIGN}", "x")   # '×' -> 'x'
    s = s.replace("\N{EN DASH}", "-")
    s = s.replace("\N{EM DASH}", "-")
    s = s.replace("\N{MINUS SIGN}", "-")
    s = s.replace("\N{DEGREE SIGN}", "")
    s = s.replace("\N{PRIME}", "'")
    s = s.replace("\N{DOUBLE PRIME}", '"')
    # 2) Strip remaining non-ASCII
    s = s.encode("ascii", "ignore").decode("ascii")
    return s

def parse_first_int(value: object) -> Optional[int]:
    """
    Return first integer found in a string, else <NA>.
    Behavior:
      - Scans left-to-right for a digit run.
      - Ignores units and other text.
    Rules:
      - Returns pandas.NA when nothing is found.
    """
    if pd.isna(value):
        return pd.NA
    s = ascii_normalize(value)
    m = re.search(r"(\d+)", s)
    return int(m.group(1)) if m else pd.NA

def parse_largest_driver_inch(value: object) -> Optional[int]:
    """
    Return largest driver size in inches from text, else <NA>.
    Behavior:
      - Accepts patterns like 12", 12 in, 12 inch, 12.5".
      - Picks the maximum numeric match.
    Rules:
      - ASCII only; non-ASCII removed before parsing.
    """
    if pd.isna(value):
        return pd.NA
    s = ascii_normalize(value).lower()
    hits = re.findall(r"(\d+(?:\.\d+)?)\s*(?:\"|in|inch|inches)\b", s)
    if not hits:
        return pd.NA
    return int(round(max(float(x) for x in hits)))

def compute_cabinet_volume_cm3(value: object) -> Optional[int]:
    """
    Estimate cabinet volume (cm^3) from Dimensions string.
    Behavior:
      - Extract first three numbers as dims (cm) and multiply.
    Rules:
      - Returns <NA> if fewer than three numeric values are present.
    """
    if pd.isna(value):
        return pd.NA
    s = ascii_normalize(value)
    # 1) Drop parenthetical content to avoid duplicates
    s = re.sub(r"\([^)]*\)", "", s)
    # 2) Take first three numeric tokens
    nums = re.findall(r"(\d+(?:\.\d+)?)", s)[:3]
    if len(nums) < 3:
        return pd.NA
    dims = [float(x) for x in nums]
    volume = dims[0] * dims[1] * dims[2]
    return int(round(volume))

def transform_directivity_hint(text: object) -> str:
    """
    Map qualitative directivity keywords to normalized hints.
    Behavior:
      - Priority: hypercardio -> cardio -> wide -> omni.
      - Returns a short ASCII hint string "H x V".
    Rules:
      - Only a hint. Upstream numeric parsing may still be applied.
    """
    if pd.isna(text):
        return text
    s = ascii_normalize(text).lower()
    if "hypercardio" in s or "hypercardiod" in s:
        return "~100 H x ~100 V (asym or sym)"
    if "cardio" in s:
        return "~120 H x ~120 V (asym or sym)"
    if "wide" in s:
        return "~120-180 H x ~60-90 V (asym or multi-source)"
    if "omni" in s or "omnidirectional" in s:
        return "360 H x 360 V (sym)"
    return ascii_normalize(text)

def _min_int_in_text(part: str) -> float:
    """
    Smallest integer found in a string part, else NaN.
    """
    nums = re.findall(r"(\d+)", part)
    return float(min(int(x) for x in nums)) if nums else float("nan")

def extract_directivity_nums(text: object) -> Tuple[float, float]:
    """
    Extract horizontal and vertical angles (deg) from a string.
    Behavior:
      - Looks for two sides around a separator: 'x' or 'by'.
      - For ranges like 120-180, picks the smaller value.
      - Fallback: if no clear separator, take first two numbers.
    Rules:
      - Returns (nan, nan) when not found.
    """
    if pd.isna(text):
        return (float("nan"), float("nan"))
    s = ascii_normalize(text).lower()
    s = re.sub(r"\bby\b", "x", s)
    # 1) Try split by 'x'
    parts = s.split("x")
    if len(parts) >= 2:
        h = _min_int_in_text(parts[0])
        v = _min_int_in_text(parts[1])
        return (h, v)
    # 2) Fallback to first two numbers in whole string
    nums = re.findall(r"(\d+)", s)
    if len(nums) >= 2:
        return (float(nums[0]), float(nums[1]))
    return (float("nan"), float("nan"))

def safe_log10(x: pd.Series | np.ndarray) -> np.ndarray:
    """
    Safe log10 on numeric arrays.
    Behavior:
      - Suppresses warnings for non-positive values.
    Rules:
      - Returns float array with NaN for non-positive inputs.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log10(x)

# -----------------------------------------------------------
# Core processing (feature extraction and normalization)
# -----------------------------------------------------------

def pull_speaker_data(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """
    Flatten brand/model pairs across speaker types into one table.
    Behavior:
      - For each of TopSpeaker, LineArray, SubWoofer:
        - Find matching Brand/Model column pairs.
        - Keep rows where both Brand and Model are present and not "Not Applicable".
    Rules:
      - Returns columns: Brand, Model, Speaker Type.
    """
    speaker_types = ["TopSpeaker", "LineArray", "SubWoofer"]
    frames: List[pd.DataFrame] = []

    for spk_type in speaker_types:
        # 1) Locate brand columns for this type
        brand_cols = [c for c in cleaned_df.columns if c.startswith(f"{spk_type}Brand")]
        model_cols = [c.replace("Brand", "Model") for c in brand_cols]
        valid_pairs = [(b, m) for b, m in zip(brand_cols, model_cols) if m in cleaned_df]

        # 2) Build small frames per pair and filter valid entries
        for b_col, m_col in valid_pairs:
            tmp = cleaned_df[[b_col, m_col]].copy()
            tmp.columns = ["Brand", "Model"]
            tmp["Speaker Type"] = spk_type
            mask_valid = (
                tmp["Brand"].notna()
                & tmp["Model"].notna()
                & (tmp["Brand"] != "Not Applicable")
                & (tmp["Model"] != "Not Applicable")
            )
            frames.append(tmp[mask_valid])

    # 3) Return concatenated result or empty table with schema
    if frames:
        return pd.concat(frames, ignore_index=True)
    return pd.DataFrame(columns=["Brand", "Model", "Speaker Type"])

def load_speaker_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse raw speaker sheet into typed feature columns.
    Behavior:
      - Cast key numeric specs to Int64 (nullable).
      - Derive driver size (inch) and cabinet volume (cm^3).
      - Normalize directivity text and extract H/V angles.
      - Drop non-feature columns and unnamed artifacts.
    Rules:
      - Returns a clean DataFrame ready for downstream use.
    """
    speaker_df = df.copy()

    # 1) Basic numeric fields
    speaker_df["RMS"] = speaker_df["Continuous RMS (Watt)"].apply(parse_first_int).astype("Int64")
    speaker_df["Max SPL"] = speaker_df["Max SPL (dB)"].apply(parse_first_int).astype("Int64")
    speaker_df["Frequency response Low"] = (
        speaker_df["Low-frequency response (-3dB)"].apply(parse_first_int).astype("Int64")
    )
    speaker_df["Sensitivity"] = speaker_df["Speaker Sensitivity"].apply(parse_first_int).astype("Int64")

    # 2) Derived physical features
    speaker_df["Driver Size"] = speaker_df["Driver Size (largest in inch)"].apply(
        parse_largest_driver_inch
    ).astype("Int64")
    speaker_df["Cabinet Volume"] = speaker_df["Dimensions (cm)"].apply(
        compute_cabinet_volume_cm3
    ).astype("Int64")

    # 3) Directivity text normalization and H/V extraction
    directivity_col = "Coverage Angle"
    speaker_df[directivity_col] = speaker_df[directivity_col].apply(transform_directivity_hint)
    hv = speaker_df[directivity_col].apply(extract_directivity_nums)
    speaker_df["Horizontal Directivity"] = hv.apply(lambda t: t[0]).astype(float)
    speaker_df["Vertical Directivity"] = hv.apply(lambda t: t[1]).astype(float)

    # 4) Drop non-feature cols and unnamed artifacts
    drop_cols = ["Coverage Angle", "Notes", "Source", "Checked?"]
    to_drop = [*drop_cols, *[c for c in speaker_df.columns if c.startswith("Unnamed")]]
    speaker_df.drop(columns=to_drop, errors="ignore", inplace=True)

    return speaker_df

def normalize_speaker_features(speaker_technical_df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize loudspeaker specs to comparable reference conditions.
    Behavior:
      - Convert reported Max SPL, Sensitivity, Power to a consistent base:
        1) Crest factor correction (peak to continuous).
        2) Radiation space correction (free vs half vs quarter).
      - Derive missing values when two of three specs are present.
      - Compute simple consistency checks (deviations).
    Rules:
      - Minimal logging only. Returns enriched DataFrame.
    """
    df = speaker_technical_df.copy()

    # 1) Numeric extracts
    df["Continuous_RMS_norm_W"] = pd.to_numeric(
        df.get("Continuous RMS (Watt)", pd.Series(index=df.index, dtype=object)).replace(r"[^\d.]", "", regex=True),
        errors="coerce",
    )
    df["Max_SPL_raw_dB"] = pd.to_numeric(
        df.get("Max SPL (dB)", pd.Series(index=df.index, dtype=object)).replace(r"[^\d.]", "", regex=True),
        errors="coerce",
    )
    df["Assumption_Log"] = ""

    # 2) Crest factor correction to continuous
    def crest_to_rms(row: pd.Series) -> float:
        # 1) Parse crest factor if present
        cf_raw = row.get("Crest Factor of test signal")
        try:
            cf = float(str(cf_raw).split()[0])
        except Exception:
            cf = float("nan")

        # 2) Default if missing
        if math.isnan(cf):
            cf = 6.0
            row["Assumption_Log"] += "[CF=6dB] "

        # 3) If spec already continuous, no change
        basis = str(row.get("Max SPL basis", "")).lower()
        if basis.startswith("cont"):
            return 0.0

        # 4) Convert peak-like figure to continuous by subtracting CF
        return -cf

    df["delta_crest_dB"] = df.apply(crest_to_rms, axis=1)

    # 3) Radiation space corrections
    def space_corr_spl(row: pd.Series) -> float:
        # 1) SPL space
        rs = str(row.get("Radiation Space (SPL)", "")).lower().strip()
        spk_type = str(row.get("Speaker Type", "")).lower()
        # 2) Defaults and typical assumptions
        if "quarter" in rs:
            return -6.0
        if "half" in rs or ("subwoofer" in spk_type and rs == ""):
            row["Assumption_Log"] += "[SPL half-space] "
            return -3.0
        return 0.0

    def space_corr_sens(row: pd.Series) -> float:
        # 1) Sensitivity space (prefer explicit)
        sens_space = str(row.get("Radiation Space (Sens)", "")).lower()
        spl_space = str(row.get("Radiation Space (SPL)", "")).lower()
        # 2) Apply adjustments
        if "free" in sens_space:
            row["Assumption_Log"] += "[Sens free-space] "
            return 0.0
        if "half" in sens_space or "half" in spl_space:
            row["Assumption_Log"] += "[Sens half-space] "
            return -6.0
        return 0.0

    df["delta_space_SPL_dB"] = df.apply(space_corr_spl, axis=1)
    df["delta_space_Sens_dB"] = df.apply(space_corr_sens, axis=1)

    # 4) Apply corrections
    df["Max_SPL_norm_dB"] = df["Max_SPL_raw_dB"] + df["delta_crest_dB"] + df["delta_space_SPL_dB"]

    # 5) Sensitivity normalization
    sens_col = "Speaker Sensitivity"
    df["Sensitivity_raw_dB"] = pd.to_numeric(
        df.get(sens_col, pd.Series(index=df.index, dtype=object)).replace(r"[^\d.]", "", regex=True),
        errors="coerce",
    )
    df["Sensitivity_norm_dB"] = df["Sensitivity_raw_dB"] + df["delta_space_Sens_dB"]

    # 6) Fill missing by derivation when two of three are known
    need_sens = df["Sensitivity_norm_dB"].isna() & df["Max_SPL_norm_dB"].notna() & df["Continuous_RMS_norm_W"].notna()
    df.loc[need_sens, "Sensitivity_norm_dB"] = (
        df.loc[need_sens, "Max_SPL_norm_dB"] - 10.0 * safe_log10(df.loc[need_sens, "Continuous_RMS_norm_W"])
    ).round().astype("Int64")
    df.loc[need_sens, "Assumption_Log"] += "[Sens from SPL+P] "

    need_power = df["Continuous_RMS_norm_W"].isna() & df["Max_SPL_norm_dB"].notna() & df["Sensitivity_norm_dB"].notna()
    df.loc[need_power, "Continuous_RMS_norm_W"] = (
        10.0 ** ((df.loc[need_power, "Max_SPL_norm_dB"] - df.loc[need_power, "Sensitivity_norm_dB"]) / 10.0)
    ).round().astype("Int64")
    df.loc[need_power, "Assumption_Log"] += "[P from SPL+Sens] "

    need_spl = df["Max_SPL_norm_dB"].isna() & df["Sensitivity_norm_dB"].notna() & df["Continuous_RMS_norm_W"].notna()
    df.loc[need_spl, "Max_SPL_norm_dB"] = (
        df.loc[need_spl, "Sensitivity_norm_dB"] + 10.0 * safe_log10(df.loc[need_spl, "Continuous_RMS_norm_W"])
    ).round().astype("Int64")
    df.loc[need_spl, "Assumption_Log"] += "[SPL from Sens+P] "

    # 7) Consistency diagnostics (only when raw triad available)
    raw_power_ok = df.get("Continuous RMS (Watt)", pd.Series(index=df.index)).notna()
    raw_spl_ok = df.get("Max SPL (dB)", pd.Series(index=df.index)).notna()
    raw_sens_ok = df.get("Speaker Sensitivity", pd.Series(index=df.index)).notna()
    df["Raw_complete_3val"] = raw_power_ok & raw_spl_ok & raw_sens_ok

    def deviations(row: pd.Series) -> Tuple[float, float, float]:
        # 1) If not complete, return NaNs
        if not bool(row.get("Raw_complete_3val", False)):
            return (float("nan"), float("nan"), float("nan"))
        p_w = float(row["Continuous_RMS_norm_W"])
        sens = float(row["Sensitivity_norm_dB"])
        spl = float(row["Max_SPL_norm_dB"])
        # 2) Expected relationships
        exp_spl = sens + 10.0 * math.log10(p_w)
        exp_sens = spl - 10.0 * math.log10(p_w)
        exp_p = 10.0 ** ((spl - sens) / 10.0)
        # 3) Deviations
        dev_spl = spl - exp_spl
        dev_sens = sens - exp_sens
        dev_p = p_w - exp_p
        return (round(dev_spl, 0), round(dev_sens, 0), round(dev_p, 0))

    df[["Dev_SPL_dB", "Dev_Sens_dB", "Dev_Power_W"]] = df.apply(deviations, axis=1, result_type="expand")

    # 8) Minimal log for large inconsistencies
    bad = (
        df["Dev_SPL_dB"].abs().gt(3)
        | df["Dev_Sens_dB"].abs().gt(3)
        | df["Dev_Power_W"].abs().gt(100)
    )
    n_bad = int(bad.sum())
    if n_bad:
        print(f"Inconsistent specs: {n_bad} rows.")

    return df

# -----------------------------------------------------------
# Post-processing and consolidation (optional utilities)
# -----------------------------------------------------------

def drop_unnamed_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop unnamed artifact columns.
    Behavior:
      - Removes columns starting with 'Unnamed'.
    Rules:
      - Returns a new DataFrame.
    """
    keep = [c for c in df.columns if not c.startswith("Unnamed")]
    return df.loc[:, keep].copy()