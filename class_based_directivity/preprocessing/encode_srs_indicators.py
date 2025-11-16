# ===========================================================
# encode_srs_indicators.py
# -----------------------------------------------------------
# Purpose
#   Encode SRS (sound reinforcement system) indicators:
#   - Human-readable label columns alongside numeric codes
#   - Binarization of nominal multi-category variables
#   - Quantile binning of metric/ordinal-like fields
#   - Light auto-detection for Likert/frequency/binary scales
#
# Contents (order of code)
#   1) Globals and constants
#   2) Helpers and normalizers
#   3) Scale detection and application
#   4) Custom encoders for key survey variables
#   5) Public API
#      - label_encode
#      - label_quantilize
#      - binarize_nominal
#      - apply_indicator_encoding
#
# Column conventions
#   - For any encoded col "X", we insert "X_labels" immediately after.
#   - Numeric codes are 1..K (float to preserve NaN).
#   - label_quantilize writes 1..K (Int64) and "(lo, hi]" labels.
#   - Binarized columns contain "Yes" / "No" (string) and can be re-encoded.
# ===========================================================

from __future__ import annotations

import numpy as np
import pandas as pd

import re
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple

# -----------------------------------------------------------
# 1) Globals and constants
# -----------------------------------------------------------

# Saved label dictionaries for encoded variables, e.g. var_labels["Frequenc"][1] -> "Irregularly"
var_labels: Dict[str, OrderedDict[int, str]] = {}

# Stores binarized column name -> original category value
binarized_label_mapping: Dict[str, object] = {}

# Canonical orders (lowercase tokens for matching)
_AGREE_ORDER = [
    "strongly disagree", "disagree", "somewhat disagree",
    "neutral", "somewhat agree", "agree", "strongly agree",
]
_FREQ_ORDER = ["never", "rarely", "sometimes", "often", "always"]

# 1-based maps for auto-detection
_AGREE_MAP_1 = {k: i + 1 for i, k in enumerate(_AGREE_ORDER)}  # 1..7
_FREQ_MAP_1 = {k: i + 1 for i, k in enumerate(_FREQ_ORDER)}     # 1..5

# Common "non-answer" tokens that map to NA
_NULL_TOKENS = {"", "n/a", "na", "no answer", "none", "missing", "nan", "null"}

# Digit proxy helpers for short binarized names
_NUMBER_WORDS = {  # last digit -> short word
    "0": "zero", "1": "one", "2": "two", "3": "three",
    "4": "four", "5": "five", "6": "six", "7": "seven",
    "8": "eight", "9": "nine",
}
_VOWELS = set("aeiou")

# Precompiled regex
_RE_DIGITS = re.compile(r"\d+")
_RE_ALPHA = re.compile(r"[A-Za-z]")
_RE_NON_ALPHA = re.compile(r"[^A-Za-z]")


# -----------------------------------------------------------
# 2) Helpers and normalizers
# -----------------------------------------------------------

def _norm(x: Any) -> str:
    """
    Return lowercased, stripped string form.

    Rules:
      - None and NaN become "nan" then handled by callers.
      - Always safe to call.

    Behavior:
      - Ensures consistent comparisons for scale detection.
    """
    return str(x).strip().lower()


def _title_if_str(x: Any) -> Any:
    """
    Title-case a string, pass through non-strings.

    Behavior:
      - Keeps capitalization readable in labels.
    """
    return x.title() if isinstance(x, str) else x


def _labels_from_order(order: Sequence[str]) -> List[str]:
    """
    Create human-readable labels from canonical tokens.

    Behavior:
      - Title-cases tokens like "strongly agree" -> "Strongly Agree".
    """
    return [_title_if_str(tok) for tok in order]


def shorten_before_colon(s: pd.Series) -> pd.Series:
    """
    Take everything before the first ':' in each string.

    Use when raw answers contain "A: detail" but only "A" is needed.
    """
    return s.astype(str).str.split(":", n=1).str[0]


def _digit_proxy(v: str) -> str:
    """
    Convert the last numeric part to a 2-consonant proxy + last alpha.

    Examples:
      "Option 3A" -> digit 3 -> word "three" -> "thr" -> "th" + last_alpha
      Returns up to 4 chars. Used for compact, stable binarized names.
    """
    seqs = _RE_DIGITS.findall(v)
    if not seqs:
        return ""
    last_digit = seqs[-1][-1]
    word = _NUMBER_WORDS.get(last_digit, "")
    consonants = "".join(c for c in word if c.lower() not in _VOWELS)
    proxy = consonants[:2]
    alphas = _RE_ALPHA.findall(v)
    last_alpha = alphas[-1] if alphas else ""
    return (proxy + last_alpha)[:4]


# -----------------------------------------------------------
# 3) Scale detection and application
# -----------------------------------------------------------

def _detect_scale_from_values(values: pd.Series) -> Optional[str]:
    """
    Decide which scale fits based on distinct values.

    Returns:
      "agree", "freq", "binary", or None.

    Rules:
      - Values are normalized (lowercase/stripped).
      - Must match at least 3 canonical tokens to trigger agree/freq.
      - Binary recognizes yes/no/true/false/0/1 only.
    """
    vals = {_norm(v) for v in values.dropna().unique()}
    vals = {v for v in vals if v not in _NULL_TOKENS}
    if not vals:
        return None

    agree_hits = vals & set(_AGREE_MAP_1.keys())
    freq_hits = vals & set(_FREQ_MAP_1.keys())

    if vals <= set(_AGREE_MAP_1.keys()) and len(agree_hits) >= 3:
        return "agree"
    if vals <= set(_FREQ_MAP_1.keys()) and len(freq_hits) >= 3:
        return "freq"
    if vals <= {"yes", "no", "true", "false", "0", "1"}:
        return "binary"
    return None


def _apply_scale_with_order(
    ser: pd.Series,
    order: Sequence[str],
    synonyms: Optional[Dict[str, Any]] = None
) -> Tuple[pd.Series, pd.Categorical, List[str]]:
    """
    Map raw values in `ser` to ordered labels based on `order`.

    Steps:
      1) Normalize to lowercase.
      2) Use `synonyms` to map raw -> canonical token or numeric code.
      3) Build ordered Categorical and label series.

    Returns:
      labels_ser, categorical, categories_list
    """
    # 1) Canonical label list
    labels_order = _labels_from_order(order)
    norm = ser.astype(str).map(_norm)

    # 2) Canonicalization function
    def to_label(x: str) -> Any:
        if synonyms is None:
            canon = x
        else:
            canon = synonyms.get(x, np.nan)

        # a) numeric code 1..K
        if isinstance(canon, (int, float)) and not pd.isna(canon):
            i = int(canon)
            return labels_order[i - 1] if 1 <= i <= len(labels_order) else np.nan

        # b) canonical token string
        if isinstance(canon, str):
            try:
                idx = order.index(canon)
                return labels_order[idx]
            except ValueError:
                return np.nan

        # c) fallback
        return np.nan

    # 3) Build Categorical
    labels_ser = norm.map(to_label)
    cat = pd.Categorical(labels_ser, categories=labels_order, ordered=True)
    return labels_ser, cat, labels_order


# -----------------------------------------------------------
# 4) Custom encoders for key survey variables
# -----------------------------------------------------------

def _encode_professionality(ser: pd.Series) -> Tuple[pd.Series, pd.Categorical]:
    """
    Encode professionality: Voluntary < Part-Time < Full-Time.

    Steps:
      1) Normalize tokens.
      2) Match "full", "part", "volunt".
      3) Return labels and ordered Categorical.
    """
    cats = ["Voluntary", "Part-Time", "Full-Time"]

    def map_prof(x: Any) -> Any:
        t = _norm(x)
        if not t or t in _NULL_TOKENS:
            return np.nan
        if t.startswith("full"):
            return "Full-Time"
        if t.startswith("part"):
            return "Part-Time"
        if t.startswith("volunt"):
            return "Voluntary"
        return np.nan

    labels = ser.map(map_prof)
    cat = pd.Categorical(labels, categories=cats, ordered=True)
    return labels, cat


def _encode_frequency(ser: pd.Series) -> Tuple[pd.Series, pd.Categorical]:
    """
    Encode organizer activity frequency to a 5-level ordered set.

    Order:
      1 Irregularly
      2 At least once per season (~April-October)
      3 At least once per quarter (every 3 months)
      4 At least once per month
      5 At least once a week
    """
    cats = [
        "Irregularly",
        "At least once per season (~April-October)",
        "At least once per quarter (every 3 months)",
        "At least once per month",
        "At least once a week",
    ]

    def map_freq(x: Any) -> Any:
        t = _norm(x)
        if not t or t in _NULL_TOKENS:
            return np.nan
        if "irregular" in t:
            return "Irregularly"
        if "season" in t:
            return "At least once per season (~April-October)"
        if "quarter" in t or "3 month" in t or "every 3" in t:
            return "At least once per quarter (every 3 months)"
        if "week" in t:
            return "At least once a week"
        if "month" in t:
            return "At least once per month"
        return np.nan

    labels = ser.map(map_freq)
    cat = pd.Categorical(labels, categories=cats, ordered=True)
    return labels, cat


def _encode_audience(ser: pd.Series) -> Tuple[pd.Series, pd.Categorical]:
    """
    Collapse raw audience brackets into ~100-size steps.

    Mapping:
      <100, 101-200, 201-300, 301-400, >400
    """
    cats = ["Less than 100", "101-200", "201-300", "301-400", "More than 400"]
    collapse_map = {
        "less than 50": "Less than 100",
        "51-100": "Less than 100",
        "101-150": "101-200",
        "151-200": "101-200",
        "201-250": "201-300",
        "251-300": "201-300",
        "301-350": "301-400",
        "351-400": "301-400",
        "more than 400": "More than 400",
    }

    def map_(x: Any) -> Any:
        t = _norm(x)
        if not t or t in _NULL_TOKENS:
            return np.nan
        for orig, collapsed in collapse_map.items():
            if orig in t:
                return collapsed
        return np.nan

    labels = ser.map(map_)
    cat = pd.Categorical(labels, categories=cats, ordered=True)
    return labels, cat


def _encode_number_collectives(ser: pd.Series) -> Tuple[pd.Series, pd.Categorical]:
    """
    Encode number of collectives: "No permanent collective", "1".."5", "More than 5".
    """
    cats = ["No permanent collective", "1", "2", "3", "4", "5", "More than 5"]
    int_re = re.compile(r"\d+")

    def map_nc(x: Any) -> Any:
        if pd.isna(x):
            return np.nan
        t = _norm(x)
        if not t or t in _NULL_TOKENS:
            return np.nan
        if "no permanent" in t or (t.startswith("no ") and "collect" in t):
            return "No permanent collective"
        if ("more than" in t and "5" in t) or t in {">5", "5+", "6+", "> 5"}:
            return "More than 5"
        m = int_re.search(t)
        if m:
            n = int(m.group())
            return str(n) if n <= 5 else "More than 5"
        return np.nan

    labels = ser.map(map_nc)
    cat = pd.Categorical(labels, categories=cats, ordered=True)
    return labels, cat


# -----------------------------------------------------------
# 5) Public API
# -----------------------------------------------------------

def label_encode(
    df: pd.DataFrame,
    cols_to_encode: Sequence[str],
    custom_orders: Optional[Dict[str, Sequence[str]]] = None
) -> pd.DataFrame:
    """
    Encode columns by inserting "col_labels" and converting "col" to 1..K codes.

    Steps:
      1) For each column in cols_to_encode:
         a) If custom order provided: use it directly.
         b) Else if known special column: use custom encoder.
         c) Else try auto-detection: agree, freq, binary.
         d) Else coerce to unordered Categorical (stable order).
      2) Insert "col_labels" immediately after "col".
      3) Save var_labels[col] as OrderedDict(code -> label).

    Behavior:
      - Returns a copy. Original df is not modified.
      - Numeric codes are float to preserve NaN cleanly.

    Raises:
      KeyError if a requested column is missing.
    """
    out = df.copy()
    custom_orders = custom_orders or {}

    def save_mapping(var: str, categories: Sequence[str]) -> None:
        var_labels[var] = OrderedDict((i, str(lab)) for i, lab in enumerate(categories, start=1))

    for col in cols_to_encode:
        if col not in out.columns:
            raise KeyError(f"Column '{col}' not found in DataFrame.")
        label_col = f"{col}_labels"
        ser = out[col]

        # Skip if already labeled (but keep mapping)
        if label_col in out.columns:
            if col not in var_labels:
                cats = list(pd.Categorical(out[label_col]).categories)
                save_mapping(col, cats)
            continue

        # 1) Priority: custom order provided
        if col in custom_orders:
            categories = list(custom_orders[col])
            labels_ser = pd.Series(pd.Categorical(ser, categories=categories, ordered=True), index=ser.index)
            cat = labels_ser.cat

        # 2) Known special columns
        elif col == "Professi":
            labels_ser, cat = _encode_professionality(ser)
            categories = list(pd.Categorical(labels_ser, categories=["Voluntary", "Part-Time", "Full-Time"], ordered=True).categories)

        elif col == "Frequenc":
            labels_ser, cat = _encode_frequency(ser)
            categories = list(cat.categories)

        elif col == "Audience":
            labels_ser, cat = _encode_audience(ser)
            categories = list(cat.categories)

        elif col == "NumberCo":
            labels_ser, cat = _encode_number_collectives(ser)
            categories = list(cat.categories)

        # 3) Auto-detected scales
        else:
            scale = _detect_scale_from_values(ser)
            if scale == "agree":
                labels_ser, cat, categories = _apply_scale_with_order(ser, _AGREE_ORDER, _AGREE_MAP_1)
            elif scale == "freq":
                labels_ser, cat, categories = _apply_scale_with_order(ser, _FREQ_ORDER, _FREQ_MAP_1)
            elif scale == "binary":
                def _bin_lab(x: Any) -> Any:
                    t = _norm(x)
                    if t in {"no", "false", "0"}:
                        return "No"
                    if t in {"yes", "true", "1"}:
                        return "Yes"
                    return np.nan
                labels_ser = ser.map(_bin_lab)
                categories = ["No", "Yes"]
                labels_ser = pd.Series(pd.Categorical(labels_ser, categories=categories, ordered=True), index=ser.index)
                cat = labels_ser.cat
            else:
                # fallback: stable, unordered categories
                labels_ser = pd.Series(pd.Categorical(ser.astype(object)), index=ser.index)
                cat = labels_ser.cat
                categories = list(cat.categories)

        # 4) Insert labels column in place and overwrite numeric codes (1..K)
        insert_pos = out.columns.get_loc(col) + 1
        out.insert(insert_pos, label_col, labels_ser)

        codes = pd.Series(cat.codes, index=ser.index).astype(float)
        codes[labels_ser.isna()] = np.nan
        out[col] = codes + 1.0

        # 5) Save mapping
        save_mapping(col, categories)

    return out


def label_quantilize(df: pd.DataFrame, col: str, n_prct: int) -> Dict[int, str]:
    """
    Quantile-bin numeric column `col` into up to `n_prct` non-empty bins.

    Steps:
      1) Compute quantile boundaries (ignoring NaN).
      2) Rank to percentiles and assign initial codes 1..n_prct.
      3) Drop empty bins and remap to contiguous 1..K.
      4) Overwrite df[col] with Int64 1..K, preserving NaN.
      5) Insert df[f"{col}_labels"] with "(lo, hi]" text next to col.

    Returns:
      labels_by_code: dict[int, str] mapping code -> "(lo, hi]".
    """
    def _fmt_number(x: Any) -> str:
        # 1) Compact integer if near-integer, else trimmed float
        x = float(x)
        if np.isclose(x, round(x)):
            return str(int(round(x)))
        return ("{:.10g}".format(x)).rstrip(".")

    label_col = f"{col}_labels"
    if label_col in df.columns:
        return {}

    s = df[col]
    q_levels = np.linspace(0, 1, n_prct + 1)
    bounds = s.quantile(q_levels).to_list()

    pct = s.rank(method="average", pct=True)
    init_codes = np.ceil(pct * n_prct)
    init_codes[s.isna()] = np.nan
    init_codes = init_codes.astype("Int64")

    counts = init_codes.value_counts(dropna=True)
    non_empty = sorted(counts[counts > 0].index.astype(int).tolist())

    remap = {old: new for new, old in enumerate(non_empty, start=1)}
    final_codes = init_codes.map(remap).astype("Int64")
    df[col] = final_codes

    kept_bounds = [(bounds[k - 1], bounds[k]) for k in non_empty]
    labels_by_code = {remap[old]: f"({_fmt_number(lo)}, {_fmt_number(hi)}]" for old, (lo, hi) in zip(non_empty, kept_bounds)}

    def _lab(code: Any) -> Any:
        if pd.isna(code):
            return pd.NA
        return labels_by_code.get(int(code), pd.NA)

    label_ser = df[col].map(_lab).astype("string")
    pos = df.columns.get_loc(col) + 1
    df.insert(pos, label_col, label_ser)
    return labels_by_code


def binarize_nominal(
    df: pd.DataFrame,
    col: str,
    mapping_dict: Dict[str, object] = binarized_label_mapping
) -> Tuple[List[str], Dict[str, object]]:
    """
    Create binarized Yes/No columns for each category in `col`.
    Empty multi-select cells ([]) are treated as missing (pd.NA), not as "No".

    Steps:
      1) Detect multi-valued cells (list/tuple/ndarray) vs single-valued.
      2) Build compact, stable names using col prefix + category proxy.
      3) For each category, insert a new Yes/No string column.
      4) Track name -> category mapping in `mapping_dict`.

    Returns:
      new_cols: list of newly created column names.
      new_mapping: mapping of new_col_name -> original category (for new only).

    Notes:
      - Skips creation if a matching column already exists and maps to same category.
      - Names are at most 8 chars, stable unless collisions require suffix letters.
    """
    series = df[col]
    is_multi = any(isinstance(x, (list, tuple, np.ndarray)) for x in series.dropna())

    if is_multi:
        vals = sorted({item for cell in series.dropna() for item in cell})
    else:
        vals = sorted(series.dropna().unique())

    new_cols: List[str] = []
    new_mapping: Dict[str, object] = {}
    prefix = _RE_NON_ALPHA.sub("", col)[:4] or "X"
    counts: Dict[str, int] = {}

    for v in vals:
        vs = str(v)
        suffix = _digit_proxy(vs) if _RE_DIGITS.search(vs) else _RE_NON_ALPHA.sub("", vs)[:4]
        base = f"{prefix}{suffix}"[:8] or prefix
        name = base

        # Ensure uniqueness while keeping mapping stable
        while name in df.columns and mapping_dict.get(name) != v:
            counts[base] = counts.get(base, 0) + 1
            letter = chr(64 + counts[base])  # A, B, C...
            name = (base[:7] + letter) if len(base) >= 8 else (base + letter)

        # Skip if already exists and identical mapping
        if name in df.columns and mapping_dict.get(name) == v:
            continue

        def _membership(x: Any) -> Any:
            """
            Return membership for category v in cell x, preserving true missing values.

            Rules:
              - If x is NA (pd.NA/NaN) -> pd.NA
              - If x is a list/tuple/ndarray and is empty -> pd.NA (unanswered multi-select)
              - If x is a list-like and non-empty -> "Yes" if v in x else "No"
              - If x is a string and blank -> pd.NA
              - Else (scalar/non-blank) -> "Yes" if x == v else "No"
            """
            # Multi-select cells
            if isinstance(x, (list, tuple, np.ndarray)):
                if len(x) == 0:
                    return pd.NA  # keep unanswered as missing, not "No"
                return "Yes" if v in x else "No"

            # Scalars / single-valued cells
            if pd.isna(x):
                return pd.NA
            if isinstance(x, str) and x.strip() == "":
                return pd.NA
            return "Yes" if x == v else "No"

        df[name] = series.map(_membership).astype("string")
        mapping_dict[name] = v
        new_cols.append(name)
        new_mapping[name] = v

    return new_cols, new_mapping


def apply_indicator_encoding(
    preproc_df: pd.DataFrame,
    *,
    nominal_encode: Optional[Sequence[str]] = None,
    nominal_orders: Optional[Dict[str, Sequence[str]]] = None,
    ordinal_quantile: Optional[Sequence[str]] = None,
    binarize_encode: Optional[Sequence[str]] = None,
    ordinal_encode: Optional[Sequence[str]] = None,
    likert_encode: Optional[Sequence[str]] = None
) -> Tuple[pd.DataFrame, List[Dict[str, object]], Dict[str, OrderedDict[int, str]]]:
    """
    Run the full indicator-encoding pipeline on `preproc_df`.

    Steps:
      1) Encode nominal variables (ordered where provided).
      2) Quantile-transform ordinal-like metrics (e.g., HI_MAIN) with labels.
      3) Binarize multi-category nominals, encode all new bin columns.
      4) Encode remaining ordinal variables (custom encoders and auto scales).
      5) Encode Likert-scale blocks (auto or custom).

    Returns:
      out_df, binarize_mappings_list, var_labels_snapshot

    Notes:
      - Uses defaults if parameter lists are None.
      - Prints a short line when new binarized columns are created.
    """
    # 1) Defaults (adjust as needed)
    if nominal_encode is None:
        nominal_encode = ["REF_MAIN", "REF_SUB", "ROT_MAIN", "CONF_SCD", "CONF_SUB", "XRA_SIZE", "SWACenLr", "NOIS_APL"]
    if nominal_orders is None:
        nominal_orders = {
            "REF_MAIN": ["E8", "E12-D", "V7P", "CCL12"],
            "REF_SUB": ["E12X", "E15X", "B6", "B22"],
            "ROT_MAI_N": ["V0_H0", "V0_H15", "V15_H0", "V15_H15", "V30_H15"],
            "CONF_SCD": ["SNGLPAIR", "STACKED", "FRONFILL", "DELAY"],
            "CONF_SUB": ["NO ARRAY", "BROADSIDE", "GRADIENT"],
        }
    if ordinal_quantile is None:
        ordinal_quantile = ["HI_MAIN", "LR_MAIN", "N_SUB"]
    if binarize_encode is None:
        binarize_encode = ["REF_SCND", "ROT_SCD", "Role", "Workshop", "Bezirk", "Location", "Season", "MusicGen", "Stage", "OtherSou", "Gender", "Educatio"]
    if ordinal_encode is None:
        ordinal_encode = ["Frequenc", "Professi", "NumberCo", "Audience"]
    if likert_encode is None:
        likert_encode = ["PARTIC", "NOPROF", "FAMATM", "NOWADV", "INTCOM", "NOFEE", "PRIVAT", "SELFOR", "Phase", "Limiter", "Reducing", "Orientat", "FOHMeasu", "DistrMea", "Continge", "Communic", "Prognosi"]

    out = preproc_df.copy()

    # Helper: keep only columns that exist
    def _existing(cols: Sequence[str]) -> List[str]:
        return [c for c in cols if c in out.columns]

    # 1) Encode nominal variables
    nom_cols = _existing(list(nominal_encode))
    if nom_cols:
        out = label_encode(out, nom_cols, {k: v for k, v in (nominal_orders or {}).items() if k in nom_cols})

    # 2) Quantile-transform ordinal-like metrics
    for col in _existing(list(ordinal_quantile)):
        if col == "N_SUB":
            label_quantilize(out, col, 3)
        elif col == "HI_MAIN":
            label_quantilize(out, col, 5)
        else:
            label_quantilize(out, col, 5)

    # 3) Binarize multi-category nominals and encode the new columns
    binarize_mappings_list: List[Dict[str, object]] = []
    for col in _existing(list(binarize_encode)):
        new_cols, new_mapping = binarize_nominal(out, col)
        if new_cols:
            print(f"[binarize_nominal] {col}: created {len(new_cols)} -> {', '.join(new_cols)}")
            binarize_mappings_list.append(new_mapping)
            out = label_encode(out, new_cols)

    # 4) Encode remaining ordinal variables
    ord_cols = _existing(list(ordinal_encode))
    if ord_cols:
        out = label_encode(out, ord_cols)

    # 5) Encode Likert-scale variables
    lik_cols = _existing(list(likert_encode))
    if lik_cols:
        out = label_encode(out, lik_cols)

    # Snapshot var_labels for return
    labels_snapshot = {k: OrderedDict(v) for k, v in var_labels.items()}
    return out, binarize_mappings_list, labels_snapshot