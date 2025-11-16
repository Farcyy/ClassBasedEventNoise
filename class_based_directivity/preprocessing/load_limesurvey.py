# ===========================================================
# import_limesurvey.py
# -----------------------------------------------------------
# Purpose
#   Utilities to clean, normalize, and consolidate survey data
#   for PA/SRS configurations. Focus on column hygiene, geometry
#   parsing, dummy-group collapsing, metric conversion, and
#   consistent handling of missing values.
#
# Contents (order of code)
#   1) Helpers (detection and parsing)
#      - is_dummy_column
#   2) Column name hygiene
#      - simplify_column_names
#   3) "[other]" geometry handling
#      - other_handling
#   4) Dummy-group collapsing (var[option] -> list)
#      - collapse_dummy_groups
#   5) Value conversions
#      - pairs_values_conversion
#      - convert_to_metrics
#   6) Derived features and consolidation
#      - calculate_subwoofer_pairs
#      - consolidate_horrot
#      - consolidate_SW_geometry
#   7) Manual corrections
#      - correct_speaker_data
#   8) Missing-data policies
#      - fill_speaker_config_missings
#      - fill_rotation_missings
#      - fill_DL_missings
#   9) Order main speaker
#      - Order logic: Highest Suspension / Horizontal Distance 
#
# Column conventions
#   - Speaker types: TopSpeaker, LineArray, SubWoofer.
#   - Geometry slots: HI, LR, VerRot, HorRot, DL2..DL4.
#   - Yes/No flags end with "YN"; matching counts end with "Pairs".
#   - Dummy-coded options use "var[option]" pattern; "other" holds text.
# ===========================================================

from __future__ import annotations
import re
import numpy as np
import pandas as pd
from pandas import Series, DataFrame
from collections import defaultdict

# -----------------------------------------------------------
# Helper: detect dummy-coded columns
# -----------------------------------------------------------
def is_dummy_column(series: Series) -> bool:
    """
    Return True if a series contains only 'yes'/'no' values (case-insensitive), ignoring nulls.
    """
    vals = series.dropna().map(lambda x: x.strip().lower() if isinstance(x, str) else x)
    return set(vals.unique()).issubset({'yes', 'no'})


# -----------------------------------------------------------
# Column name simplification
# -----------------------------------------------------------
def simplify_column_names(df: DataFrame) -> DataFrame:
    """
    Strip suffix after first '.' in each column name.
    Special case: rename 'LineArraysYN' -> 'LineArrayYN'.
    """
    new_cols = []
    for col in df.columns:
        base = col.split('.', 1)[0].strip()
        if base == "LineArraysYN":
            base = "LineArrayYN"
        new_cols.append(base)
    df.columns = new_cols
    return df

# -----------------------------------------------------------
# Handle '[other]' columns for geometry values
# -----------------------------------------------------------
def other_handling(df: DataFrame) -> DataFrame:
    """
    Process '[other]' geometry columns (LR, HI, DL):
      - Print non-empty '[other]' values
      - Replace main value if '[other]' has numeric >= threshold
      - If '[other]' has only text: set main to NaN
      - If main == 'Other' but '[other]' is empty: set main to NaN
      - Drop all '[other]' columns afterwards
    """
    df = df.copy()

    max_map_val = {'LR': 10.0, 'HI': 10.0, 'DL': 25.0}
    max_map_str = {'LR': "10 m", 'HI': "10 m", 'DL': "25 m"}
    oth_pat = re.compile(r"^(.*?)(LR|HI|DL)([1-4])?\[other\]$")

    other_cols = [c for c in df.columns if oth_pat.match(c)]
    for other in other_cols:
        m = oth_pat.match(other)
        base = f"{m.group(1)}{m.group(2)}{m.group(3)}"
        if base not in df:
            continue

        thr   = max_map_val[m.group(2)]
        label = max_map_str[m.group(2)]

        mask_non_empty = df[other].notna() & df[other].astype(str).str.strip().ne('')
        if mask_non_empty.any():
            print(f"\nOther values in '{other}':")
            for idx, val in df.loc[mask_non_empty, other].items():
                print(f"  - Row {idx}: {val}")

            parsed = pd.Series(index=df.index, dtype="float64")
            for idx in df.index[mask_non_empty]:
                text = str(df.at[idx, other])
                mnum = re.search(r"([-+]?\d*\.?\d+)", text)
                parsed.at[idx] = float(mnum.group(1)) if mnum else np.nan

            mask_high = parsed >= thr
            mask_text = mask_non_empty & parsed.isna()
            df.loc[mask_high, base] = label
            df.loc[mask_text, base] = np.nan

        mask_base_only = df[base].astype(str).eq("Other") & (~mask_non_empty)
        df.loc[mask_base_only, base] = np.nan

    return df.drop(columns=other_cols)

# -----------------------------------------------------------
# Collapse dummy-coded groups var[option] -> list column
# -----------------------------------------------------------
def collapse_dummy_groups(df: DataFrame, *, empty_as: object = "") -> DataFrame:
    """
    Collapse dummy-coded multi-select columns like 'var[option]' into a single list column.

    Steps:
      1) Detect groups with regex 'var[option]'.
      2) Keep groups with >1 col where all non-'other' cols look like dummies.
      3) For each row, collect options marked as selected:
         - Strings: 'yes','true','1','y','ja' (case-insensitive).
         - Numerics/bools: exactly 1 or True (0/False ignored).
         - 'other': include if non-empty string is present.
         Missing values are ignored (never counted as True).
      4) Replace original group with new list column placed at the position of the
         first column of the group. If no picks, write `empty_as` (default "").
    """
    def is_dummy_col(s: Series) -> bool:
        # 1) drop missing; if nothing left, do NOT treat as dummy
        sc = s.dropna()
        if sc.empty:
            return False
        # 2) numeric/bool: only 0/1 allowed
        if pd.api.types.is_bool_dtype(sc) or pd.api.types.is_integer_dtype(sc):
            return set(pd.unique(sc.astype(int))).issubset({0, 1})
        if pd.api.types.is_float_dtype(sc):
            vals = set(pd.unique(sc.astype(float)))
            return vals.issubset({0.0, 1.0})
        # 3) strings: allow yes/no/true/false/1/0
        vals = sc.astype(str).str.strip().str.lower().unique()
        return set(vals).issubset({"yes", "no", "true", "false", "1", "0", ""})

    # 1) detect groups
    pattern = re.compile(r"^(.*?)\[(.*?)\]$")
    groups: Dict[str, List[Tuple[str, str, int]]] = defaultdict(list)
    for idx, col in enumerate(df.columns):
        m = pattern.match(col)
        if m:
            groups[m.group(1).strip()].append((col, m.group(2).strip(), idx))

    # 2) filter valid groups
    to_collapse = {
        var: sorted(cols, key=lambda x: x[2])
        for var, cols in groups.items()
        if len(cols) > 1 and all(
            (opt.lower() == "other") or is_dummy_col(df[col])
            for col, opt, _ in cols
        )
    }

    # 3) collapse
    collapsed = {}
    for var, cols in to_collapse.items():
        def gather(row: Series):
            picks = []
            for col, opt, _ in cols:
                val = row[col]
                # handle 'other' as free text presence
                if opt.lower() == "other":
                    if isinstance(val, str) and val.strip():
                        picks.append("other")
                    continue

                # ignore missing entirely
                if pd.isna(val):
                    continue

                # strings
                if isinstance(val, str):
                    v = val.strip().lower()
                    if v in {"yes", "y", "true", "1", "ja"}:
                        picks.append(opt)
                    continue

                # booleans/integers
                if isinstance(val, (bool, np.bool_)):
                    if bool(val) is True:
                        picks.append(opt)
                    continue

                if isinstance(val, (int, np.integer)):
                    if int(val) == 1:
                        picks.append(opt)
                    continue

                # floats: accept only exactly 1.0 (and not NaN, already filtered)
                if isinstance(val, (float, np.floating)):
                    try:
                        if float(val) == 1.0:
                        # note: do NOT use bool(val); bool(np.nan) == True
                            picks.append(opt)
                    except Exception:
                        pass

            return picks if picks else empty_as

        first_idx = cols[0][2]
        collapsed[var] = (first_idx, df.apply(gather, axis=1), {c for c, *_ in cols})

    if not collapsed:
        return df.copy()

    # 4) column order: insert new var at position of first group col
    dummy_cols = set().union(*(info[2] for info in collapsed.values()))
    final_order, inserted = [], set()
    for col in df.columns:
        placed = False
        for var, (first_idx, _, group) in collapsed.items():
            if col in group and var not in inserted:
                final_order.append(var)
                inserted.add(var)
                placed = True
                break
        if not placed and col not in dummy_cols:
            final_order.append(col)

    # 5) build result
    df_new = df.drop(columns=dummy_cols).copy()
    for var, (_, series, _) in collapsed.items():
        df_new[var] = series
    return df_new[final_order]

# -----------------------------------------------------------
# Map textual pair responses -> numeric values
# -----------------------------------------------------------
def pairs_values_conversion(x):
    """
    Convert textual response to number:
      - 'Only...' -> 0.5
      - '1'-'4'   -> integer
      - 'More...' -> 4
      - Else -> None
    """
    s = str(x).strip()
    if s.startswith('Only'):
        return 0.5
    if s and (s[0].isdigit() or s.startswith('More')):
        return 4 if s.startswith('More') else int(s[0])
    return None

# -----------------------------------------------------------
# Convert metric-like string columns -> float
# -----------------------------------------------------------
def convert_to_metrics(df: DataFrame, cols=None, verbose=True) -> DataFrame:
    """
    Convert metric columns to float64.

    Detection (if cols not given):
      - TopSpeaker, LineArray, SubWoofer + suffix LR, HI, VerRot, HorRot, DL2-4
      - SWArrayLR, HI, WI, HorRot, VerRot
      - LineArrayNumber1-4
      - Exclude '[other]' columns
    """
    if cols is None:
        metric_cols = []
        speaker_types = ["TopSpeaker", "LineArray", "SubWoofer"]
        suffixes = ['LR', 'HI', 'VerRot', 'HorRot', 'DL']
        for col in df.columns:
            if col.endswith('[other]'):
                continue
            for sp in speaker_types:
                if col.startswith(sp):
                    if col.startswith(f"{sp}DL"):
                        num = col[len(sp)+2:]
                        if num.isdigit() and int(num) in (2, 3, 4):
                            metric_cols.append(col)
                            break
                    elif any(suf in col for suf in suffixes if suf != 'DL'):
                        metric_cols.append(col)
                        break
            else:
                if col.startswith("SWArray") and col[len("SWArray"):] in ['LR', 'HI', 'WI', 'HorRot', 'VerRot']:
                    metric_cols.append(col)
            if re.fullmatch(r"LineArrayNumber[1-4]", col):
                metric_cols.append(col)
        cols = metric_cols

    if verbose:
        print("Columns for metric conversion:", cols)

    number_pattern = re.compile(r"([-+]?\d*\.?\d+)")
    def _convert(cell, colname):
        if pd.isnull(cell) or (isinstance(cell, str) and cell.strip() == ''):
            return np.nan
        text = str(cell).strip()
        if colname.startswith('LineArrayNumber'):
            m = re.search(r"(\d+)", text)
            return float(m.group(1)) if m else np.nan
        if '°' in text or 'm' in text:
            m = number_pattern.search(text)
            return float(m.group(1)) if m else np.nan
        try:
            return float(text)
        except ValueError:
            return np.nan

    for col in cols:
        df[col] = df[col].apply(lambda x: _convert(x, col)).astype('float64')
    return df

# -----------------------------------------------------------
# Subwoofer pairs calculation
# -----------------------------------------------------------
def calculate_subwoofer_pairs(df: DataFrame) -> DataFrame:
    """
    Compute SubWooferPairs for broadside/gradient arrays.
    - Ignore 'Endfire'
    - Pairs = (width * height) / 2, capped at 4
    """
    def is_na(val): return pd.isna(val) or (isinstance(val, str) and val.strip().lower() == 'n/a')
    def safe(val):
        try: return max(float(val), 1.0)
        except (TypeError, ValueError): return 1.0

    def calc(row):
        types = row.get('SWArrayTypes', [])
        if not isinstance(types, (list, tuple)):
            types = []
        if 'Endfire' in types:
            return np.nan
        if row.get('SubWooferArrayYN') == 'Yes':
            raw_wi, raw_hi = row.get('SWArrayCountWI'), row.get('SWArrayCountHI')
            if is_na(raw_wi) and is_na(raw_hi):
                return np.nan
            wi, hi = safe(raw_wi), safe(raw_hi)
            pairs = (wi * hi) / 2
            return pairs if pairs <= 4 else 4
        return row.get('SubWooferPairs', np.nan)

    df = df.copy()
    df['SubWooferPairs'] = df.apply(calc, axis=1)
    return df


# -----------------------------------------------------------
# Merge DelayLine HorRot into HorRot
# -----------------------------------------------------------
def consolidate_horrot(df: DataFrame) -> DataFrame:
    """
    Merge DelayLine HorRot columns into main HorRot for TopSpeaker/LineArray 2-4.
    """
    df = df.copy()
    for t in ("TopSpeaker", "LineArray"):
        for n in (2, 3, 4):
            src, dst = f"{t}DelHorRot{n}", f"{t}HorRot{n}"
            if src in df:
                if dst not in df:
                    df[dst] = pd.NA
                df[dst] = df[src].combine_first(df[dst])
                df.drop(columns=src, inplace=True)
    return df


# -----------------------------------------------------------
# Fill SubWoofer geometry slots
# -----------------------------------------------------------
def consolidate_SW_geometry(df: DataFrame) -> DataFrame:
    """
    Fill SubWooferHI/LR slots and zero DL slots based on SubWooferPairs.
    """
    out = df.copy()
    if 'SubWooferArrayYN' not in out:
        return out

    mask = out['SubWooferArrayYN'] == 'Yes'
    pairs = pd.to_numeric(out.get('SubWooferPairs', 0), errors='coerce').fillna(0).astype(int)
    hi_vals = out.get('SWArrayHI', pd.Series(pd.NA, index=out.index))
    lr_vals = out.get('SWArrayLR', pd.Series(pd.NA, index=out.index))

    for i in range(1, 5):
        sel = mask & (pairs >= i)
        if f'SubWooferHI{i}' in out:
            out.loc[sel, f'SubWooferHI{i}'] = hi_vals[sel]
        if f'SubWooferLR{i}' in out:
            out.loc[sel, f'SubWooferLR{i}'] = lr_vals[sel]

    for i in (2, 3, 4):
        sel = mask & (pairs >= i)
        if f'SubWooferDL{i}' in out:
            out.loc[sel, f'SubWooferDL{i}'] = 0
    return out

# -----------
# Manual Corrections for Errors in Speaker Data
# -----------
def correct_speaker_data(df: pd.DataFrame, mapping_df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize speaker brand/model fields and resolve 'Other' using a mapping table.

    Steps:
    1) Copy df; detect update groups for TopSpeaker/LineArray/SubWoofer slots 2-4.
        If Same{i} == 'Yes', copy Brand1/Model1 (and Brand1[other] if available) to Brand{i}/Model{i}.
    2) Normalize mapping_df strings. Expected cols: old_other, old_model, new_brand, new_model.
    3) For each Brand{n} == 'Other':
        - If mapping row matches (old_other and optional old_model), set new_brand/new_model.
        - If not mapped and 'other' text suggests DIY, set brand to 'DIY'.
        - Else, log a missing mapping.
    4) Drop [other] columns of Brand/Model and Same2..Same4 flags.
    5) Apply special-case fixes for known kits that should be TopSpeaker+SubWoofer instead of LineArray.
    6) Return cleaned frame.
    """
    df = df.copy()
    cols = set(df.columns)
    speaker_types = ["TopSpeaker", "LineArray", "SubWoofer"]
    indices = [2, 3, 4]

    # 1) propagate Brand1/Model1 to i=2..4 where Same{i} == 'Yes'
    updates: list[tuple[str, list[str], list[str]]] = []
    for spk in speaker_types:
        b1, m1 = f"{spk}Brand1", f"{spk}Model1"
        b1o = f"{b1}[other]"
        for i in indices:
            same = f"{spk}Same{i}"
            b, m = f"{spk}Brand{i}", f"{spk}Model{i}"
            bo = f"{b}[other]"
            if {same, b, m, b1, m1}.issubset(cols):
                if bo in cols and b1o in cols:
                    updates.append((same, [b, m, bo], [b1, m1, b1o]))
                else:
                    updates.append((same, [b, m], [b1, m1]))

    for same, targets, sources in updates:
        mask = (df[same] == "Yes").to_numpy()
        if not mask.any():
            continue
        targ_vals = df[targets].to_numpy()
        src_vals = df[sources].to_numpy()
        new_vals = np.where(mask[:, None], src_vals, targ_vals)
        df[targets] = pd.DataFrame(new_vals, index=df.index, columns=targets)

    # 2) normalize mapping table strings
    mapping = (
        mapping_df.fillna("")
        .astype(str)
        .apply(lambda col: col.str.strip(), axis=0)
    )

    # 3) resolve 'Other' brands using mapping, then DIY fallback
    diy = {"diy", "eigenbau", "selbstbau"}

    for st in speaker_types:
        for n in range(1, 5):
            b_col = f"{st}Brand{n}"
            o_col = b_col + "[other]"
            m_col = f"{st}Model{n}"
            if b_col not in df.columns or m_col not in df.columns:
                continue
            has_o = o_col in df.columns
            for idx, val in df[b_col].items():
                if str(val).strip().lower() != "other":
                    continue
                other = str(df.at[idx, o_col]).strip() if has_o else ""
                model = str(df.at[idx, m_col]).strip()
                mapped = False
                for _, rule in mapping.iterrows():
                    if (rule.old_other and other.lower() != rule.old_other.lower()):
                        continue
                    if rule.old_model:
                        if model.lower() != rule.old_model.lower():
                            continue
                    elif model:
                        continue
                    df.at[idx, b_col] = rule.new_brand or pd.NA
                    df.at[idx, m_col] = rule.new_model or pd.NA
                    mapped = True
                    break
                if mapped:
                    continue
                if any(k in other.lower() for k in diy):
                    df.at[idx, b_col] = "DIY"
                    continue
                print(f"[Missing] row {idx}: {b_col}='Other', {o_col}='{other}', {m_col}='{model}' no mapping")
            
    drop_cols = [c for c in df.columns if re.match(r'.*(?:Brand|Model)\d+\[other\]$', c)
                 or re.match(r'.*Same[2-4]$', c)]
    if drop_cols:
        print(f"Dropping non-relevant speaker columns: {drop_cols}")
        df = df.drop(columns=drop_cols, errors='ignore')

    # -----------
    # Handling Special Cases
    # -----------

    QSCmask = (
        (df.get('LineArrayBrand1') == 'QSC Audio Products')
        & (df.get('LineArrayModel1') == 'Musikanlage QSC K 12.2 2.1 Set 4 (6000 Watt)')
    )

    dBmask = (
        (df.get('LineArrayBrand1') == 'dBTechnologies')
        & (df.get('LineArrayModel1') == 'es602')
    )

    ACSmask = (
        (df.get('TopSpeakerModel1') == 'ACS-510 Active System')
    )

    LDmask = (
        (df.get('TopSpeakerBrand1') == 'LD Systems')
        & (df.get('TopSpeakerModel1') == 'Le Dave 15')
    )

    EVmask = (
        ((df.get('LineArrayBrand1') == 'Electro-Voice')
        & (df.get('LineArrayModel1') == 'EV EVOLVE 90 set with column'))
    )

    if QSCmask.any():
        df.loc[QSCmask, 'TopSpeakerBrand1'] = 'QSC Audio Products'
        df.loc[QSCmask, 'TopSpeakerModel1'] = 'K 12.2'
        df.loc[QSCmask, 'SubWooferBrand1'] = 'QSC Audio Products'
        df.loc[QSCmask, 'SubWooferModel1'] = 'KS 112'
        df.loc[QSCmask, 'TopSpeakerPairs'] = 1
        df.loc[QSCmask, 'TopSpeakerYN'] = 'Yes'
        df.loc[QSCmask, 'TopSpeakerLR1'] = df.loc[QSCmask, 'LineArrayLR1']
        df.loc[QSCmask, 'LineArrayHI1'] = df.loc[QSCmask, 'LineArrayHI1']
        df.loc[QSCmask, 'TopSpeakerHorRot1'] = df.loc[QSCmask, 'LineArrayHorRot1']
        df.loc[QSCmask, 'TopSpeakerVerRot1'] = df.loc[QSCmask, 'LineArrayVerRot1']
        df.loc[QSCmask, ['LineArrayModel1', 'LineArrayBrand1', 'LineArrayLR1', 'LineArrayHI1', 'LineArrayHorRot1', 'LineArrayVerRot1', 'LineArrayNumber1']] = np.nan
        df.loc[QSCmask, 'LineArrayYN'] = 'No'
        df.loc[QSCmask, 'LineArrayPairs'] = 0

    if dBmask.any():
        df.loc[dBmask, 'TopSpeakerBrand1'] = 'dBTechnologies'
        df.loc[dBmask, 'TopSpeakerModel1'] = 'es602'
        df.loc[dBmask, 'TopSpeakerPairs'] = 1
        df.loc[dBmask, 'TopSpeakerYN'] = 'Yes'
        df.loc[dBmask, 'TopSpeakerLR1'] = df.loc[dBmask, 'LineArrayLR1']
        df.loc[dBmask, 'LineArrayHI1'] = df.loc[dBmask, 'LineArrayHI1']
        df.loc[dBmask, 'TopSpeakerHorRot1'] = df.loc[dBmask, 'LineArrayHorRot1']
        df.loc[dBmask, 'TopSpeakerVerRot1'] = df.loc[dBmask, 'LineArrayVerRot1']
        df.loc[dBmask, ['LineArrayModel1', 'LineArrayBrand1', 'LineArrayLR1', 'LineArrayHI1', 'LineArrayHorRot1', 'LineArrayVerRot1', 'LineArrayNumber1']] = np.nan
        df.loc[dBmask, 'LineArrayYN'] = 'No'
        df.loc[dBmask, 'LineArrayPairs'] = 0

    if EVmask.any():
        df.loc[EVmask, 'TopSpeakerBrand1'] = 'Electro-Voice'
        df.loc[EVmask, 'TopSpeakerModel1'] = 'EV EVOLVE 90 set with column'
        df.loc[EVmask, 'TopSpeakerPairs'] = 1
        df.loc[EVmask, 'TopSpeakerYN'] = 'Yes'
        df.loc[EVmask, 'TopSpeakerLR1'] = df.loc[EVmask, 'LineArrayLR1']
        df.loc[EVmask, 'LineArrayHI1'] = df.loc[EVmask, 'LineArrayHI1']
        df.loc[EVmask, 'TopSpeakerHorRot1'] = df.loc[EVmask, 'LineArrayHorRot1']
        df.loc[EVmask, 'TopSpeakerVerRot1'] = df.loc[EVmask, 'LineArrayVerRot1']
        df.loc[EVmask, ['LineArrayModel1', 'LineArrayBrand1', 'LineArrayLR1', 'LineArrayHI1', 'LineArrayHorRot1', 'LineArrayVerRot1', 'LineArrayNumber1']] = np.nan
        df.loc[EVmask, 'LineArrayYN'] = 'No'
        df.loc[EVmask, 'LineArrayPairs'] = 0

    if LDmask.any():
        df.loc[LDmask, 'TopSpeakerBrand1'] = 'LD Systems'
        df.loc[LDmask, 'TopSpeakerModel1'] = 'LeDave 15 Top'
        df.loc[LDmask, 'SubWooferBrand1'] = 'LD Systems'
        df.loc[LDmask, 'SubWooferModel1'] = 'LeDave 15 Sub'

    if ACSmask.any():
        df.loc[ACSmask, 'TopSpeakerModel1'] = 'ACS-510 Active System Top'
        df.loc[ACSmask, 'SubWooferModel1'] = 'ACS-510 Active System Sub'

    df = df.copy()

    return df

# -----------
# Handling Missing Data on PA Configuration (Assuming no response is "No")
# -----------
def fill_speaker_config_missings(df):
    """
    Fill missing Yes/No flags (columns ending with 'YN') with 'No'
    and set corresponding missing pair counts to 0.

    Steps:
      1) Copy input.
      2) Fill NaN in core YN columns with 'No'.
      3) For each YN column, if YN == 'No' and its '*Pairs' is NaN, set pairs to 0.
    """
    df = df.copy()

    yn_cols = ["TopSpeakerYN", "LineArrayYN", "SubWooferYN", "SubWooferArrayYN"]
    existing_yn = [c for c in yn_cols if c in df.columns]
    if existing_yn:
        df[existing_yn] = df[existing_yn].fillna("No")

    for yn in existing_yn:
        pair_col = yn.replace("YN", "Pairs")
        if pair_col in df.columns:
            mask = (df[yn] == "No") & df[pair_col].isna()
            df.loc[mask, pair_col] = 0

    return df


# -----------
# Handling Missing Data on Speaker Rotation (Assuming no response means no speaker rotation)
# -----------
def fill_rotation_missings(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each of TopSpeaker, LineArray, SubWoofer and indices 1-4:
      - If corresponding YN == 'No', leave VerRot/HorRot as NaN.
      - Else, where HI or LR >= 0 and rotation is NaN, set rotation to 0 deg.

    Steps:
      - 0 deg rotation can be assumed if speakers are adjacent or placed flat.
      - Given survey structure, missing rotation implies 0 deg unless absent.
    """
    df = df.copy()
    types = ["TopSpeaker", "LineArray", "SubWoofer"]
    indices = range(1, 5)

    # 1) coerce all relevant columns to numeric (silently)
    cols = [
        f"{t}{kind}{i}"
        for t in types
        for i in indices
        for kind in ("HI", "LR", "VerRot", "HorRot")
        if f"{t}{kind}{i}" in df.columns
    ]
    if cols:
        df[cols] = df[cols].apply(pd.to_numeric, errors="coerce")

    # 2) fill rotations with 0 deg where HI/LR present and not explicitly absent
    for t in types:
        yn_col = f"{t}YN"
        skip = df[yn_col] == "No" if yn_col in df.columns else pd.Series(False, index=df.index)
        for i in indices:
            hi, lr = f"{t}HI{i}", f"{t}LR{i}"
            vr, hr = f"{t}VerRot{i}", f"{t}HorRot{i}"
            if {hi, lr, vr, hr}.issubset(df.columns):
                # vertical rotation
                m_v = df[hi].ge(0) & df[vr].isna() & ~skip
                df.loc[m_v, vr] = 0
                # horizontal rotation
                m_h = df[lr].ge(0) & df[hr].isna() & ~skip
                df.loc[m_h, hr] = 0

    return df


# -----------
# Handling Missing Data on Delay Line (Assuming no response means no delay line)
# -----------
def fill_DL_missings(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each speaker type (TopSpeaker, LineArray, SubWoofer) and channels 2-4,
    if the row has enough pairs (Pairs >= i):
      - Treat missing or non-'Yes' DLYN{i} as 'No'.
      - Where DLYN{i} == 'No', set DL{i} to 0.

    Steps:
      1) For each type, get Pairs and coerce to numeric.
      2) For i in 2..4, if row qualifies (pairs >= i), normalize DLYN{i} to 'No' unless 'Yes'.
      3) Zero DL{i} where DLYN{i} is 'No'.
    """
    df = df.copy()
    types = ["TopSpeaker", "LineArray", "SubWoofer"]
    indices = range(2, 5)

    for t in types:
        pair_col = f"{t}Pairs"
        if pair_col not in df.columns:
            continue
        pairs = pd.to_numeric(df[pair_col], errors="coerce")

        for i in indices:
            dlyn_col = f"{t}DLYN{i}"
            dl_col = f"{t}DL{i}"
            if dlyn_col not in df.columns or dl_col not in df.columns:
                continue

            # only consider rows where pairs >= i
            cond = pairs >= i

            # 1) normalize DLYN to 'No' where not explicitly 'Yes'
            mask_no = cond & (df[dlyn_col] != "Yes")
            df[dlyn_col] = df[dlyn_col].where(~mask_no, other="No")

            # 2) set DL to 0 where DLYN is 'No'
            mask_zero = cond & (df[dlyn_col] == "No")
            df[dl_col] = df[dl_col].where(~mask_zero, other=0)

    return df

# -----------
# Order main speaker
# -----------
def order_main_speakers(df: pd.DataFrame):
    """
    Reorder speaker slots so that for each group in ("TopSpeaker", "LineArray"):
      - sort by height (HI) descending
      - then by LR descending
    Keeps all grp-columns (HI, LR, VerRot, …) in sync via swaps.
    Returns a new DataFrame and a list of IDs (from column 'id') where swaps occurred.
    """
    df = df.copy()
    swapped_ids = []
    groups = ["TopSpeaker", "LineArray"]
    slots = range(1, 5)

    for idx, row in df.iterrows():
        row_id = row.get("id", idx)
        for grp in groups:
            # build (hi, lr) tuples per slot, defaulting any bad/missing to 0
            metrics = {
                i: (
                    pd.to_numeric(row.get(f"{grp}HI{i}", 0), errors="coerce") or 0,
                    pd.to_numeric(row.get(f"{grp}LR{i}", 0), errors="coerce") or 0
                )
                for i in slots
            }

            # sort slots by (hi, lr) descending
            sorted_slots = sorted(metrics, key=lambda i: metrics[i], reverse=True)

            # figure out which positions actually move
            swaps = [
                (new_pos, orig_slot)
                for new_pos, orig_slot in enumerate(sorted_slots, start=1)
                if orig_slot != new_pos
            ]

            if swaps:
                swapped_ids.append(row_id)
                # perform each swap across all grp-columns
                for new_pos, orig_slot in swaps:
                    for col in df.columns:
                        if col.startswith(grp) and col.endswith(str(new_pos)):
                            other = col[:-len(str(new_pos))] + str(orig_slot)
                            if other in df.columns:
                                df.at[idx, col], df.at[idx, other] = (
                                    df.at[idx, other],
                                    df.at[idx, col],
                                )

    return df, swapped_ids
