# ===========================================================
# validation_measurements.py (notebook cell)
# -----------------------------------------------------------
# Purpose
#   Load, summarize, edit, and export validation measurement logs
#   (FOH and far-field "attenuation") recorded as third-octave RTA logs.
#
# Public API
#   - read_third_octave_log(path)
#   - load_measurement_dicts(measurement_aux_df, foh_dir, ff_dir)
#   - summarize_measurement_dict(data_dict)
#   - remove_time_window_for_pair(foh_data, att_data, foh_key, att_key, window_start, duration_s)
#   - save_validation_spectra_long(measurement_aux_df, foh_data, att_data, src_data, freqs, ...)
#   - dms_to_dd(dms)
#   - DMS_to_local_cartesian(df, ...)
#   - compute_off_axis_angle(p_src, p_foh, p_meas)
#   - add_spherical_coord(df)
# ===========================================================

from __future__ import annotations

import os
import math
import re
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from pyproj import Proj

# If you use A-weight normalization in save_validation_spectra_long
# this import is required. If not needed, you may comment it out.

from class_based_directivity.acoustics.levels import compute_weighted_bands

# -----------------------------------------------------------
# Module-level regex patterns
# -----------------------------------------------------------
_DMS_RE = re.compile(
    r"""
    ^\s*
    ([+-]?\d+(?:\.\d+)?)     # degrees
    \D+                      # sep
    (\d+(?:\.\d+)?)          # minutes
    \D+                      # sep
    (\d+(?:\.\d+)?)          # seconds
    \s*([NnSsEeWw])\s*       # hemisphere
    $
    """,
    re.VERBOSE,
)

# -----------------------------------------------------------
# Reader: third-octave RTA log (one file)
# -----------------------------------------------------------
def read_third_octave_log(path: str) -> pd.DataFrame:
    """
    Parse a third-octave RTA log into a DataFrame.

    Behavior:
      - Finds the main header line containing "Date" and "Band [Hz]".
      - Stops rows at the "RTA LOG Results over the whole log period" tail marker.
      - Keeps all band columns as floats (no band-range filtering here).
      - Ensures Date and Time columns are strings.

    Returns:
      - DataFrame with columns: Date, Time, Timer, and band columns as strings.
        Band columns are cast to float values.

    Raises:
      - RuntimeError if header or tail markers are not found.
    """
    # 1) Read all lines (format is relatively small and line-oriented)
    with open(path, "r") as f:
        lines = f.readlines()

    # 2) Locate the main header row
    header_idx = None
    for idx, L in enumerate(lines):
        if L.strip().startswith("Date") and "Band [Hz]" in L:
            header_idx = idx
            break
    if header_idx is None:
        raise RuntimeError(f"No main header in {path}")

    # 3) Locate the tail marker that ends sample rows
    tail_idx = None
    for j in range(header_idx + 2, len(lines)):
        if lines[j].strip().startswith("# RTA LOG Results over the whole log period"):
            tail_idx = j
            break
    if tail_idx is None:
        raise RuntimeError(f"No tail marker in {path}")

    # 4) Build column names from header (remove the "Band [Hz]" token)
    hdr = lines[header_idx].strip().replace("Band [Hz]", "Band_Hz")
    tokens = hdr.split()
    col_names = [t for t in tokens if t != "Band_Hz"]

    # 5) Slice the data block and load as whitespace-delimited table
    data_start = header_idx + 2
    n_data_rows = tail_idx - data_start
    df = pd.read_csv(
        path,
        sep=r"\s+",
        skiprows=data_start,
        names=col_names,
        nrows=n_data_rows,
        engine="python",
    )

    # 6) Normalize types for later time handling and band math
    df["Date"] = df["Date"].astype(str)
    df["Time"] = df["Time"].astype(str)

    # 7) Cast all band columns to float (columns after the first four)
    band_cols = col_names[4:]
    df[band_cols] = df[band_cols].astype(float)

    return df

# -----------------------------------------------------------
# Loader: build FOH and attenuation dictionaries
# -----------------------------------------------------------
def load_measurement_dicts(
    measurement_aux_df: pd.DataFrame,
    foh_dir: str = "data/validation/foh",
    ff_dir: str = "data/validation/farfield",
) -> tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    """
    Pre-load FOH and far-field attenuation logs into dictionaries.

    Rules:
      - Uses columns "FOH_Suffix", "Att_Suffix", and "FOH_Offset" from measurement_aux_df.
      - Builds a naive datetime column by combining Date and Time (errors='coerce').
      - Applies FOH_Offset seconds to the far-field datetime.

    Returns:
      - foh_dict: key = FOH_Suffix -> DataFrame with 'datetime'
      - att_dict: key = Att_Suffix -> DataFrame with 'datetime'
    """
    # 1) Init caches
    foh_dict: Dict[str, pd.DataFrame] = {}
    att_dict: Dict[str, pd.DataFrame] = {}
    foh_offset_col = "FOH_Offset"

    # 2) Iterate rows and populate caches if missing
    for _, row in measurement_aux_df.iterrows():
        foh_key = row["FOH_Suffix"]
        att_key = row["Att_Suffix"]
        offset_sec = row[foh_offset_col]

        # 2a) FOH data
        if foh_key not in foh_dict:
            foh_path = os.path.join(foh_dir, f"{foh_key}RTA_3rd_Log.txt")
            df_foh = read_third_octave_log(foh_path)
            df_foh["datetime"] = pd.to_datetime(df_foh["Date"] + " " + df_foh["Time"], errors="coerce")
            foh_dict[foh_key] = df_foh

        # 2b) Attenuation (far-field) data
        if att_key not in att_dict:
            att_path = os.path.join(ff_dir, f"{att_key}RTA_3rd_Log.txt")
            df_att = read_third_octave_log(att_path)
            df_att["datetime"] = pd.to_datetime(df_att["Date"] + " " + df_att["Time"], errors="coerce")
            df_att["datetime"] += pd.Timedelta(seconds=offset_sec)
            att_dict[att_key] = df_att

    return foh_dict, att_dict

# -----------------------------------------------------------
# Summarizer: quick structure overview of a measurement dict
# -----------------------------------------------------------
def summarize_measurement_dict(data_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Summarize a measurement dictionary.

    Returns a DataFrame with one row per suffix:
      - suffix_key
      - n_rows
      - n_cols
      - start_datetime
      - end_datetime
    """
    # 1) Build simple summaries
    rows = []
    for key, df in data_dict.items():
        rows.append(
            {
                "suffix_key": key,
                "n_rows": int(df.shape[0]),
                "n_cols": int(df.shape[1]),
                "start_datetime": df["datetime"].min(),
                "end_datetime": df["datetime"].max(),
            }
        )
    # 2) Return compact table
    return pd.DataFrame(rows)

# -----------------------------------------------------------
# Editor: remove a short time window for a FOH/ATT pair
# -----------------------------------------------------------
def remove_time_window_for_measurement_pair(
    foh_data: Dict[str, pd.DataFrame],
    att_data: Dict[str, pd.DataFrame],
    foh_key: str,
    att_key: str,
    window_start: pd.Timestamp,
    duration_s: int = 10,
) -> None:
    """
    Remove a time window from both FOH and ATT DataFrames in-place for the given pair.

    Parameters:
      - foh_data: dict mapping FOH suffix -> DataFrame with 'datetime'
      - att_data: dict mapping Att suffix -> DataFrame with 'datetime'
      - foh_key: FOH suffix key
      - att_key: Att suffix key
      - window_start: left edge of the window (inclusive)
      - duration_s: window length in seconds (default 10)

    Notes:
      - Modifies foh_data[foh_key] and att_data[att_key] in place.
    """
    # 1) Compute end time
    window_end = window_start + pd.Timedelta(seconds=duration_s)

    # 2) Slice by inverted masks and reset indices
    df_foh = foh_data[foh_key]
    df_att = att_data[att_key]
    mask_foh = ~df_foh["datetime"].between(window_start, window_end)
    mask_att = ~df_att["datetime"].between(window_start, window_end)

    # 3) Assign filtered copies back to dicts
    foh_data[foh_key] = df_foh.loc[mask_foh].reset_index(drop=True)
    att_data[att_key] = df_att.loc[mask_att].reset_index(drop=True)

# -----------------------------------------------------------
# Exporter: compute and save long-format spectra
# -----------------------------------------------------------
def save_validation_spectra(
    measurement_aux_df: pd.DataFrame,
    foh_data: Dict[str, pd.DataFrame],
    att_data: Dict[str, pd.DataFrame],
    src_data: Optional[Dict[str, pd.DataFrame]],
    freqs: Iterable[float],
    out_dir_foh: str = "data/validation/third_octave_spectra/foh_validation_measurement_spectra",
    out_dir_src: str = "data/validation/third_octave_spectra/src_validation_measurement_spectra",
    use_time_intersection: bool = True,
    normalize_by_A: bool = False,
    round_decimals: int = 2,
) -> None:
    """
    Compute and save spectra in long format (one row per frequency) as tab-delimited .txt files.

    Outputs:
      - ATT x FOH: per-band Leq over the ATT-FOH overlap window.
      - ATT x SRC: per-band Leq over the ATT-SRC overlap (falls back to FOH key if SRC missing).
      - Optional normalization so A-weighted sum equals 0 dB.
      - Columns written: ['Att_Suffix','FOH_Suffix' or 'SRC_Suffix','Frequency','Leq'].

    Notes:
      - Creates output directories if needed.
      - Expects DataFrames to contain a 'datetime' column and band columns keyed by frequency.
    """
    # 1) Ensure output directories
    os.makedirs(out_dir_foh, exist_ok=True)
    os.makedirs(out_dir_src, exist_ok=True)

    # 2) Normalize frequency list to floats (and keep Python-native list)
    py_freqs = [float(f) for f in freqs]

    # ---- helpers (scoped to this routine) ----
    def _ensure_numeric_band_cols(df: pd.DataFrame) -> pd.DataFrame:
        """
        Rename band columns that can be parsed as float strings to float-valued column names.
        Leaves 'datetime' intact.
        """
        # a) Build rename map from str->float where possible
        col_map = {}
        for c in df.columns:
            if isinstance(c, str) and c != "datetime":
                try:
                    col_map[c] = float(c)
                except ValueError:
                    pass
        # b) Apply rename and return
        return df.rename(columns=col_map)

    def _to_datetime(df: pd.DataFrame) -> None:
        """Ensure column 'datetime' is datetime64[ns]."""
        if not np.issubdtype(df["datetime"].dtype, np.datetime64):
            df["datetime"] = pd.to_datetime(df["datetime"])

    def _leq_db(arr: np.ndarray) -> float:
        """Power-mean level in dB, ignoring NaNs. Returns NaN if empty."""
        a = arr[~np.isnan(arr)]
        return 10.0 * np.log10(np.mean(10.0 ** (a / 10.0))) if a.size else np.nan

    def _compute_spectrum(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
        """Compute per-band Leq between start and end for py_freqs."""
        window = df.loc[(df["datetime"] >= start) & (df["datetime"] <= end)]
        return np.array([_leq_db(window.get(f, pd.Series(dtype=float)).to_numpy()) for f in py_freqs])

    # 3) Iterate measurement pairs
    for _, row in measurement_aux_df.iterrows():
        at = row["Att_Suffix"]
        fh = row["FOH_Suffix"]
        sc = row.get("SRC_Suffix", fh)

        # 3a) Prepare DataFrames and types
        df_att = att_data[at].copy(); _to_datetime(df_att)
        df_foh = _ensure_numeric_band_cols(foh_data[fh].copy()); _to_datetime(df_foh)

        # 3b) Compute ATT x FOH time window
        t0_a, t1_a = df_att["datetime"].min(), df_att["datetime"].max()
        t0_f, t1_f = df_foh["datetime"].min(), df_foh["datetime"].max()
        if use_time_intersection:
            s_foh, e_foh = max(t0_a, t0_f), min(t1_a, t1_f)
        else:
            s_foh, e_foh = t0_a, t1_a

        # 3c) Write ATT x FOH if window is valid
        if not (pd.isna(s_foh) or pd.isna(e_foh) or s_foh > e_foh):
            spec_foh = _compute_spectrum(df_foh, s_foh, e_foh)

            # Optional A-weight normalization
            if normalize_by_A:
                rec = {str(f): spec_foh[i] for i, f in enumerate(py_freqs)}
                df_one = pd.DataFrame([rec])
                LA_sum = compute_weighted_bands(df_one, np.array(py_freqs), weight="A", band_type="third").iat[0]
                spec_foh = spec_foh - LA_sum

            spec_foh = np.round(spec_foh, round_decimals)

            df_long = pd.DataFrame(
                {
                    "Att_Suffix": at,
                    "FOH_Suffix": fh,
                    "Frequency": py_freqs,
                    "Leq": spec_foh,
                }
            )
            df_long.to_csv(os.path.join(out_dir_foh, f"{at}.txt"), sep="\t", index=False)
        else:
            print(f"[WARN] FOH window empty for {at}/{fh}, skipping.")

        # 3d) ATT x SRC if source logs provided
        if src_data and sc in src_data:
            df_src = _ensure_numeric_band_cols(src_data[sc].copy()); _to_datetime(df_src)
            t0_s, t1_s = df_src["datetime"].min(), df_src["datetime"].max()
            if use_time_intersection:
                s_src, e_src = max(t0_a, t0_s), min(t1_a, t1_s)
            else:
                s_src, e_src = t0_a, t1_a

            if not (pd.isna(s_src) or pd.isna(e_src) or s_src > e_src):
                spec_src = _compute_spectrum(df_src, s_src, e_src)

                if normalize_by_A:
                    rec = {str(f): spec_src[i] for i, f in enumerate(py_freqs)}
                    df_one = pd.DataFrame([rec])
                    LA_sum = compute_weighted_bands(df_one, np.array(py_freqs), weight="A", band_type="third").iat[0]
                    spec_src = spec_src - LA_sum

                spec_src = np.round(spec_src, round_decimals)

                df_long = pd.DataFrame(
                    {
                        "Att_Suffix": at,
                        "SRC_Suffix": sc,
                        "Frequency": py_freqs,
                        "Leq": spec_src,
                    }
                )
                df_long.to_csv(os.path.join(out_dir_src, f"{at}.txt"), sep="\t", index=False)
            else:
                print(f"[WARN] SRC window empty for {at}/{sc}, skipping.")
        else:
            print(f"[INFO] No src_data for key '{sc}', skipping SRC output.")

# -----------------------------------------------------------
# DMS -> decimal degrees
# -----------------------------------------------------------
def dms_to_dd(dms: str) -> float:
    """
    Convert a single DMS string to decimal degrees.

    Rules
      - Accepts flexible separators (degree sign, quotes, spaces, dashes).
      - Hemisphere letters N/E positive, S/W negative.
      - Raises ValueError if parsing fails or input is not a string.

    Examples
      "52°31'12.3\"N", "52-31-12.3N", "52 31 12.3 N"
    """
    _DMS_RE = re.compile(r'(\d+)[°\s]+(\d+)[\'′\s]+([\d\.]+)[\"″\s]*([NSEW])')


    # 1) Validate input type
    if not isinstance(dms, str):
        raise ValueError(f"Unexpected DMS value: {dms!r}")

    # 2) Parse components
    m = _DMS_RE.search(dms.strip())
    if not m:
        raise ValueError(f"Could not parse DMS: {dms!r}")
    deg_s, min_s, sec_s, hemi = m.groups()

    # 3) Compute decimal degrees
    deg = float(deg_s)
    minute = float(min_s)
    second = float(sec_s)
    dd = deg + minute / 60.0 + second / 3600.0
    hemi = hemi.upper()
    return -dd if hemi in ("S", "W") else dd

# -----------------------------------------------------------
# DMS positions -> Local Cartesian
# -----------------------------------------------------------
def DMS_to_local_cartesian(
    df: pd.DataFrame,
    src_col: str = "Source Position",
    foh_col: str = "FOH Position",
    meas_col: str = "Measurement Position",
    rel_alt_col: str = "Relative Altitude of Measurement Position",
    speaker_z_cols: Optional[List[str]] = None,
    round_decimals: int = 1,
    verbose: bool = False,
) -> pd.DataFrame:
    """
    Append local Cartesian X/Y/Z columns derived from geodetic DMS positions.

    Coordinate frame
      - Project to an azimuthal-equidistant plane centered at the source.
      - Rotate so the vector source->FOH aligns with +X.
      - Heights (Z) are relative to the speaker-center height:
          * source Z = 0.0
          * FOH Z    = 2.0 m - center_height
          * meas Z   = 2.0 m - center_height + relative_altitude

    Input requirements
      - Columns contain single-token DMS strings for lat and lon separated by space, e.g.:
          "52°31'12.3\"N 13°24'45.6\"E" (lat token, lon token).
      - speaker_z_cols lists candidate columns with speaker heights. The mean of all
        non-null values found in the row is used as center height.

    Returns
      - A copy with added: cart_src_x/y/z, cart_foh_x/y/z, cart_meas_x/y/z
    """
    # 1) Defaults
    if speaker_z_cols is None:
        speaker_z_cols = ["SubWooferHI", "TopSpeakerHI", "LineArrayHI"]

    # 2) Cache projections per unique source lat/lon
    proj_cache: Dict[Tuple[float, float], Proj] = {}

    def compute_row(row: pd.Series) -> pd.Series:
        """
        Compute local Cartesian coordinates for a single row.
        """
        # 1) Parse lat/lon for source, FOH, and measurement
        try:
            lat0, lon0 = [dms_to_dd(tok) for tok in row[src_col].split()]
            lat1, lon1 = [dms_to_dd(tok) for tok in row[foh_col].split()]
            lat2, lon2 = [dms_to_dd(tok) for tok in row[meas_col].split()]
        except Exception as ex:
            raise ValueError(f"Bad DMS strings in row {row.name}: {ex}") from ex

        # 2) Determine speaker-center height from available columns
        heights: List[float] = []
        for c in speaker_z_cols:
            val = row.get(c, np.nan)
            if pd.notna(val):
                heights.append(float(val))
        if not heights:
            raise ValueError(f"No speaker height columns present in row: {row.name}")
        center_h = float(np.mean(heights))

        # 3) Create or reuse azimuthal-equidistant projection centered at source
        key = (round(lat0, 6), round(lon0, 6))
        proj = proj_cache.get(key)
        if proj is None:
            proj = Proj(proj="aeqd", lat_0=lat0, lon_0=lon0, ellps="WGS84")
            proj_cache[key] = proj

        # 4) Project FOH and measurement points to XY
        x1, y1 = proj(lon1, lat1)
        x2, y2 = proj(lon2, lat2)

        # 5) Rotate so source->FOH aligns with +X
        theta = float(np.arctan2(y1, x1))
        c, s = np.cos(-theta), np.sin(-theta)
        R = np.array([[c, -s], [s, c]])
        fx, fy = R.dot(np.array([x1, y1]))
        mx, my = R.dot(np.array([x2, y2]))

        # 6) Compute Z coordinates relative to center height
        src_z = 0.0
        foh_z = 2.0 - center_h
        rel_alt = row.get(rel_alt_col, 0.0)
        rel_alt = 0.0 if pd.isna(rel_alt) else float(rel_alt)
        meas_z = 2.0 - center_h + rel_alt

        # 7) Package as a small series (rounded)
        rd = int(round_decimals)
        return pd.Series(
            {
                "cart_src_x": 0.0,
                "cart_src_y": 0.0,
                "cart_foh_x": round(float(fx), rd),
                "cart_foh_y": round(float(fy), rd),
                "cart_meas_x": round(float(mx), rd),
                "cart_meas_y": round(float(my), rd),
                "cart_src_z": round(float(src_z), rd),
                "cart_foh_z": round(float(foh_z), rd),
                "cart_meas_z": round(float(meas_z), rd),
            }
        )

    # 3) Apply row-wise and merge back
    coords = df.apply(compute_row, axis=1)
    out = pd.concat([df, coords], axis=1)

    # 4) Optional short logging
    if verbose:
        print(f"[DMS_to_local_cartesian] Added Cartesian coords for {len(out):,} rows.")

    return out

# -----------------------------------------------------------
# Stable axis-relative spherical (helpers)
# -----------------------------------------------------------
def _unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Return unit vector; NaNs when norm is too small.
    """
    n = np.linalg.norm(v)
    if n < eps:
        return np.full_like(v, np.nan, dtype=float)
    return v / n

def _wrap180(deg: float) -> float:
    """
    Wrap degrees to [-180, 180].
    """
    x = (deg + 180.0) % 360.0
    return x - 180.0

# -----------------------------------------------------------
# Off-Axis spherical angles (relative to Source-Foh axis)
# -----------------------------------------------------------
def compute_rel_off_axis(
    p_src: np.ndarray,
    p_foh: np.ndarray,
    p_meas: np.ndarray,
) -> Tuple[float, float, float, float]:
    """
    Compute off-axis-relative angles.

    Returns
      r_m          : distance source->measurement in meters
      off_axis_deg : angle between forward axis and measurement dir (0 on-axis)
      h_off_deg    : signed horizontal off-axis (right +, left -) in [-180, 180]
      v_off_deg    : signed vertical   off-axis (up +, down -)   in [-180, 180]

    Local loudspeaker frame
      - forward f_hat = unit(source->FOH)
      - up      u_hat = projection of world +Z onto plane perp f_hat
                        (fallback to world +X when near vertical)
      - right   r_hat = f_hat x u_hat
    """
    # 1) Build local frame
    f = _unit(p_foh - p_src)               # forward (main axis)
    m_vec = p_meas - p_src
    r_m = float(np.linalg.norm(m_vec))
    if not np.isfinite(r_m) or r_m == 0.0 or np.any(np.isnan(f)):
        return r_m, np.nan, np.nan, np.nan
    m = _unit(m_vec)

    # 2) Robust "up" vector from world +Z with fallback
    z = np.array([0.0, 0.0, 1.0])
    u = z - np.dot(z, f) * f
    if np.linalg.norm(u) < 1e-9:
        x = np.array([1.0, 0.0, 0.0])      # fallback if forward parallel Z
        u = x - np.dot(x, f) * f
    u = _unit(u)

    # 3) Right vector
    r = _unit(np.cross(f, u))

    # 4) Projections and angles
    mf = float(np.dot(m, f))
    mr = float(np.dot(m, r))
    mu = float(np.dot(m, u))

    off_axis_deg = math.degrees(math.acos(np.clip(mf, -1.0, 1.0)))
    h_off_deg = _wrap180(math.degrees(math.atan2(mr, mf)))  # right +, left -
    v_off_deg = _wrap180(math.degrees(math.atan2(mu, mf)))  # up +, down -
    return r_m, off_axis_deg, h_off_deg, v_off_deg

# -----------------------------------------------------------
# Add spherical coordinations (relative to Source-Foh axis)
# -----------------------------------------------------------
def add_spherical_coord(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add axis-relative spherical coordinates to a DataFrame.

    Adds columns
      - r_m        : distance source->measurement in meters
      - polar_deg  : off-axis angle (0 on-axis) relative to FOH axis
      - h_off_deg  : signed horizontal off-axis (right +)
      - v_off_deg  : signed vertical   off-axis (up +)

    Expects df columns
      cart_src_{x,y,z}, cart_foh_{x,y,z}, cart_meas_{x,y,z}

    Notes
      - Iterates row-wise; non-numeric or NaN inputs propagate NaNs.
    """
    # 1) Prepare output and new columns
    out = df.copy()
    for col in ["r_m", "polar_deg", "h_off_deg", "v_off_deg"]:
        out[col] = np.nan

    # 2) Row-wise computation (preserves original behavior)
    for idx, row in out.iterrows():
        # ERROR SOURCE: non-numeric/NaN coordinates will propagate NaNs through.
        p_src = np.array(
            [row["cart_src_x"], row["cart_src_y"], row["cart_src_z"]], dtype=float
        )
        p_foh = np.array(
            [row["cart_foh_x"], row["cart_foh_y"], row["cart_foh_z"]], dtype=float
        )
        p_meas = np.array(
            [row["cart_meas_x"], row["cart_meas_y"], row["cart_meas_z"]], dtype=float
        )

        r_m, off_axis, h_off, v_off = compute_rel_off_axis(p_src, p_foh, p_meas)
        out.at[idx, "r_m"] = r_m
        out.at[idx, "polar_deg"] = off_axis
        out.at[idx, "h_off_deg"] = h_off
        out.at[idx, "v_off_deg"] = v_off

    return out