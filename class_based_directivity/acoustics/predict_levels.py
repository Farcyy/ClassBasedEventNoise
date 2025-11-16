# ===========================================================
# predict_levels.py
# -----------------------------------------------------------
# Purpose
#   Predict A- and C-weighted sound pressure levels (LA, LC) at a receiver
#   using ISO 9613-2 terms and octave-band source spectra.
#
# Assumptions (explicit)
#   - Bands: octave centers only (Hz): 63, 125, 250, 500, 1000, 2000, 4000, 8000.
#   - Free-field outdoors; no barrier diffraction, no facade corrections.
#   - ISO 9613-2 divergence and ground attenuation; no meteorological term.
#   - Atmospheric absorption computed per band from temperature and RH.
#   - Directivity correction = H(azimuth) + V(elevation) in dB, nearest angle.
#   - Single point source and single receiver per row.
#   - Optional time-window overlap between FOH and attenuation logs.
#
# Required input columns in `df`
#   - 'FOH_Suffix', 'Att_Suffix' (keys for src_data/att_data dicts)
#   - Geometry: 'r_m', 'cart_src_z', 'cart_meas_z', 'h_off_deg', 'v_off_deg'
#   - Ground:   'Ground_src', 'Ground_att'  (0..1)
#   - Climate:  'FOH Temperature (C)', 'Temperature (C)',
#               'FOH Humidity (%)',    'Humidity (%)'
#
# Public API
#   - predict_level(df, *, src_data, att_data, directivity_h_csv, directivity_v_csv,
#                   time_intersection=True, normalise_on_axis=False) -> DataFrame
#   - estimate_band_levels_at_receiver(Lw_oct, distance_m, alpha_db_per_km,
#                                      ground_term_db, directivity_corr_db)
# ===========================================================
from __future__ import annotations

from pathlib import Path
from typing import Dict, Union
import re

import numpy as np
import pandas as pd

# -----------------------------------------------------------
# Imports from project 
# -----------------------------------------------------------
from class_based_directivity.acoustics.levels import (
    compute_weighted_broadband,
    compute_alpha_band, 
)

import class_based_directivity.acoustics.iso9613_2 as attenuations
from class_based_directivity.acoustics.iso9613_2 import PRED_FREQS
from class_based_directivity.acoustics.levels import _band_leqs

# -----
# Helpers
# -----
# Recognize frequency-like column labels
def _is_freq_label(lbl: str) -> bool:
    """
    Return True if `lbl` looks like an octave-band label.
    Accepts strings like '63', '1k', '1 k', '1000', '1000hz', '500 hz'.
    Non-band columns (e.g., 'date', 'time', 'Att_Suffix') return False.
    """
    s = str(lbl).strip().lower().replace(' ', '')
    # strip optional 'hz' suffix
    if s.endswith('hz'):
        s = s[:-2]
    # optional trailing 'k' for kilo
    if s.endswith('k'):
        s_num = s[:-1]
    else:
        s_num = s
    # must now be purely numeric (int/float)
    return bool(re.fullmatch(r"\d+(\.\d+)?", s_num))


def _rename_band_columns_inplace(df: pd.DataFrame) -> None:
    """
    In-place: convert only frequency-like column labels to float Hz; keep others.

    Rules
      - 'datetime' is preserved as-is (case-insensitive match).
      - Frequency-like labels (per _is_freq_label) are parsed via _parse_freq.
      - All other columns remain unchanged.
    """
    new_cols = []
    for c in df.columns:
        if str(c).strip().lower() == 'datetime':
            new_cols.append('datetime')
        elif _is_freq_label(c):
            new_cols.append(_parse_freq(c))
        else:
            new_cols.append(c)
    df.columns = new_cols


def _parse_freq(lbl: str) -> float:
    """
    Parse common band labels (e.g., '1k', '250', '1000 Hz') to a float in Hz.
    """
    s = str(lbl).lower().replace('hz', '').replace(' ', '')
    s = re.sub(r'(\d+)k(\d+)$', r'\1.\2k', s)  # '2k5' -> '2.5k'
    return float(s[:-1]) * 1_000.0 if s.endswith('k') else float(s)


def _load_directivity(path: Path) -> pd.DataFrame:
    """
    Load an octave-band directivity CSV with rows=angle_deg and columns=bands.

    Behavior
      - Detect the angle column (case-insensitive, accepts 'angle', 'Angle', etc.).
      - Strip non-numeric characters from band column names and cast to float Hz.
      - Return DataFrame indexed by integer angle degrees, columns sorted ascending.
    """
    tbl = pd.read_csv(path)
    angle_col = next(c for c in tbl.columns if 'angle' in c.lower())
    tbl = tbl.rename(columns={angle_col: 'angle'})
    tbl['angle_deg'] = tbl['angle'].astype(str).str.rstrip('°').astype(int)
    tbl = tbl.drop(columns=['angle']).set_index('angle_deg').sort_index()
    # Rename band columns to numeric Hz
    rename_map = {
        orig: float(''.join(ch for ch in str(orig) if ch.isdigit() or ch == '.'))
        for orig in tbl.columns
    }
    tbl = tbl.rename(columns=rename_map)
    # Ensure sorted band order
    tbl = tbl.reindex(columns=sorted(tbl.columns))
    return tbl


def _nearest_angle_row(D: pd.DataFrame, measured_angles: np.ndarray, deg: float) -> pd.Series:
    """
    Return the row for the nearest measured angle to `deg` on a circular 0..360 scale.
    """
    ang = deg % 360.0
    diffs = np.abs(measured_angles - ang)
    diffs = np.minimum(diffs, 360.0 - diffs)
    return D.iloc[np.argmin(diffs)]


# -----------------------------------------------------------
# Main entry point
# -----------------------------------------------------------

def estimate_band_levels_at_receiver(
    Lw_oct: pd.Series | np.ndarray,
    distance_m: float,
    alpha_db_per_km: np.ndarray,
    ground_term_db: np.ndarray,
    directivity_corr_db: np.ndarray,
) -> np.ndarray:
    """
    Compute octave-band receiver levels via:
        Lp(f) = Lw(f) + D_dir(f) - { D_div + D_atm(f) + A_gr(f) }.

    Rules
      - `Lw_oct` must be ordered to match PRED_FREQS.
      - `alpha_db_per_km`, `ground_term_db`, and `directivity_corr_db` are
        per-band arrays aligned to PRED_FREQS.
      - `distance_m` must be > 0.

    Returns
      - 1D NumPy array of octave-band Lp values aligned to PRED_FREQS.
    """
    # 1) Coerce to arrays
    Lw_vals = np.asarray(Lw_oct.values if isinstance(Lw_oct, pd.Series) else Lw_oct, dtype=float)
    D_div_db = attenuations.D_div(distance_m)
    D_atm_db = attenuations.D_atm(distance_m, alpha_db_per_km=np.asarray(alpha_db_per_km, dtype=float))

    # 2) Vectorized band calculation
    Lp = Lw_vals + np.asarray(directivity_corr_db, dtype=float) - (
        D_div_db + np.asarray(D_atm_db, dtype=float) + np.asarray(ground_term_db, dtype=float)
    )
    return Lp

def predict_level(
    df: pd.DataFrame,
    *,
    src_data: Dict[str, pd.DataFrame],
    att_data: Dict[str, pd.DataFrame],
    directivity_h_csv: Union[str, Path],
    directivity_v_csv: Union[str, Path],
    time_intersection: bool = True,
    normalise_on_axis: bool = False,
) -> pd.DataFrame:
    """
    Predict LA and LC per row of `df` using ISO 9613-2 terms and octave bands.

    Parameters
      df : DataFrame with required geometry, climate, ground, and key columns.
      src_data, att_data : dict mapping suffix -> DataFrame of time histories
          (must include 'datetime' and octave-band columns matching PRED_FREQS).
      directivity_h_csv, directivity_v_csv : paths to CSVs with rows=angle degrees
          and columns=octave band centers in Hz; corrections are summed (H+V).
      time_intersection : if True, intersect source and attenuation windows.
      normalise_on_axis : if True, subtract the on-axis (0 deg) H+V reference.

    Returns
      Copy of `df` with 'Est_LA' and 'Est_LC' columns (floats, one decimal).
    """
    out = df.copy()
    out.columns = out.columns.str.strip()
    bands = PRED_FREQS.copy()

    # 1) Load directivity patterns
    dir_h = _load_directivity(Path(directivity_h_csv))
    dir_v = _load_directivity(Path(directivity_v_csv))
    measured_angles = dir_h.index.to_numpy(dtype=float)

    if normalise_on_axis:
        d_on_axis = dir_h.loc[0] + dir_v.loc[0]

    # 2) Ensure output columns
    for col in ('Est_LA', 'Est_LC'):
        if col not in out.columns:
            out[col] = np.nan

    # 3) Row-wise prediction
    for idx, row in out.iterrows():
        foh_key, att_key = row.get('FOH_Suffix'), row.get('Att_Suffix')
        if foh_key not in src_data or att_key not in att_data:
            continue

        # 3.1 Parse and normalise time-history frames
        src_df = src_data[foh_key].copy()
        att_df = att_data[att_key].copy()
        for df_tmp in (src_df, att_df):
            _rename_band_columns_inplace(df_tmp)
            df_tmp['datetime'] = pd.to_datetime(df_tmp['datetime'])

        # 3.2 Determine time window
        s_min, s_max = src_df['datetime'].agg(['min', 'max'])
        a_min, a_max = att_df['datetime'].agg(['min', 'max'])
        start = max(s_min, a_min) if time_intersection else a_min
        end = min(s_max, a_max) if time_intersection else a_max
        if not (pd.notna(start) and pd.notna(end)) or start > end:
            continue

        # 3.3 Source octave-band spectrum (Lw) over the window
        Lw_oct = _band_leqs(src_df, bands, start, end)
        if Lw_oct.isna().all():
            continue

        # 3.4 Environment and ground
        r = float(row.get('r_m', np.nan))
        if not np.isfinite(r) or r <= 0:
            continue

        # Alpha per band
        t_avg = 0.5 * (row.get('FOH Temperature (C)') + row.get('Temperature (C)'))
        rh_avg = 0.5 * (row.get('FOH Humidity (%)') + row.get('Humidity (%)')) / 100.0
        alpha = compute_alpha_band(t_avg, rh_avg, bands)

        hs = float(row.get('cart_src_z', np.nan))
        hr = float(row.get('cart_meas_z', np.nan))
        Gs = float(row.get('Ground_src', np.nan))
        Gr = float(row.get('Ground_att', np.nan))
        Agr_db = attenuations.A_gr(bands=bands, dp=r, hs=hs, hr=hr, Gs=Gs, Gr=Gr)

        # 3.5 Directivity correction (H + V) at nearest angles
        ah = float(row.get('h_off_deg', 0.0)) % 360.0
        av = float(row.get('v_off_deg', 0.0)) % 360.0
        d_sum = _nearest_angle_row(dir_h, measured_angles, ah) + _nearest_angle_row(dir_v, measured_angles, av)
        if normalise_on_axis:
            d_sum = d_sum.subtract(d_on_axis, fill_value=0)
        dir_corr_db = np.array([d_sum.iloc[(np.abs(d_sum.index - f)).argmin()] for f in bands], dtype=float)

        # 3.6 Propagation per band and broadband metrics
        Lp_oct = estimate_band_levels_at_receiver(
            Lw_oct=Lw_oct,
            distance_m=r,
            alpha_db_per_km=alpha,
            ground_term_db=Agr_db,
            directivity_corr_db=dir_corr_db,
        )
        LA = compute_weighted_broadband(Lp_oct, bands, weight='A')
        LC = compute_weighted_broadband(Lp_oct, bands, weight='C')

        # 3.7 Write results
        out.at[idx, 'Est_LA'] = round(float(LA), 1)
        out.at[idx, 'Est_LC'] = round(float(LC), 1)

    return out
