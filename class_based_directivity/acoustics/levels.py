# ===========================================================
# compute_levels.py
# -----------------------------------------------------------
# Purpose
#   SPL utilities for weighting, broadband aggregation, atmospheric
#   absorption, and time-windowed LAeq/LCeq computations.
#   Includes a simple inversion helper to estimate source band levels
#   from FOH measurements using ISO 9613-2 style terms.
#
# Public API
#   - compute_weighted_bands(df, freqs, weight='A', band_type='third'|'octave')
#   - compute_weighted_broadband(Lp_db, freqs, weight='A')
#   - compute_alpha_band(temp_C, rh, frequencies, p_amb_kPa=...)
#   - compute_absorption_correction(frequency_hz, R, temperature_k=..., ...)
#   - compute_leq(measurement_aux_df, src_dict=..., att_dict=..., foh_dict=..., ...)
#   - estimate_source_from_foh(foh_df, meta_row, freqs, verbose=False)
# ===========================================================

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import pandas as pd
import librosa

# ISO 9613-1 terms (atmospheric absorption sub-model)
from acoustic_toolbox.standards.iso_9613_1_1993 import (
    REFERENCE_PRESSURE,
    REFERENCE_TEMPERATURE,
    saturation_pressure,
    molar_concentration_water_vapour,
    relaxation_frequency_oxygen,
    relaxation_frequency_nitrogen,
    attenuation_coefficient,
)

# Geometry and ISO 9613-2 style attenuation terms
from .geometrics import distance_3d
from .iso9613_2 import D_div, A_gr, D_atm

# -----------------------------------------------------------
# Common band centers
# -----------------------------------------------------------
PRED_FREQS = np.array([63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0])

# -----------------------------------------------------------
# Helpers: L_eq utilities
# -----------------------------------------------------------

def _leq(vals: np.ndarray) -> float:
    """
    Energy-average (L_eq) in dB for a 1D array with NaNs ignored.
    Returns NaN if there are no finite values.
    """
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    return float('nan') if v.size == 0 else 10.0 * np.log10(np.mean(10.0 ** (v / 10.0)))


def _band_leqs(df_band: pd.DataFrame, bands: np.ndarray, start, end) -> pd.Series:
    """
    Compute L_eq over [start, end] for each octave band in `bands`.

    Requirements
      - `df_band` must contain a 'datetime' column and band columns in Hz
        (either numeric or strings parsable by `_parse_freq`).
    """
    # 1) Slice window
    window = df_band.loc[(df_band['datetime'] >= start) & (df_band['datetime'] <= end)]
    # 2) Compute per-band L_eq in the canonical band order
    leqs = []
    for f in bands:
        col = str(int(f)) if str(int(f)) in window.columns else f
        series = window.get(col, pd.Series(dtype=float))
        leqs.append(_leq(series.to_numpy()))
    return pd.Series(leqs, index=bands, dtype=float)

# -----------------------------------------------------------
# Band weighting and aggregation
# -----------------------------------------------------------

def compute_weighted_bands(
    df: pd.DataFrame,
    freqs: np.ndarray,
    weight: str = "A",
    band_type: str = "third",
) -> pd.Series:
    """
    Compute A- or C-weighted SPL (dB) time series from band data.

    Modes:
      - 'third':
        1) For each requested third-octave center in `freqs`, pick nearest column.
        2) Convert dB->linear power per band, apply per-band weights, sum powers.
      - 'octave':
        1) For each octave center in `freqs`, group contained third-octave columns (within +/- 1/2 octave),
           sum unweighted powers to form octave-band power.
        2) Apply a single weight for the octave center, then sum across octaves.

    Returns a pd.Series aligned to df.index.
    """
    # 1) Normalize frequency array
    freqs = np.asarray(freqs, dtype=float)

    # 2) Map numeric center frequency -> column name
    numeric_to_col: Dict[float, str] = {}
    for col in df.columns:
        try:
            numeric_to_col[float(col)] = col
        except (TypeError, ValueError):
            continue
    if not numeric_to_col:
        raise KeyError("No numeric-looking band columns found in DataFrame")

    # 3) Weighting values at requested centers
    w = weight.upper()
    if w not in ("A", "C"):
        raise ValueError("weight must be 'A' or 'C'")
    w_db = librosa.A_weighting(freqs) if w == "A" else librosa.C_weighting(freqs)
    w_lin = 10.0 ** (w_db / 10.0)

    # 4) Aggregation logic
    mode = band_type.lower()
    if mode == "third":
        # 4a) Select nearest third-octave column per requested center
        cols: list[str] = []
        for f in freqs:
            nearest = min(numeric_to_col.keys(), key=lambda x: abs(x - f))
            cols.append(numeric_to_col[nearest])
        vals = df[cols].astype(float).values  # shape (n_samples, n_bands)
        lin = 10.0 ** (vals / 10.0)
        power_sum = np.dot(lin, w_lin)

    elif mode == "octave":
        # 4b) Group 1/3-octave columns into octave bands, sum unweighted power per group
        groups: list[np.ndarray] = []
        for f in freqs:
            low, high = f / np.sqrt(2.0), f * np.sqrt(2.0)
            keys = [k for k in numeric_to_col if low <= k <= high]
            if not keys:
                # Fallback to nearest if no group members found
                nearest = min(numeric_to_col.keys(), key=lambda x: abs(x - f))
                keys = [nearest]
            cols = [numeric_to_col[k] for k in sorted(keys)]
            vals = df[cols].astype(float).values
            lin = 10.0 ** (vals / 10.0)
            groups.append(lin.sum(axis=1))
        stacked = np.column_stack(groups)  # shape (n_samples, n_octaves)
        power_sum = np.dot(stacked, w_lin)

    else:
        raise ValueError("band_type must be 'third' or 'octave'")

    # 5) Safe back-conversion to dB
    power_sum = np.maximum(power_sum, np.finfo(float).tiny)
    spl = 10.0 * np.log10(power_sum)
    return pd.Series(spl, index=df.index)


# -----------------------------------------------------------
# Broadband helper (single row)
# -----------------------------------------------------------

def compute_weighted_broadband(
    Lp_db: np.ndarray,
    freqs: np.ndarray,
    weight: str = "A",
) -> float:
    """
    Return a broadband weighted SPL (dB) from one row of octave-band levels.

    Steps:
      1) Wrap `Lp_db` and `freqs` into a 1-row DataFrame with string columns.
      2) Call `compute_weighted_bands(..., band_type='octave')`.
      3) Return the scalar value.
    """
    # 1) Build 1xN DataFrame with columns named by frequency Hz
    df = pd.DataFrame([Lp_db], columns=[str(f) for f in np.asarray(freqs, dtype=float)])

    # 2) Compute weighted time series (single value)
    spl_series = compute_weighted_bands(
        df=df, freqs=np.asarray(freqs, dtype=float), weight=weight, band_type="octave"
    )

    # 3) Extract scalar
    return float(spl_series.iloc[0])


# -----------------------------------------------------------
# Atmospheric absorption (ISO 9613-1)
# -----------------------------------------------------------

def compute_alpha_band(
    temp_C: float,
    rh: float,
    frequencies: np.ndarray,
    p_amb_kPa: float = REFERENCE_PRESSURE,
) -> np.ndarray:
    """
    Return atmospheric absorption coefficient alpha (dB/km) at band centers.

    Inputs:
      - temp_C: ambient temperature in Celsius.
      - rh: relative humidity in [0..1] or [0..100].
      - frequencies: array of center frequencies in Hz.
      - p_amb_kPa: ambient pressure in kPa.

    Notes:
      - Uses ISO 9613-1 helper functions (oxygen/nitrogen relaxation, etc.).
      - Output is in dB/km to match common ISO 9613-2 usage.
    """
    # 1) Normalize inputs
    frequencies = np.asarray(frequencies, dtype=float)
    T = float(temp_C) + 273.15  # convert to Kelvin

    # 2) Saturation vapor pressure (kPa)
    p_sat_kPa = saturation_pressure(T)

    # 3) Water-vapor mole fraction in percent (per ISO 9613-1)
    H_percent = rh * 100.0 if rh <= 1.0 else rh
    h_percent = H_percent * (p_sat_kPa / p_amb_kPa)

    # 4) Relaxation frequencies (Hz)
    f_rO = relaxation_frequency_oxygen(p_amb_kPa, h_percent)
    f_rN = relaxation_frequency_nitrogen(p_amb_kPa, T, h_percent)

    # 5) Attenuation coefficient in dB/m -> convert to dB/km
    alpha_db_per_m = attenuation_coefficient(
        p_amb_kPa,
        T,
        REFERENCE_PRESSURE,
        REFERENCE_TEMPERATURE,
        f_rN,
        f_rO,
        frequencies,
    )
    alpha_db_per_km = alpha_db_per_m * 1000.0
    return alpha_db_per_km


def compute_absorption_correction(
    frequency_hz: float,
    R: float,
    temperature_k: float = 293.15,  # 20 C
    rel_humidity: float = 0.60,  # 60 %
    pressure_kpa: float = 101.325,  # standard pressure
) -> float:
    """
    Return the total dB loss over distance R due to atmospheric absorption.

    Behavior:
      - Computes alpha via ISO 9613-1 at a single frequency.
      - Returns D_atm(R, alpha) style loss (using the project's D_atm).
    """
    # 1) Compute vapor and relaxation terms
    p_sat = saturation_pressure(temperature_k)
    h = molar_concentration_water_vapour(rel_humidity, p_sat, pressure_kpa)
    f_ro = relaxation_frequency_oxygen(pressure_kpa, h)
    f_rn = relaxation_frequency_nitrogen(pressure_kpa, temperature_k, h)

    # 2) Attenuation coefficient (dB/m) -> dB/km
    alpha_db_per_m = attenuation_coefficient(
        pressure_kpa,
        temperature_k,
        REFERENCE_PRESSURE,
        REFERENCE_TEMPERATURE,
        f_rn,
        f_ro,
        frequency_hz,
    )
    alpha_db_per_km = alpha_db_per_m * 1000.0

    # 3) Compute distance loss via project's D_atm signature
    return D_atm(alpha_db_per_km, float(R))


# -----------------------------------------------------------
# Time-windowed LAeq/LCeq for src/att/foh dicts
# -----------------------------------------------------------

def compute_measurement_pairs_leq(
    measurement_aux_df: pd.DataFrame,
    *,
    src_dict: Dict[str, pd.DataFrame],
    att_dict: Dict[str, pd.DataFrame],
    foh_dict: Dict[str, pd.DataFrame],
    freqs: np.ndarray,
    src_key_col: str = "FOH_Suffix",
    att_key_col: str = "Att_Suffix",
    foh_key_col: str = "FOH_Suffix",
    time_col: str = "datetime",
    decimals: int | None = 1,
) -> pd.DataFrame:
    """
    For each row in `measurement_aux_df`, compute A/C-weighted equivalent levels
    over the attenuation window [t0_att, t1_att].

    Adds columns:
      - LwAeq_src: A-weighted equivalent *sound power* level (from src_dict)
      - LAeq_att : A-weighted equivalent *sound pressure* level at receiver
      - LCeq_att : C-weighted equivalent *sound pressure* level at receiver
      - LAeq_foh : A-weighted equivalent FOH SPL
      - LCeq_foh : C-weighted equivalent FOH SPL
    """
    results = {k: [] for k in ("LwAeq_src", "LAeq_att", "LCeq_att", "LAeq_foh", "LCeq_foh")}

    # 2) Iterate measurement rows
    for _, row in measurement_aux_df.iterrows():
        src_key = row[src_key_col]
        att_key = row[att_key_col]
        foh_key = row[foh_key_col]

        df_att = att_dict.get(att_key)
        df_src = src_dict.get(src_key)
        df_foh = foh_dict.get(foh_key)

        # 3) Validate attenuation data and time column
        if df_att is None or df_att.empty or time_col not in df_att.columns:
            for k in results:
                results[k].append(np.nan)
            continue

        t0_att = df_att[time_col].min()
        t1_att = df_att[time_col].max()

        # 4) Attenuation: compute weighted series and window
        df_att = df_att.copy()
        df_att["_L_A"] = compute_weighted_bands(df_att, freqs, "A", "octave")
        df_att["_L_C"] = compute_weighted_bands(df_att, freqs, "C", "octave")
        win_att = df_att.loc[(df_att[time_col] >= t0_att) & (df_att[time_col] <= t1_att)]
        LAeq_att = _leq(win_att["_L_A"].to_numpy()) if not win_att.empty else np.nan
        LCeq_att = _leq(win_att["_L_C"].to_numpy()) if not win_att.empty else np.nan

        # 5) FOH: optional
        if df_foh is not None and not df_foh.empty and time_col in df_foh.columns:
            df_foh = df_foh.copy()
            df_foh["_L_A"] = compute_weighted_bands(df_foh, freqs, "A", "octave")
            df_foh["_L_C"] = compute_weighted_bands(df_foh, freqs, "C", "octave")
            win_foh = df_foh.loc[(df_foh[time_col] >= t0_att) & (df_foh[time_col] <= t1_att)]
            LAeq_foh = _leq(win_foh["_L_A"].to_numpy()) if not win_foh.empty else np.nan
            LCeq_foh = _leq(win_foh["_L_C"].to_numpy()) if not win_foh.empty else np.nan
        else:
            LAeq_foh = np.nan
            LCeq_foh = np.nan

        # 6) Source: A-weighted sound power over [t0_att, t1_att]
        if df_src is not None and not df_src.empty and time_col in df_src.columns:
            df_src = df_src.copy()
            df_src["_Lw_A"] = compute_weighted_bands(df_src, freqs, "A", "octave")
            win_src = df_src.loc[(df_src[time_col] >= t0_att) & (df_src[time_col] <= t1_att)]
            LwAeq_src = _leq(win_src["_Lw_A"].to_numpy()) if not win_src.empty else np.nan
        else:
            LwAeq_src = np.nan

        # 7) Optional rounding
        if decimals is not None:
            LwAeq_src = np.round(LwAeq_src, decimals) if np.isfinite(LwAeq_src) else np.nan
            LAeq_att = np.round(LAeq_att, decimals) if np.isfinite(LAeq_att) else np.nan
            LCeq_att = np.round(LCeq_att, decimals) if np.isfinite(LCeq_att) else np.nan
            LAeq_foh = np.round(LAeq_foh, decimals) if np.isfinite(LAeq_foh) else np.nan
            LCeq_foh = np.round(LCeq_foh, decimals) if np.isfinite(LCeq_foh) else np.nan

        results["LwAeq_src"].append(LwAeq_src)
        results["LAeq_att"].append(LAeq_att)
        results["LCeq_att"].append(LCeq_att)
        results["LAeq_foh"].append(LAeq_foh)
        results["LCeq_foh"].append(LCeq_foh)

    # 8) Assemble output
    out = measurement_aux_df.copy()
    for k, v in results.items():
        out[k] = v
    return out


# -----------------------------------------------------------
# Inversion: estimate source band levels from FOH
# -----------------------------------------------------------

def estimate_source_from_foh(
    foh_df: pd.DataFrame,
    meta_row: pd.Series,
    freqs: Iterable[float],
    verbose: bool = False,
) -> pd.DataFrame:
    """
    Estimate source third-octave or octave band levels (Lw) from FOH Lp.

    Inputs:
      - foh_df: DataFrame with at least ['Date','Time','Timer', *band_cols*].
      - meta_row: one row from the measurement aux table with geometry and grounds.
        Required fields used here:
          * cart_src_x/y/z, cart_foh_x/y/z
          * Ground_src, Ground_att
          * avg_temp, avg_humid
      - freqs: iterable of band centers (Hz) present as string columns in foh_df.

    Returns a DataFrame with ['Date','Time','Timer', *band_cols*, 'datetime'] where
    band values are source levels Lw estimated via:
        Lw = Lp + D_div(s) + A_gr(...) + D_atm(alpha, s)
    """
    # 1) Basic column sets
    meta_cols = ["Date", "Time", "Timer"]
    band_cols = [str(f) for f in np.asarray(list(freqs), dtype=float)]

    # 2) Extract and validate FOH band matrix
    foh_bands = foh_df[band_cols].astype(float)

    # 3) Geometry vectors
    p_src = np.array([meta_row.cart_src_x, meta_row.cart_src_y, meta_row.cart_src_z], dtype=float)
    p_foh = np.array([meta_row.cart_foh_x, meta_row.cart_foh_y, meta_row.cart_foh_z], dtype=float)

    # 4) Distances and geometric divergence
    s = distance_3d(p_src, p_foh)
    Dgeo = D_div(s)

    # 5) Ground attenuation per band
    Aground = A_gr(
        bands=np.asarray(list(freqs), dtype=float),
        dp=float(s),
        hs=float(p_src[2]),
        hr=float(p_foh[2]),
        Gs=float(meta_row.Ground_src),
        Gr=float(meta_row.Ground_att),
    )

    # 6) Atmospheric absorption per band
    freqs_arr = np.asarray(list(freqs), dtype=float)
    alpha_band = compute_alpha_band(
        temp_C=float(meta_row.avg_temp),
        rh=float(meta_row.avg_humid),
        frequencies=freqs_arr,
        p_amb_kPa=REFERENCE_PRESSURE,
    )
    Datm_band = D_atm(alpha_band, float(s))

    # 7) Invert per band: Lw = Lp + Dgeo + Aground + Datm
    Lp = foh_bands.values  # shape (n, n_bands)
    Lw = Lp + (Dgeo + Aground) + Datm_band  # broadcast over rows

    # 8) Build output DataFrame with meta + bands
    lw_df = pd.DataFrame(Lw, index=foh_df.index, columns=band_cols)
    meta_df = foh_df[meta_cols].copy()
    result = pd.concat([meta_df, lw_df], axis=1)

    # 9) Timestamp convenience column
    result["datetime"] = pd.to_datetime(
        result["Date"] + " " + result["Time"], errors="coerce"
    )

    # 10) Optional short logging
    if verbose:
        print(f"[estimate_source_from_foh] s = {s:.1f} m; bands = {len(freqs_arr)}")

    return result