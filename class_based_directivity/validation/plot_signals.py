# ===========================================================
# plot_signals.py
# -----------------------------------------------------------
# Purpose
#   Clean, notebook-friendly plotting utilities for:
#     (1) Time-series SPL around far-field windows (A + C overlays)
#     (2) Normalized octave spectra per location with A-norm traces
#         plus an added C-norm mean overlay
#
# Accessors to call from notebooks
#   - plot_spl_from_dicts(measurement_aux_df, foh_data, att_data, freqs)
#   - plot_normalized_octave_spectra(measurement_aux_df, src_dict, freqs, smoothing_window=1)
# ===========================================================

from __future__ import annotations

import numpy as np
import pandas as pd
import math
import typing
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker

# Project utility (assumed available in your codebase)
from class_based_directivity.acoustics.levels import compute_weighted_bands

# -----------------------------------------------------------
# Time-series SPL around far-field window (A + C)
# -----------------------------------------------------------
def plot_spl_vs_time(
    measurement_aux_df: pd.DataFrame,
    foh_data: dict,
    att_data: dict,
    freqs: np.ndarray = np.array([
        31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0,
        315.0, 400.0, 500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0,
        2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0
    ])
) -> None:
    """
    Plot A-weighted SPL time series for each FOH/attenuation pair and add C-weighted overlays.

    Rules and behavior:
      - A-weighted curves are computed exactly as before (unchanged).
      - C-weighted curves are added as additional lines in the same axes.
      - Time window is set to +/- 1 minute around the far-field (attenuation) window.

    Parameters
      measurement_aux_df : DataFrame with columns:
          'FOH_Suffix', 'Att_Suffix', and optional 'Location'
      foh_data           : dict mapping FOH_Suffix -> DataFrame with band columns and 'datetime'
      att_data           : dict mapping Att_Suffix -> DataFrame with band columns and 'datetime'
      freqs              : array of center frequencies used by compute_weighted_bands

    Returns
      None (plots are shown)
    """
    # 1) Iterate over each measurement pair
    for _, row in measurement_aux_df.iterrows():
        foh_key = row["FOH_Suffix"]
        att_key = row["Att_Suffix"]
        df_foh = foh_data[foh_key]
        df_att = att_data[att_key]

        # 2) Compute A-weighted SPL (original behavior)
        df_foh_plot = df_foh.copy()
        df_att_plot = df_att.copy()
        df_foh_plot["L_A"] = compute_weighted_bands(df_foh_plot, freqs, "A", "octave")
        df_att_plot["L_A"] = compute_weighted_bands(df_att_plot, freqs, "A", "octave")

        # 3) Compute C-weighted SPL (added overlay)
        df_foh_plot["L_C"] = compute_weighted_bands(df_foh_plot, freqs, "C", "octave")
        df_att_plot["L_C"] = compute_weighted_bands(df_att_plot, freqs, "C", "octave")

        # 4) Print simple diagnostics for A-weighted ranges
        print(f"{att_key} Source L_A range: {df_foh_plot['L_A'].min():.1f}-{df_foh_plot['L_A'].max():.1f} dB(A)")
        print(f"{att_key} Attenuation L_A range: {df_att_plot['L_A'].min():.1f}-{df_att_plot['L_A'].max():.1f} dB(A)")

        # 5) Build time window around far-field series
        t0, t1 = df_att_plot["datetime"].min(), df_att_plot["datetime"].max()
        start = t0 - pd.Timedelta(minutes=1)
        end = t1 + pd.Timedelta(minutes=1)
        df_foh_win = df_foh_plot[(df_foh_plot["datetime"] >= start) & (df_foh_plot["datetime"] <= end)]

        # 6) Plot A-weighted base series (original lines)
        fig, ax = plt.subplots(figsize=(18, 10))
        ax.plot(df_foh_win["datetime"], df_foh_win["L_A"], label="Source")
        ax.plot(df_att_plot["datetime"], df_att_plot["L_A"], label="Attenuation around Source")

        # 7) Plot C-weighted overlays (added lines)
        ax.plot(df_foh_win["datetime"], df_foh_win["L_C"], linestyle="--", linewidth=1.5, label="Source (C)")
        ax.plot(df_att_plot["datetime"], df_att_plot["L_C"], linestyle="--", linewidth=1.5, label="Attenuation around Source (C)")

        # 8) Axes formatting (unchanged for A-series)
        title_loc = row.get("Location", "")
        ax.set_title(f"A-weighted SPL: {att_key} @ {title_loc}")
        ax.set_xlabel("Time")
        ax.set_ylabel("SPL (dB(A))")
        ax.set_xlim(start, end)
        ax.xaxis.set_major_locator(mdates.SecondLocator(bysecond=range(0, 60, 10)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
        plt.xticks(rotation=75)
        ax.legend()
        plt.tight_layout()
        plt.show()

# -----------------------------------------------------------
# Source Spectrum
# -----------------------------------------------------------

def plot_normalized_octave_spectra(
    measurement_aux_df: pd.DataFrame,
    src_dict: dict[str, pd.DataFrame],
    freqs: np.ndarray,
    reference_table: typing.Union[str, pd.DataFrame],
    smoothing_window: int = 1
) -> None:
    """
    Plot A-normalized OCTAVE spectra:
      1) Measured data -> mean curve with +/- 1 SD shading.
      2) Reference spectra -> third-octave from f_oct3_Hz column, converted to
         requested octave bands, A-normalized, overlaid as dashed lines.

    Parameters
      measurement_aux_df : DataFrame with ['Loc ID','FOH_Suffix'].
      src_dict           : dict mapping FOH_Suffix -> DataFrame (band columns).
      freqs              : array of octave band centers (e.g. 63..8000).
      reference_table    : CSV path or DataFrame with structure:
                             'f_oct3_Hz' + one column per spectrum.
      smoothing_window   : centered moving-average window for measurements.

    Returns
      None (renders a single plot).
    """
    import math, typing, numpy as np, pandas as pd
    import matplotlib.pyplot as plt, matplotlib.ticker as mticker

    py_freqs = np.asarray(freqs, dtype=float)

    # ---------- helpers ----------
    def _ensure_numeric_cols(df: pd.DataFrame) -> pd.DataFrame:
        col_map = {}
        for c in df.columns:
            try:
                col_map[c] = float(c)
            except Exception:
                pass
        return df.rename(columns=col_map)

    def _leq(arr: np.ndarray) -> float:
        arr = np.asarray(arr, dtype=float)
        if arr.size == 0 or np.all(np.isnan(arr)):
            return np.nan
        lin = 10.0 ** (arr / 10.0)
        m = np.nanmean(lin)
        return 10.0 * np.log10(m) if m > 0 else np.nan

    def _third_to_octave(third_freqs, third_levels, octave_centers):
        """Energetic sum from third-oct to octave bands."""
        out = np.full(len(octave_centers), np.nan)
        for i, f_oct in enumerate(octave_centers):
            lo, hi = f_oct / math.sqrt(2), f_oct * math.sqrt(2)
            mask = (third_freqs >= lo) & (third_freqs <= hi)
            if not np.any(mask):
                continue
            levels_db = third_levels[mask]
            lin_sum = np.nansum(10.0 ** (levels_db / 10.0))
            out[i] = 10.0 * np.log10(lin_sum) if lin_sum > 0 else np.nan
        return out

    # ---------- measured spectra ----------
    per_loc_normA = []
    for loc in measurement_aux_df["Loc ID"].dropna().unique():
        suffixes = (
            measurement_aux_df.loc[measurement_aux_df["Loc ID"] == loc, "FOH_Suffix"]
            .dropna()
            .unique()
        )
        if len(suffixes) == 0:
            continue

        df_all = pd.concat([src_dict[s] for s in suffixes if s in src_dict], ignore_index=True)
        df_all = _ensure_numeric_cols(df_all)
        avail_cols = [c for c in df_all.columns if isinstance(c,(int,float))]
        band_cols = [min(avail_cols, key=lambda x: abs(float(x)-f)) for f in py_freqs]
        band_leqs = np.array([_leq(df_all[col].values) for col in band_cols])

        rec = {str(f): band_leqs[i] for i,f in enumerate(py_freqs)}
        df_one = pd.DataFrame([rec])
        LA_sum = compute_weighted_bands(df_one, py_freqs, weight="A", band_type="octave").iat[0]
        norm_A = band_leqs - LA_sum
        if smoothing_window>1:
            norm_A = pd.Series(norm_A).rolling(smoothing_window,center=True,min_periods=1).mean().to_numpy()
        per_loc_normA.append(norm_A)

    mat_A = np.vstack(per_loc_normA)
    mean_A, std_A = np.nanmean(mat_A,axis=0), np.nanstd(mat_A,axis=0)

    fig, ax = plt.subplots(figsize=(12,6))
    ax.fill_between(py_freqs, mean_A-std_A, mean_A+std_A, alpha=0.25, label="SD (All Measurements)")
    ax.semilogx(py_freqs, mean_A, linewidth=3.0, label=r" Average (All Measurements)")

    # ---------- reference spectra ----------
    ref_df = pd.read_csv(reference_table) if isinstance(reference_table,str) else reference_table.copy()
    ref_df["f_oct3_Hz"] = pd.to_numeric(ref_df["f_oct3_Hz"], errors="coerce")
    third_freqs = ref_df["f_oct3_Hz"].to_numpy(dtype=float)

    for col in ref_df.columns:
        if col == "f_oct3_Hz": 
            continue
        third_levels = pd.to_numeric(ref_df[col], errors="coerce").to_numpy(dtype=float)
        ref_oct = _third_to_octave(third_freqs, third_levels, py_freqs)
        rec_ref = {str(f): ref_oct[i] for i,f in enumerate(py_freqs)}
        df_ref = pd.DataFrame([rec_ref])
        LA_ref = compute_weighted_bands(df_ref, py_freqs, weight="A", band_type="octave").iat[0]
        ref_norm = ref_oct - LA_ref
        ax.semilogx(py_freqs, ref_norm, "--", linewidth=2.0, label=col)

    # ---------- formatting ----------
    ax.set_xscale("log")
    ax.set_xticks(py_freqs)
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.grid(True, which="major", axis="x", linestyle="--", linewidth=0.8, alpha=0.7)

    ax.set_xlabel("Octave Bands")
    ax.set_ylabel("$L_{W,A}$ normiert (dB)")
    ax.legend(loc="upper right", ncol=2)
    plt.tight_layout()
    plt.show()