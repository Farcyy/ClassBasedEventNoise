# ===========================================================
# directivity.py
# -----------------------------------------------------------
# Purpose
#   Far-field directivity preprocessing utilities to build gridded
#   phi/theta directivity spheres from stacked SPL text files and to
#   interpolate meshes for visualization.
#
# Public API
#   - read_spl_map(filepath)
#   - cartesian_to_spherical(all_data)
#   - assign_bins(az_vals, inc_vals, dphi, dtheta)
#   - compute_patch_means(spl_vals, phi_idx, theta_idx, Nphi, Ntheta)
#   - compute_absorption_correction(frequency_hz, R, temperature_k, rel_humidity, pressure_kpa)
#   - compute_SPL_Sphere_band(base_dir, frequency, R, tol, dphi, dtheta)
#   - build_band_records(spl_maps_dir, pred_freqs, R, tol, dphi, dtheta)
#   - make_directivity_mesh(df, freq_to_plot, R, dphi_fine, dtheta_fine, method, spline_s, spline_eps)
#   - build_meshes(df, R, dphi_fine, dtheta_fine, spline_s)
#   - export_directivity_plane(mesh_data, out_dir, angle_step, plane='both', R)
# ===========================================================

from __future__ import annotations

import os
import glob
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import griddata, SmoothSphereBivariateSpline

# Import absorption correction from level_utils as a private alias
from .levels import compute_absorption_correction as _abs_corr
from .geometrics import cartesian_to_spherical

# -----------------------------------------------------------
# File reader: SplStatistics -> numpy array
# -----------------------------------------------------------
def read_spl_map(filepath: str) -> np.ndarray:
    """
    Parse an SplStatistics text file and extract raw SPL/X/Y/Z rows.

    Behavior
      - Scans for a line starting with "[Raw Data]".
      - From the first subsequent line whose first token parses as a float,
        reads every following line's first four floats: SPL(dB), X(m), Y(m), Z(m).

    Returns
      - np.ndarray of shape (N, 4) with columns [spl_dB, x_m, y_m, z_m].

    Raises
      - ValueError if the required block or numeric data cannot be found.
    """
    # 1) Load file into memory
    with open(filepath, "r") as f:
        lines = f.readlines()

    # 2) Locate "[Raw Data]" marker
    raw_idx = next((i for i, L in enumerate(lines) if L.strip().startswith("[Raw Data]")), None)
    if raw_idx is None:
        raise ValueError(f"'[Raw Data]' not found in {filepath!r}")

    # 3) Find the first numeric line after the marker
    data_start = None
    for i in range(raw_idx + 1, len(lines)):
        parts = lines[i].strip().split()
        if not parts:
            continue
        try:
            float(parts[0])
            data_start = i
            break
        except ValueError:
            continue
    if data_start is None:
        raise ValueError(f"No numeric data found after '[Raw Data]' in {filepath!r}")

    # 4) Read first four floats on each subsequent line
    parsed = []
    for L in lines[data_start:]:
        parts = L.strip().split()
        if len(parts) < 4:
            continue
        try:
            vals = list(map(float, parts[:4]))
        except ValueError:
            # 5) Skip lines with non-float entries
            continue
        parsed.append(vals)

    if not parsed:
        raise ValueError(f"No valid SPL/X/Y/Z lines found in {filepath!r}")

    return np.array(parsed)  # shape (N, 4)


# -----------------------------------------------------------
# Load and grid one class worth of SPL maps
# -----------------------------------------------------------
def build_band_records(spl_maps_dir: str,
                       pred_freqs: np.ndarray,
                       R: float,
                       tol: float,
                       dphi: float,
                       dtheta: float) -> pd.DataFrame:
    """
    Read stacked SplStatistics files and aggregate per-patch means.

    Steps:
      1) For each target frequency, assemble the SPL sphere using the library
         function (distance shell filter, spherical conversion, absorption fix).
      2) Walk through patches (theta, phi) and record their mean SPL.
      3) Concatenate into a tidy DataFrame.

    Returns
      DataFrame with columns: frequency_Hz, phi_deg, theta_deg, mean_SPL_dB.
      May be empty if no files exist for all target frequencies.
    """
    # 1) Iterate over requested octave bands
    rows = []
    for freq in pred_freqs:
        try:
            phi_c, theta_c, SPLsphere = compute_SPL_Sphere_band(
                base_dir=spl_maps_dir,
                frequency=freq,
                R=R,
                tol=tol,
                dphi=dphi,
                dtheta=dtheta,
            )
        except FileNotFoundError:
            print(f"  - Missing data at {int(freq)} Hz, skipping frequency.")
            continue

        # 2) Collect per-patch means
        nt, np_ = SPLsphere.shape
        for j in range(nt):
            for i in range(np_):
                rows.append(
                    {
                        "frequency_Hz": float(freq),
                        "phi_deg": float(phi_c[i]),
                        "theta_deg": float(theta_c[j]),
                        "mean_SPL_dB": float(SPLsphere[j, i]),
                    }
                )

    # 3) Emit DataFrame
    return pd.DataFrame.from_records(rows)


# -----------------------------------------------------------
# Interpolate meshes (spline with linear fallback)
# -----------------------------------------------------------
def build_meshes(df: pd.DataFrame,
                 R: float,
                 dphi_fine: float,
                 dtheta_fine: float,
                 spline_s: float) -> Tuple[Dict[float, dict], Dict[float, np.ndarray]]:
    """
    Create per-frequency meshes for plotting and CSV export.

    Steps:
      1) Iterate unique frequencies in df.
      2) Try "spline" interpolation first; on failure, fall back to "linear".
      3) Store both Cartesian grids (X,Y,Z) and SPL grid.

    Returns
      mesh_data: {freq: {"X": X, "Y": Y, "Z": Z, "spl": spl_grid}}
      mesh_spl_data: {freq: spl_grid} for polar plotting convenience.
    """
    mesh_data: Dict[float, dict] = {}
    mesh_spl_data: Dict[float, np.ndarray] = {}

    if df.empty:
        return mesh_data, mesh_spl_data

    freqs = sorted(df["frequency_Hz"].unique())
    print(f"  - Frequencies to mesh: {', '.join(str(int(f)) for f in freqs)}")

    for freq in freqs:
        # 1) Try spline
        try:
            X, Y, Z, spl = make_directivity_mesh(
                df=df,
                freq_to_plot=freq,
                R=R,
                dphi_fine=dphi_fine,
                dtheta_fine=dtheta_fine,
                method="spline",
                spline_s=spline_s,
            )
            print(f"    OK: {int(freq)} Hz via spline")
        except ValueError as e:
            print(f"    Warn: {int(freq)} Hz spline failed ({e}), trying linear...")
            # 2) Fallback to linear
            try:
                X, Y, Z, spl = make_directivity_mesh(
                    df=df,
                    freq_to_plot=freq,
                    R=R,
                    dphi_fine=dphi_fine,
                    dtheta_fine=dtheta_fine,
                    method="linear",
                )
                print(f"    OK: {int(freq)} Hz via linear")
            except ValueError as e2:
                print(f"    Fail: {int(freq)} Hz linear failed ({e2}), skipping.")
                continue

        mesh_data[freq] = {"X": X, "Y": Y, "Z": Z, "spl": spl}
        mesh_spl_data[freq] = spl

    return mesh_data, mesh_spl_data


# -----------------------------------------------------------
# Bin assignment on a uniform angular grid
# -----------------------------------------------------------
def assign_bins(
    az_vals: np.ndarray,
    inc_vals: np.ndarray,
    dphi: float = 10.0,
    dtheta: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Assign (phi, theta) samples to a uniform dphi x dtheta angular grid.

    Returns
      - phi_idx, theta_idx : integer bin indices per sample.
      - phi_centers, theta_centers : 1D arrays of bin centers in degrees.

    Notes
      - Values exactly on the upper edge may digitize to an extra bin;
        indices are clipped back into range (may bias edge bins slightly).
    """
    # 1) Build bin edges/centers
    phi_edges = np.arange(0.0, 360.0 + dphi, dphi)
    theta_edges = np.arange(0.0, 180.0 + dtheta, dtheta)
    phi_centers = (phi_edges[:-1] + phi_edges[1:]) / 2.0
    theta_centers = (theta_edges[:-1] + theta_edges[1:]) / 2.0

    Nphi = len(phi_centers)
    Ntheta = len(theta_centers)

    # 2) Digitize to bin indices
    phi_idx = np.digitize(az_vals, bins=phi_edges) - 1
    theta_idx = np.digitize(inc_vals, bins=theta_edges) - 1

    # 3) Clip to valid range (see note above)
    phi_idx = np.clip(phi_idx, 0, Nphi - 1)
    theta_idx = np.clip(theta_idx, 0, Ntheta - 1)

    return phi_idx, theta_idx, phi_centers, theta_centers


# -----------------------------------------------------------
# Patch means over the angular grid
# -----------------------------------------------------------
def compute_patch_means(
    spl_vals: np.ndarray,
    phi_idx: np.ndarray,
    theta_idx: np.ndarray,
    Nphi: int,
    Ntheta: int,
) -> np.ndarray:
    """
    Compute mean SPL in each (theta, phi) patch of the grid.

    Returns
      - 2D array of shape (Ntheta, Nphi) with NaN for empty bins.

    Warning
      - Bins with few samples may yield unstable means (original behavior retained).
    """
    # 1) Initialize with NaN
    SPLsphere = np.full((Ntheta, Nphi), np.nan, dtype=float)

    # 2) Iterate patches and average available samples
    for j in range(Ntheta):
        for i in range(Nphi):
            mask = (theta_idx == j) & (phi_idx == i)
            if np.any(mask):
                SPLsphere[j, i] = np.mean(spl_vals[mask])
    return SPLsphere


# -----------------------------------------------------------
# Atmospheric absorption loss over distance R (delegates to level_utils)
# -----------------------------------------------------------
def compute_absorption_correction(
    frequency_hz: float,
    R: float,
    temperature_k: float = 293.15,  # 20 C
    rel_humidity: float = 0.60,     # pass-through; callers may provide 60 for 60 %
    pressure_kpa: float = 101.325,  # standard pressure
) -> float:
    """
    Thin wrapper around level_utils.compute_absorption_correction to ensure
    identical numeric behavior while centralizing the ISO 9613-1 logic.

    Notes
      - Keeps the same signature and defaults as before.
      - Passes rel_humidity through unchanged to preserve historical calls
        (e.g., rel_humidity=60 meaning 60%).
    """
    return _abs_corr(
        frequency_hz=frequency_hz,
        R=float(R),
        temperature_k=temperature_k,
        rel_humidity=rel_humidity,
        pressure_kpa=pressure_kpa,
    )


# -----------------------------------------------------------
# Build one-band directivity sphere from text files
# -----------------------------------------------------------
def compute_SPL_Sphere_band(
    base_dir: str,
    frequency: float,
    R: float = 50.0,
    tol: float = 0.5,
    dphi: float = 10.0,
    dtheta: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Assemble a gridded SPL sphere for a single frequency band.

    Steps
      1) Glob for files matching "*_*SplStatistics_{ceil(freq)}Hz.txt".
      2) Read and stack (spl, x, y, z) rows.
      3) Keep only samples with radius r in [R - tol, R + tol].
      4) Convert to spherical (phi, theta) and compute absorption loss at 20 C/60 % RH.
      5) Add the computed loss back to SPLs (to compensate measurement distance).
      6) Bin samples onto a dphi x dtheta grid and take per-patch means.

    Returns
      - phi_centers, theta_centers (degrees) and SPLsphere (2D array [Ntheta, Nphi]).

    Raises
      - FileNotFoundError when no inputs are found for the given frequency.
      - RuntimeError when no points lie on the requested radius shell.
    """
    # 1) File discovery by integer Hz in filename
    frequency = np.ceil(frequency).astype(int)
    pattern = os.path.join(base_dir, f"*_*SplStatistics_{frequency}Hz.txt")
    file_list = sorted(glob.glob(pattern))
    if not file_list:
        raise FileNotFoundError(f"No files for {frequency}Hz under {base_dir}")

    # 2) Read and stack all data
    all_data = []
    for fp in file_list:
        arr = read_spl_map(fp)  # (n_i, 4)
        all_data.append(arr)
    all_data = np.vstack(all_data)  # (N, 4)

    # 3) Keep points on the spherical shell r = R +- tol
    x, y, z = all_data[:, 1], all_data[:, 2], all_data[:, 3]
    r = np.sqrt(x**2 + y**2 + z**2)
    mask_shell = np.abs(r - R) <= tol
    shell = all_data[mask_shell]
    if shell.shape[0] == 0:
        raise RuntimeError(f"No points at r={R}±{tol} m for {frequency}Hz.")

    # 4) Convert to spherical coordinates
    spl_raw, az_vals, inc_vals = cartesian_to_spherical(shell)

    # 5) Atmospheric absorption loss (same constants as original)
    D_loss = compute_absorption_correction(
        frequency_hz=frequency,
        R=R,
        temperature_k=293.15,
        rel_humidity=60,      # kept as-is to preserve original behavior
        pressure_kpa=101.325,
    )
    spl_corrected = spl_raw + D_loss

    # 6) Grid assignment and patch means
    phi_idx, theta_idx, phi_centers, theta_centers = assign_bins(
        az_vals, inc_vals, dphi=dphi, dtheta=dtheta
    )
    Nphi, Ntheta = len(phi_centers), len(theta_centers)

    SPLsphere = compute_patch_means(spl_corrected, phi_idx, theta_idx, Nphi, Ntheta)

    return phi_centers, theta_centers, SPLsphere


# -----------------------------------------------------------
# Interpolated directivity mesh for plotting
# -----------------------------------------------------------
def make_directivity_mesh(
    df: pd.DataFrame,
    freq_to_plot: float,
    R: float = 50.0,
    dphi_fine: float = 1.0,
    dtheta_fine: float = 1.0,
    method: str = "linear",      # "linear"/"nearest" (griddata) or "spline"
    spline_s: float = 0.0,        # smoothing parameter for SmoothSphereBivariateSpline
    spline_eps: float = 1e-16,    # eps parameter for SmoothSphereBivariateSpline
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a (X, Y, Z, spl_grid) directivity mesh for a single frequency.

    Inputs
      - df: DataFrame with columns ["frequency_Hz", "phi_deg", "theta_deg", "mean_SPL_dB"].
      - freq_to_plot: Frequency (Hz) to select from df.
      - R: Sphere radius for Cartesian conversion.
      - dphi_fine, dtheta_fine: Fine-grid step in degrees.
      - method: "linear"/"nearest" use scipy.griddata; "spline" uses SmoothSphereBivariateSpline.
      - spline_s, spline_eps: Only used when method == "spline".

    Returns
      - X, Y, Z: 2D arrays (n_theta, n_phi) with Cartesian sphere coordinates.
      - spl_fine_grid: Interpolated SPL values on the fine grid.

    Notes
      - If "linear" leaves NaNs (outside convex hull), a nearest fill is applied
        to NaN locations only. This mirrors the original behavior.
      - For the spline method, if NaNs appear, pointwise evaluation is used to
        fill them at those locations.
    """
    # 1) Filter to the chosen frequency and drop NaNs
    df_f = df[(df["frequency_Hz"] == freq_to_plot) & (~df["mean_SPL_dB"].isna())].copy()
    if df_f.empty:
        raise ValueError(f"No valid SPL data at {freq_to_plot} Hz.")

    # 2) Extract (phi, theta, SPL)
    phi_pts_deg = df_f["phi_deg"].values
    theta_pts_deg = df_f["theta_deg"].values
    spl_pts = df_f["mean_SPL_dB"].values

    # 3) Degrees -> radians
    phi_pts_rad = np.radians(phi_pts_deg)
    theta_pts_rad = np.radians(theta_pts_deg)

    # 4) Build fine spherical grid (radians)
    phi_fine_deg = np.arange(0.0, 360.0, dphi_fine)
    theta_fine_deg = np.arange(0.0, 180.0 + dtheta_fine, dtheta_fine)
    phi_fine_rad = np.radians(phi_fine_deg)
    theta_fine_rad = np.radians(theta_fine_deg)

    # Meshgrid shape: (n_theta, n_phi)
    Theta_fine, Phi_fine = np.meshgrid(theta_fine_rad, phi_fine_rad, indexing="ij")

    # 5) Interpolate SPL onto the fine grid
    if method in ("linear", "nearest"):
        # 5a) griddata on (phi, theta) pairs
        pts_rad = np.column_stack((phi_pts_rad, theta_pts_rad))
        spl_fine = griddata(pts_rad, spl_pts, (Phi_fine, Theta_fine), method=method)

        # 5b) Fill convex-hull gaps with nearest
        mask_nan = np.isnan(spl_fine)
        if method == "linear" and np.any(mask_nan):
            spl_fine[mask_nan] = griddata(
                pts_rad,
                spl_pts,
                (Phi_fine[mask_nan], Theta_fine[mask_nan]),
                method="nearest",
            )
        spl_fine_grid = spl_fine

    elif method == "spline":
        # 5c) SmoothSphereBivariateSpline (theta, phi, values)
        split_spline = SmoothSphereBivariateSpline(
            theta_pts_rad, phi_pts_rad, spl_pts, w=None, s=spline_s, eps=spline_eps
        )
        spl_fine_grid = split_spline(theta_fine_rad, phi_fine_rad, grid=True)

        # 5d) If NaNs appear, fill using pointwise evaluation
        if np.isnan(spl_fine_grid).any():
            mask_nan = np.isnan(spl_fine_grid)
            theta_nan = Theta_fine[mask_nan]
            phi_nan = Phi_fine[mask_nan]
            spl_fine_grid[mask_nan] = split_spline.ev(theta_nan, phi_nan, dtheta=0, dphi=0)

    else:
        raise ValueError(
            f"Unknown interpolation method '{method}'. Choose 'linear', 'nearest', or 'spline'."
        )

    # 6) Spherical -> Cartesian for plotting
    #     x = R * sin(theta) * cos(phi)
    #     y = R * sin(theta) * sin(phi)
    #     z = R * cos(theta)
    X = R * np.sin(Theta_fine) * np.cos(Phi_fine)
    Y = R * np.sin(Theta_fine) * np.sin(Phi_fine)
    Z = R * np.cos(Theta_fine)

    return X, Y, Z, spl_fine_grid

# -----------------------------------------------------------
# CSV export: unified plane exporter (horizontal/vertical/both)
# -----------------------------------------------------------
def export_directivity_plane(
    mesh_data: Dict[float, dict],
    out_dir: str,
    angle_step: float = 10.0,
    plane: str = "both",   # "horizontal", "vertical", or "both"
    R: float = 50.0,
) -> Tuple[str | None, str | None]:
    """
    Export per-octave directivity CSVs for the requested plane(s).

    Parameters
      - mesh_data: {freq: {"X": X, "Y": Y, "Z": Z, "spl": spl}} aligned 2D arrays.
      - out_dir: directory to write CSVs into (created if missing).
      - angle_step: angle sampling step in degrees (0, step, ..., 350).
      - plane: "horizontal", "vertical", or "both" to export.
      - R: reference sphere radius for spherical conversions.

    Behavior (unchanged from previous implementation):
      - For each sampled angle, attenuation is SPL(angle) - SPL(main_axis)
        computed per frequency and rounded to 0.1 dB.
      - Horizontal plane varies phi at theta ~= 90 deg; main axis is
        (phi=0 deg, theta=90 deg).
      - Vertical plane varies theta at phi ~= 0 deg; target theta is
        (90 - angle) deg; main axis is again (phi=0 deg, theta=90 deg).

    Returns
      - (horizontal_csv_path, vertical_csv_path) with None for any plane not written.
    """
    os.makedirs(out_dir, exist_ok=True)

    def _build_plane_df(target_plane: str) -> pd.DataFrame:
        # 1) Frequency list and sampled angles
        freqs = sorted(mesh_data.keys())
        angles = np.arange(0, 360, angle_step)  # 0, step, ..., 350

        # 2) Precompute spherical coords and main-axis SPL per frequency
        sph = {}
        main = {}
        for f in freqs:
            X = mesh_data[f]["X"]
            Y = mesh_data[f]["Y"]
            Z = mesh_data[f]["Z"]
            S = mesh_data[f]["spl"]

            phi_arr = (np.degrees(np.arctan2(Y, X)) % 360)
            theta_arr = np.degrees(np.arccos(Z / R))
            sph[f] = (phi_arr, theta_arr, S)

            i_theta0 = np.argmin(np.abs(theta_arr[:, 0] - 90.0))
            phi_row0 = phi_arr[i_theta0, :]
            i_phi0 = np.argmin(np.abs(phi_row0 - 0.0))
            main[f] = S[i_theta0, i_phi0]

        # 3) Build rows
        rows = []
        for ang in angles:
            row = {"Angle": f"{int(ang)}°"}
            for f in freqs:
                phi_arr, theta_arr, S = sph[f]
                if target_plane == "horizontal":
                    i_theta = np.argmin(np.abs(theta_arr[:, 0] - 90.0))
                    phi_row = phi_arr[i_theta, :]
                    i_phi = np.argmin(np.abs(phi_row - ang))
                else:  # "vertical"
                    target_theta = (90.0 - ang) % 360
                    i_theta = np.argmin(np.abs(theta_arr[:, 0] - target_theta))
                    phi_row = phi_arr[i_theta, :]
                    i_phi = np.argmin(np.abs(phi_row - 0.0))

                att = S[i_theta, i_phi] - main[f]
                row[f"{int(f)} Hz /dB"] = round(att, 1)
            rows.append(row)

        return pd.DataFrame(rows)

    horiz_path: str | None = None
    vert_path: str | None = None

    if plane in ("horizontal", "both"):
        df_h = _build_plane_df("horizontal")
        horiz_path = os.path.join(out_dir, "horizontal.csv")
        df_h.to_csv(horiz_path, index=False)
        print(f"  - Wrote: {horiz_path}")

    if plane in ("vertical", "both"):
        df_v = _build_plane_df("vertical")
        vert_path = os.path.join(out_dir, "vertical.csv")
        df_v.to_csv(vert_path, index=False)
        print(f"  - Wrote: {vert_path}")

    return horiz_path, vert_path