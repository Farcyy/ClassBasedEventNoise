# ===========================================================
# plot_directivity.py
# -----------------------------------------------------------
# Purpose
#   Plot and export directivity visualizations from SPL meshes:
#     (1) Polar slices: horizontal and vertical per octave band
#     (2) 3D "balloon" mesh deformation at a selected frequency
#     (3) CSV export of plane directivity (per-octave attenuation)
#
# Public API
#   - plot_mesh_directivity(mesh_spl_data, dphi_fine=1.0, dtheta_fine=1.0, cap_db=30.0,
#                           class_code=None, class_labels=None)
#   - plot_mesh_balloon(X, Y, Z, spl_grid, freq_to_plot, R=50.0, elev=30.0, azim=45.0)
#   - save_directivity_csv_plane(mesh_data, plane='horizontal', angle_step=10.0,
#                                R=50.0, filename='directivity.csv')
# ===========================================================

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


# -----------------------------------------------------------
# Polar slices: horizontal and vertical
# -----------------------------------------------------------

def plot_mesh_directivity(
    mesh_spl_data: dict[float, np.ndarray],
    dphi_fine: float = 1.0,
    dtheta_fine: float = 1.0,
    cap_db: float = 30.0,
    class_code: str | None = None,
    class_labels: dict[str, str] | None = None,
):
    """
    Plot polar directivity slices for each octave-band SPL mesh.

    Parameters
      - mesh_spl_data: mapping {frequency_hz -> 2D SPL grid (n_theta, n_phi)}.
      - dphi_fine: azimuth grid spacing in degrees used when constructing 
        reference angles for validation and plotting.
      - dtheta_fine: elevation grid spacing in degrees used when constructing 
        reference angles for validation and plotting.
      - cap_db: dynamic range cap for relative SPL (0 to cap_db shown outward).
      - class_code: optional class identifier to display as figure title.
      - class_labels: optional mapping {class_code -> display label}.

    Behavior (unchanged):
      - Horizontal slice taken at theta = 90 deg (equatorial plane).
      - Vertical slices taken at phi = 0 deg (front) and 180 deg (back).
      - Relative SPL is computed as SPL - max(SPL) per frequency and clipped
        to [-cap_db, 0]. A radial offset of +cap_db is applied for plotting.
    """

    # 1) Resolve optional class label for the suptitle
    class_display = class_labels.get(class_code, class_code) if class_code and class_labels else class_code

    # 2) Reconstruct angular grids for validation and theta/phi indexing
    phi_fine_deg = np.arange(0.0, 360.0, dphi_fine)
    theta_fine_deg = np.arange(0.0, 180.0 + dtheta_fine, dtheta_fine)
    phi_fine_rad = np.radians(phi_fine_deg)

    # 3) Frequency order and color normalization
    freqs = sorted(mesh_spl_data.keys())
    cmap = plt.get_cmap("nipy_spectral")
    norm = LogNorm(vmin=freqs[0], vmax=freqs[-1])

    # 4) Create polar subplots (left = horizontal, right = vertical)
    fig, (ax_h, ax_v) = plt.subplots(ncols=2, figsize=(12, 8), subplot_kw={"projection": "polar"})

    # 5) Configure polar axes (consistent radial scaling and grid)
    for ax in (ax_h, ax_v):
        ax.set_theta_direction(-1)
        ax.set_rlim(0, cap_db)
        ticks = np.arange(0, cap_db + 1e-6, 6.0)
        ax.set_rticks(ticks)
        ax.set_yticklabels([f"{int(t - cap_db)}" for t in ticks], fontsize=10)
        ax.grid(True, linestyle="--", linewidth=0.5)

    ax_h.set_theta_zero_location("N")  # horizontal slice
    ax_v.set_theta_zero_location("E")  # vertical slices

    # 6) Plot one curve per frequency on both subplots
    for freq in freqs:
        spl = mesh_spl_data[freq]
        if spl.shape != (theta_fine_deg.size, phi_fine_deg.size):
            raise ValueError(
                f"SPL grid for {freq} Hz has shape {spl.shape}, "
                f"expected ({theta_fine_deg.size}, {phi_fine_deg.size})."
            )

        # 6a) Relative SPL (reference is per-frequency global maximum)
        rel = np.clip(spl - np.nanmax(spl), -cap_db, 0.0)
        color = cmap(norm(freq))

        # 6b) Horizontal slice at theta = 90 deg
        i_t90 = int(np.argmin(np.abs(theta_fine_deg - 90.0)))
        ax_h.plot(
            phi_fine_rad,
            rel[i_t90, :] + cap_db,
            color=color,
            label=f"{int(freq)} Hz",
            linewidth=2.0,
        )

        # 6c) Vertical slices at phi = 0 deg (front) and 180 deg (back)
        i_p0 = int(np.argmin(np.abs(phi_fine_deg - 0.0)))
        i_p180 = int(np.argmin(np.abs(phi_fine_deg - 180.0)))

        rf = rel[:, i_p0] + cap_db
        rb = rel[:, i_p180] + cap_db

        # Angle transforms to align vertical profiles with polar axis
        ang_front = np.radians((theta_fine_deg - 90.0) % 360.0)
        ang_back = np.radians(((360.0 - theta_fine_deg) - 90.0) % 360.0)

        ax_v.plot(ang_front, rf, color=color, linewidth=2.0)
        ax_v.plot(ang_back, rb, color=color, linewidth=2.0)

    # 7) Titles and legend layout (legend above both plots, optional suptitle)
    #    The commented fig.text calls below were present in the original code
    #    and intentionally remain commented to preserve output equivalence.
    # fig.text((bbox_h.x0 + bbox_h.x1) * 0.45, title_y, "Horizontal Directivity",
    #          ha="center", va="bottom", fontsize=12)
    # fig.text((bbox_v.x0 + bbox_v.x1) * 0.50, title_y, "Vertical Directivity",
    #          ha="center", va="bottom", fontsize=12)

    # Align legend area and suptitle similar to the original script
    handles, labels = ax_h.get_legend_handles_labels()
    fig.subplots_adjust(top=0.83)
    if class_display:
        fig.suptitle(class_display, fontsize=20, y=0.75)

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=max(1, len(handles) // 2),
        fontsize=10,
        handlelength=2.5,
        frameon=True,
    )

    # 8) Tighten layout but keep headroom for legend/suptitle
    plt.tight_layout(rect=[0, 0, 1, 0.80])
    plt.show()
    return fig, (ax_h, ax_v)


# -----------------------------------------------------------
# 3D balloon plot of directivity
# -----------------------------------------------------------

def plot_mesh_balloon(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    spl_grid: np.ndarray,
    freq_to_plot: float,
    R: float = 50.0,
    elev: float = 30.0,
    azim: float = 45.0,
):
    """
    Plot a 3D deformed sphere ("balloon") where radius encodes relative SPL.

    Parameters
      - X, Y, Z: 2D arrays (n_theta, n_phi) of Cartesian coordinates on a
        reference sphere of radius R.
      - spl_grid: 2D array (n_theta, n_phi) of SPL values aligned to X/Y/Z.
      - freq_to_plot: frequency label (Hz) annotated above the plot.
      - R: reference sphere radius. A wireframe of radius R is shown.
      - elev, azim: view angles for the 3D projection.

    Behavior (unchanged):
      - Relative SPL is SPL - max(SPL) clipped to [-30, 0] dB, mapped to a
        radial deformation via 10^(rel/20).
      - Colors show the same relative SPL using the "jet" colormap.
    """

    # 1) Basic shape validation
    if spl_grid.shape != X.shape or Y.shape != X.shape or Z.shape != X.shape:
        raise ValueError("X, Y, Z and spl_grid must all have the same shape.")

    # 2) Relative SPL and capping
    spl_max = np.nanmax(spl_grid)
    rel_spl = spl_grid - spl_max
    rel_spl_capped = np.clip(rel_spl, -30.0, 0.0)

    # 3) Convert to radial deformation factor
    factor = 10.0 ** (rel_spl_capped / 20.0)
    Xb = X * factor
    Yb = Y * factor
    Zb = Z * factor

    # 4) Face colors from relative SPL
    cmap = plt.get_cmap("jet")
    norm = plt.Normalize(vmin=-30.0, vmax=0.0)
    facecolors = cmap(norm(rel_spl_capped))

    # 5) Plot deformed surface and reference wireframe
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(projection="3d")

    ax.plot_surface(
        Xb,
        Yb,
        Zb,
        facecolors=facecolors,
        rcount=Xb.shape[0],
        ccount=Xb.shape[1],
        antialiased=True,
        linewidth=0,
        shade=False,
    )

    # Reference sphere wireframe
    u = np.linspace(0, 2 * np.pi, 60)
    v = np.linspace(0, np.pi, 40)
    u_mesh, v_mesh = np.meshgrid(u, v)
    Xw = R * np.cos(u_mesh) * np.sin(v_mesh)
    Yw = R * np.sin(u_mesh) * np.sin(v_mesh)
    Zw = R * np.cos(v_mesh)
    ax.plot_wireframe(Xw, Yw, Zw, color="gray", alpha=0.3, linewidth=0.5)

    # Annotate frequency
    ax.text(0, 0, R * 1.2, f"{int(freq_to_plot)} Hz", color="black", ha="center", va="bottom", fontsize=12, weight="bold")

    # 6) Axes cosmetics and aspect
    ax.set_axis_off()
    ax.set_xlim(-R, R)
    ax.set_ylim(-R, R)
    ax.set_zlim(-R, R)
    try:
        ax.set_box_aspect((1, 1, 1))
    except AttributeError:
        pass

    # 7) Colorbar for relative SPL (label kept as in original)
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array(rel_spl_capped)
    cbar = fig.colorbar(mappable, ax=ax, shrink=0.6, pad=0.1)
    cbar.set_label("SPL Attenuation (dB)\n(0 = peak, −30 = cap)")

    ax.view_init(elev=elev, azim=azim)
    plt.tight_layout()
    plt.show()

    return fig, ax