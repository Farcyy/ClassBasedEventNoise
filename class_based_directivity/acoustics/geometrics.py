# ===========================================================
# geometrics.py
# -----------------------------------------------------------
# Purpose
#   Lightweight geometric helpers for acoustic modeling:
#     (1) Euclidean distance between source and receiver (3D)
#     (2) Horizontal projection and full path length
#     (3) Mean path height above ground (flat ground)
#
# Public API
#   - distance_3d(p_src, p_rcv)
#   - ground_projection(p_src, p_rcv)
#   - mean_path_height(h_src, h_rcv)
# ===========================================================

from __future__ import annotations

import re
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from pyproj import Proj

# -----------------------------------------------------------
# Module-level regex for DMS parsing (ASCII only)
# -----------------------------------------------------------
# Accepts flexible separators: degree sign/quotes/primes or any non-digit.
# Examples matched: "52°31'12.3\"N", "52 31 12.3 N", "52-31-12.3N".
_DMS_RE = re.compile(r"^\s*(\d+)\D+(\d+)\D+([\d.]+)\D*([NSEW])\s*$")


# -----------------------------------------------------------
# Distance in 3D
# -----------------------------------------------------------

def distance_3d(p_src: np.ndarray, p_rcv: np.ndarray) -> float:
    """
    Return the Euclidean distance between source and receiver in 3D.

    Rules:
      - p_src and p_rcv must be array-like with 3 numeric components.
      - Inputs are cast to float; output is a Python float.
      - Raises ValueError on incompatible shapes.
    """
    # 1) Convert to arrays and validate shape
    a = np.asarray(p_src, dtype=float).reshape(-1)
    b = np.asarray(p_rcv, dtype=float).reshape(-1)
    if a.size != 3 or b.size != 3:
        raise ValueError("distance_3d expects 3D coordinates for p_src and p_rcv")

    # 2) Compute L2 norm of the difference
    return float(np.linalg.norm(a - b))

# -----------------------------------------------------------
# Ground-projected and full path length
# -----------------------------------------------------------

def ground_projection(p_src: np.ndarray, p_rcv: np.ndarray) -> Tuple[float, float]:
    """
    Return horizontal projection length (s_mp) and full 3D path length (s_m).

    Behavior:
      - s_mp is the XY-plane distance between p_src and p_rcv.
      - s_m is the 3D Euclidean distance (uses distance_3d).
    """
    # 1) Convert to arrays (float) and validate
    a = np.asarray(p_src, dtype=float).reshape(-1)
    b = np.asarray(p_rcv, dtype=float).reshape(-1)
    if a.size != 3 or b.size != 3:
        raise ValueError("ground_projection expects 3D coordinates for p_src and p_rcv")

    # 2) Compute horizontal distance in XY
    dx, dy = (b[:2] - a[:2])
    s_mp = float(np.hypot(dx, dy))

    # 3) Full 3D path length
    s_m = distance_3d(a, b)
    return s_mp, s_m


# -----------------------------------------------------------
# Mean path height (flat ground)
# -----------------------------------------------------------

def mean_path_height(h_src: float, h_rcv: float) -> float:
    """
    Return the mean path height above ground (flat-ground approximation).

    Rule:
      - Simple linear average of the end heights.
    """
    # 1) Cast and average
    return 0.5 * (float(h_src) + float(h_rcv))


# -----------------------------------------------------------
# Local Cartesian -> spherical
# -----------------------------------------------------------
def cartesian_to_spherical(all_data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert (SPL, X, Y, Z) rows to (SPL, phi, theta) in degrees.

    Inputs
      - all_data: array of shape (N, 4); columns are (spl_dB, x_m, y_m, z_m).

    Outputs
      - spl_vals : (N,) SPL values in dB (unchanged).
      - az_vals  : (N,) azimuth phi in degrees, range [0, 360).
      - inc_vals : (N,) polar inclination theta in degrees, range [0, 180].
    """
    # 1) Split columns
    spl_vals = all_data[:, 0]
    x = all_data[:, 1]
    y = all_data[:, 2]
    z = all_data[:, 3]

    # 2) Radius per point
    r = np.sqrt(x**2 + y**2 + z**2)

    # 3) Azimuth phi in [0, 360)
    az = np.degrees(np.arctan2(y, x))  # (-180, 180]
    az_vals = (az + 360.0) % 360.0

    # 4) Polar inclination theta in [0, 180]
    inc_vals = np.degrees(np.arccos(z / r))

    return spl_vals, az_vals, inc_vals
