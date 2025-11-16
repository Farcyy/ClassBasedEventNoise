# ===========================================================
# iso9613_2.py
# -----------------------------------------------------------
# Purpose
#   Minimal ISO 9613-2 helpers for environmental sound prediction:
#     (1) D_atm: atmospheric absorption loss [dB]
#     (2) D_div: spherical divergence (geometric spreading) [dB]
#     (3) A_gr : total ground attenuation per octave band [dB]

# Public API
#   - PRED_FREQS
#   - D_atm(distance_m, alpha_db_per_km=5.0)
#   - D_div(distance_m)
#   - A_gr(bands, dp, hs, hr, Gs, Gr, Gm=None)
# ===========================================================
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from numpy.typing import ArrayLike

# -----------------------------------------------------------
# Constants / configuration
# -----------------------------------------------------------
PRED_FREQS = np.array([63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0])
__all__ = [
    "PRED_FREQS",
    "D_atm",
    "D_div",
    "A_gr",
]

# -----------------------------------------------------------
# Atmospheric absorption
# -----------------------------------------------------------
def D_atm(distance_m: float, alpha_db_per_km: float = 5.0) -> float:
    """
    Atmospheric absorption loss in dB.

    Rules
      - Uses a constant absorption coefficient `alpha_db_per_km` [dB/1000 m].
      - Distance `distance_m` is the direct source-receiver path in meters.

    Behavior
      - Returns alpha_db_per_km * (distance_m / 1000).
      - Accepts scalar distance; callers needing arrays should `np.vectorize` or
        call with array-like and accept a NumPy array back (works naturally).
    """
    # 1) Convert to float/array for safe arithmetic
    d = np.asarray(distance_m, dtype=float)
    # 2) Scale by kilometers
    return alpha_db_per_km * (d / 1000.0)


# -----------------------------------------------------------
# Geometric divergence (spherical spreading)
# -----------------------------------------------------------
def D_div(distance_m: float) -> float:
    """
    Geometric divergence loss D_div = 20 * log10(distance_m) + 11  [dB].

    Rules
      - `distance_m` must be strictly positive; log10(0) is undefined.

    Behavior
      - Returns scalar if input is scalar; returns array if input is array-like.
    """
    # 1) Ensure array for robust checks and math
    d = np.asarray(distance_m, dtype=float)
    # 2) Guard against non-positive distances
    if np.any(d <= 0.0):
        raise ValueError("D_div: distance_m must be > 0 m.")
    # 3) Apply ISO 9613-2 divergence term
    return 20.0 * np.log10(d) + 11.0


# -----------------------------------------------------------
# Total ground attenuation A_gr
# -----------------------------------------------------------
def A_gr(
    bands: ArrayLike,
    dp: ArrayLike,
    hs: ArrayLike,
    hr: ArrayLike,
    Gs: ArrayLike,
    Gr: ArrayLike,
    Gm: Optional[ArrayLike] = None,
) -> np.ndarray:
    """
    Compute ISO 9613-2 total ground attenuation A_gr for octave bands.

    Parameters
      bands : sequence of midband frequencies (Hz). Supported: 63..8000 octaves.
      dp    : ground-projected source-receiver distance(s) [m]. Shape: (n_paths,)
      hs    : source height(s) above ground [m]. Shape: (n_paths,)
      hr    : receiver height(s) above ground [m]. Shape: (n_paths,)
      Gs    : ground factor(s) near source region [0..1]. Shape: (n_paths,)
      Gr    : ground factor(s) near receiver region [0..1]. Shape: (n_paths,)
      Gm    : optional ground factor(s) for middle region; defaults to (Gs+Gr)/2.

    Returns
      np.ndarray of shape (n_paths, n_bands). If n_paths == 1, returns (n_bands,).

    Notes
      - Implements the band-dependent source (As), receiver (Ar), and middle (Am)
        terms using the ISO 9613-2 prime functions and q factor.
      - Inputs are broadcast to the maximum path count.
    """
    # 1) Normalize inputs to 1-D float arrays
    f = np.atleast_1d(bands).astype(float)
    dp = np.atleast_1d(dp).astype(float).ravel()
    hs = np.atleast_1d(hs).astype(float).ravel()
    hr = np.atleast_1d(hr).astype(float).ravel()
    Gs = np.atleast_1d(Gs).astype(float).ravel()
    Gr = np.atleast_1d(Gr).astype(float).ravel()

    # 2) Middle ground factor (default average of source and receiver regions)
    if Gm is None:
        Gm_arr = 0.5 * (Gs + Gr)
    else:
        Gm_arr = np.atleast_1d(Gm).astype(float).ravel()

    # 3) Broadcast to common path count
    n = max(dp.size, hs.size, hr.size, Gs.size, Gr.size, Gm_arr.size)
    dp = np.broadcast_to(dp, (n,))
    hs = np.broadcast_to(hs, (n,))
    hr = np.broadcast_to(hr, (n,))
    Gs = np.broadcast_to(Gs, (n,))
    Gr = np.broadcast_to(Gr, (n,))
    Gm_arr = np.broadcast_to(Gm_arr, (n,))

    # 4) Ground attenuation factor q (distance-dependent transition)
    q = np.where(dp <= 30.0 * (hs + hr), 0.0, 1.0 - 30.0 * (hs + hr) / dp)

    # 5) Prime functions (ISO 9613-2 Annex for octave bands)
    def a_p(h, d):
        return (
            1.5
            + 3.0 * np.exp(-0.12 * (h - 5.0) ** 2) * (1 - np.exp(-d / 50.0))
            + 5.7 * np.exp(-0.09 * h ** 2) * (1 - np.exp(-2.8e-6 * d ** 2))
        )

    def b_p(h, d):
        return 1.5 + 8.6 * np.exp(-0.09 * h ** 2) * (1 - np.exp(-d / 50.0))

    def c_p(h, d):
        return 1.5 + 14.0 * np.exp(-0.46 * h ** 2) * (1 - np.exp(-d / 50.0))

    def d_p(h, d):
        return 1.5 + 5.0 * np.exp(-0.90 * h ** 2) * (1 - np.exp(-d / 50.0))

    # 6) Evaluate primes for source and receiver regions
    ap_s, bp_s, cp_s, dp_s = a_p(hs, dp), b_p(hs, dp), c_p(hs, dp), d_p(hs, dp)
    ap_r, bp_r, cp_r, dp_r = a_p(hr, dp), b_p(hr, dp), c_p(hr, dp), d_p(hr, dp)

    # 7) Allocate output array (paths x bands)
    Agr = np.zeros((n, f.size), dtype=float)

    # 8) Band loop with ISO band-specific terms
    for j, freq in enumerate(f):
        if np.isclose(freq, 31.5) or np.isclose(freq, 63.0):
            # Very low bands (treated alike here)
            As = -1.5
            Ar = -1.5
            Am = -3.0 * q ** 2
        elif np.isclose(freq, 125.0):
            As = -1.5 + Gs * ap_s
            Ar = -1.5 + Gr * ap_r
            Am = -3.0 * q * (1 - Gm_arr)
        elif np.isclose(freq, 250.0):
            As = -1.5 + Gs * bp_s
            Ar = -1.5 + Gr * bp_r
            Am = -3.0 * q * (1 - Gm_arr)
        elif np.isclose(freq, 500.0):
            As = -1.5 + Gs * cp_s
            Ar = -1.5 + Gr * cp_r
            Am = -3.0 * q * (1 - Gm_arr)
        elif np.isclose(freq, 1000.0):
            As = -1.5 + Gs * dp_s
            Ar = -1.5 + Gr * dp_r
            Am = -3.0 * q * (1 - Gm_arr)
        elif np.isclose(freq, 2000.0) or np.isclose(freq, 4000.0) or np.isclose(freq, 8000.0):
            As = -1.5 * (1 - Gs)
            Ar = -1.5 * (1 - Gr)
            Am = -3.0 * q * (1 - Gm_arr)
        else:
            raise ValueError(
                f"Unsupported band {freq} Hz; allowed: 63, 125, 250, 500, 1000, 2000, 4000, 8000"
            )

        # 9) Sum components into total ground attenuation
        Agr[:, j] = As + Ar + Am

    # 10) Squeeze to (n_bands,) when a single path is provided
    if n == 1:
        Agr = Agr[0]

    return Agr
