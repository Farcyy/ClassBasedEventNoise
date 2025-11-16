# ===========================================================
# validation_maps.py (notebook cell)
# -----------------------------------------------------------
# Purpose
#   Draw a polar-referenced map PNG with distance rings around the Stage,
#   aligned to the FOH axis, and label measurement points from a DataFrame.
#
# Public API
#   - plot_polar_png_with_rings(df, loc_id, *, label_column="Label", ...)
# ===========================================================

from __future__ import annotations

import numpy as np
import pandas as pd
from staticmap import StaticMap, CircleMarker, Line
from pyproj import Proj, Geod
from PIL import Image, ImageDraw, ImageFont
from IPython.display import display

from class_based_directivity.validation.process_measurements import dms_to_dd

# -----------------------------------------------------------
# Helper: load a readable font with fallback
# -----------------------------------------------------------
def _load_font(px: int) -> ImageFont.FreeTypeFont:
    """
    Return a TrueType font at the requested pixel size, falling back to default.

    Behavior:
      - Tries common system fonts; if none are available, uses PIL default.
    """
    # 1) Try a small list of common fonts
    for name in ("DejaVuSans.ttf", "Arial.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, px)
        except Exception:
            continue
    # 2) Fallback to PIL default (bitmap)
    return ImageFont.load_default()


# -----------------------------------------------------------
# Helper: draw text with a light halo for contrast
# -----------------------------------------------------------
def _draw_text_with_halo(draw: ImageDraw.ImageDraw, xy: tuple[float, float],
                         text: str, font: ImageFont.ImageFont,
                         fill=(0, 0, 0, 255)) -> None:
    """
    Draw text with an 8-direction white halo; improves legibility on maps.
    """
    # 1) Offsets for halo points
    x, y = xy
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1),
                   (-1, -1), (1, -1), (-1, 1), (1, 1)]:
        draw.text((x + dx, y + dy), text, font=font, fill=(255, 255, 255, 255))
    # 2) Foreground text
    draw.text((x, y), text, font=font, fill=fill)


# -----------------------------------------------------------
# Helper: center a text label below a point
# -----------------------------------------------------------
def _draw_centered_label(draw: ImageDraw.ImageDraw, xy: tuple[float, float],
                         text: str | None, font: ImageFont.ImageFont, dy: int = 10) -> None:
    """
    Center text horizontally at xy.x and place slightly below xy.y by dy pixels.
    """
    # 1) Skip empty labels
    if not text:
        return
    tx, ty = xy
    # 2) Estimate text width (bbox if available, else a simple char-width guess)
    try:
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        w = r - l
    except Exception:
        w = max(1, int(round(len(text) * 7)))
    # 3) Draw with halo for legibility
    _draw_text_with_halo(draw, (tx - w / 2.0, ty + dy), text, font)


# -----------------------------------------------------------
# Helper: spherical-mercator pixel coordinates (global, uncentered)
# -----------------------------------------------------------
def _mercator_px(lon: float, lat: float, S: float) -> tuple[float, float]:
    """
    Convert lon/lat (degrees) to global mercator pixel coords at scale S=256*2^zoom.
    """
    # 1) X wraps 0..S, Y is mercator with latitude clamp via cosh formulation
    x = (lon + 180.0) / 360.0 * S
    y = (1.0 - np.log(np.tan(np.radians(lat)) + 1.0 / np.cos(np.radians(lat))) / np.pi) / 2.0 * S
    return x, y


# -----------------------------------------------------------
# Helper: rotate an image-space point around centers (before and after)
# -----------------------------------------------------------
def _rotate_point(px: float, py: float,
                  cx: float, cy: float,
                  c2x: float, c2y: float,
                  rot_radians: float) -> tuple[float, float]:
    """
    Rotate (px, py) around unrotated-image center (cx, cy) by rot_radians,
    then re-center the result in the rotated image frame whose center is (c2x, c2y).

    Rationale:
      - The rotated image has a different canvas size and thus a new center.
      - Using (c2x, c2y) here matches how PIL places the rotated content,
        preventing systematic shifts in label positions.
    """
    # 1) Convert to y-up complex plane around original center
    z = complex(px - cx, -(py - cy))
    # 2) Apply same rotation as the image
    zr = z * np.exp(1j * rot_radians)
    # 3) Return coordinates in the rotated image frame (y-down)
    return c2x + zr.real, c2y - zr.imag


# -----------------------------------------------------------
# Helper: compute local alignment matrix using FOH axis
# -----------------------------------------------------------
def _local_rotation(proj_local: Proj,
                    stage_lon: float, stage_lat: float,
                    foh_lon: float, foh_lat: float) -> tuple[np.ndarray, np.ndarray, float, tuple[float, float], tuple[float, float]]:
    """
    Build local rotation matrices that align x-axis with Stage->FOH direction.

    Returns:
      R_local, R_local_T, theta_l (radians), (x0_l,y0_l) stage, (x1_l,y1_l) foh
    """
    # 1) Project to local metric coordinates (azimuthal equidistant)
    x0_l, y0_l = proj_local(stage_lon, stage_lat)
    x1_l, y1_l = proj_local(foh_lon, foh_lat)
    # 2) Compute rotation angle so that local x aligns with Stage->FOH
    vx, vy = x1_l - x0_l, y1_l - y0_l
    theta_l = np.arctan2(vx, vy)
    # 3) Rotation matrix and its transpose
    c, s = np.cos(-theta_l), np.sin(-theta_l)
    R_local = np.array([[c, -s], [s, c]])
    return R_local, R_local.T, theta_l, (x0_l, y0_l), (x1_l, y1_l)


# -----------------------------------------------------------
# Helper: inverse-rotate local coords and return lon/lat
# -----------------------------------------------------------
def _unrot_to_lonlat(R_loc_T: np.ndarray, proj_local: Proj,
                     x0_l: float, y0_l: float,
                     xr: float, yr: float) -> tuple[float, float]:
    """
    Map rotated local coords (xr, yr) back to geographic lon/lat.
    """
    # 1) Undo rotation to local axes
    ux, uy = R_loc_T.dot([xr, yr])
    # 2) Shift to global local coords and invert projection
    return proj_local(ux + x0_l, uy + y0_l, inverse=True)


# -----------------------------------------------------------
# Main: draw polar-referenced map with rings and labels
# -----------------------------------------------------------
def plot_measurement_sites_polar(
    df: pd.DataFrame,
    loc_id: str,
    *,
    label_column: str = "Label",
    img_size: tuple[int, int] = (900, 900),
    ring_spacing: float = 10.0,
    extra_margin_m: float = 20.0,
    url_template: str = "https://a.basemaps.cartocdn.com/rastertiles/voyager_nolabels/{z}/{x}/{y}.png",
    circle_samples: int = 256,
    ring_color: str = "#C0C0C0",
    final_size: tuple[int, int] | None = (600, 600),
    font_px: int = 16
) -> None:
    """
    Render a square map image centered at Stage, rotated so FOH points up,
    with concentric distance rings and labeled measurement points.

    Rules / Assumptions:
      - df must include rows for the given Loc ID.
      - Columns: 'Loc ID', 'Source Position' (lat lon DMS), 'FOH Position' (lat lon DMS),
        'Measurement Position' (lat lon DMS), and an optional label column.
      - Uses azimuthal equidistant local projection for ring geometry.
      - Zoom is chosen to tightly fit rings + margin inside the base image.

    Side effects:
      - Displays the final PIL image in the notebook via IPython.display.display.
    """
    # 1) Filter to the requested location
    sub = df[df["Loc ID"] == loc_id]
    if sub.empty:
        print(f"No data for Loc ID {loc_id!r}")
        return

    # 2) Parse Stage and FOH DMS to decimal degrees (split to lat/lon tokens)
    lat0, lon0 = [dms_to_dd(tok) for tok in sub.iloc[0]["Source Position"].split()]
    lat1, lon1 = [dms_to_dd(tok) for tok in sub.iloc[0]["FOH Position"].split()]

    # 3) Local projection centered at Stage
    proj_local = Proj(proj="aeqd", lat_0=lat0, lon_0=lon0, ellps="WGS84")

    # 4) Build local rotation aligned to FOH
    R_local, R_loc_T, _, (x0_l, y0_l), (x1_l, y1_l) = _local_rotation(
        proj_local, lon0, lat0, lon1, lat1
    )

    # 5) Collect measurement geos, radii from Stage (in rotated local), and labels
    meas_geo, meas_r, meas_lbl = [], [], []
    for _, row in sub.iterrows():
        mp = row.get("Measurement Position")
        if not isinstance(mp, str):
            continue
        try:
            lat2, lon2 = [dms_to_dd(tok) for tok in mp.split()]
            x2_l, y2_l = proj_local(lon2, lat2)
            xr, yr = R_local.dot([x2_l - x0_l, y2_l - y0_l])
            meas_geo.append((lat2, lon2))
            meas_r.append(float(np.hypot(xr, yr)))
            v = row.get(label_column)
            meas_lbl.append(None if pd.isna(v) else str(v))
        except Exception:
            # Keep behavior: silently skip malformed rows
            continue

    if not meas_r:
        print(f"No measurements for Loc ID {loc_id!r}")
        return

    # 6) Determine ring extent (max radius + margin, snapped down to spacing)
    r_target = max(meas_r) + float(extra_margin_m)
    last_ring = float(np.floor(r_target / ring_spacing) * ring_spacing)

    # 7) Prepare StaticMap with ring polylines and spokes
    m = StaticMap(img_size[0], img_size[1], url_template=url_template)

    # 7a) Concentric rings constructed in rotated-local coords, un-rotated to lon/lat
    angles = np.linspace(0.0, 2.0 * np.pi, int(circle_samples), endpoint=True)
    r = float(ring_spacing)
    while r <= last_ring + 1e-9:
        ring_pts = [
            _unrot_to_lonlat(R_loc_T, proj_local, x0_l, y0_l, r * np.cos(a), r * np.sin(a))
            for a in angles
        ]
        m.add_line(Line(ring_pts, ring_color, 1))
        r += ring_spacing

    # 7b) Spokes every 30 deg + FOH axis highlighted
    geod = Geod(ellps="WGS84")
    az12, _, _ = geod.inv(lon0, lat0, lon1, lat1)
    for ddeg in range(30, 360, 30):
        az = az12 + ddeg
        lon_e, lat_e, _ = geod.fwd(lon0, lat0, az, r_target)
        m.add_line(Line([(lon0, lat0), (lon_e, lat_e)], ring_color, 1))
    lon_f, lat_f, _ = geod.fwd(lon0, lat0, az12, r_target)
    m.add_line(Line([(lon0, lat0), (lon_f, lat_f)], "white", 2))

    # 7c) Stage, FOH, and measurement markers
    m.add_marker(CircleMarker((lon0, lat0), "blue", 8))
    m.add_marker(CircleMarker((lon1, lat1), "green", 8))
    for lat2, lon2 in meas_geo:
        m.add_marker(CircleMarker((lon2, lat2), "red", 6))

    # 8) Decide zoom so rings fit in the base image (derivation mirrored from original)
    R0 = 156543.03392804097  # meters per pixel at equator for z=0
    min_side = float(min(img_size))
    res_need = (2.0 * np.sqrt(2.0) * r_target) / min_side
    zf = np.log2((R0 * np.cos(np.radians(lat0))) / res_need)
    zoom = int(np.clip(np.floor(zf), 0, 22))

    # 9) Render base map image centered at Stage
    img = m.render(zoom=zoom, center=(lon0, lat0)).convert("RGBA")

    # 10) Compute mercator pixel helpers and centers on unrotated image
    tile = 256
    S = (2 ** zoom) * tile
    W, H = img.width, img.height
    cx, cy = W / 2.0, H / 2.0
    x0g, y0g = _mercator_px(lon0, lat0, S)

    def img_px(lon: float, lat: float) -> tuple[float, float]:
        # 1) Shift global mercator coords so that Stage sits at (cx, cy)
        xg, yg = _mercator_px(lon, lat, S)
        return (xg - x0g) + cx, (yg - y0g) + cy

    # 11) Compute rotation so FOH points up, rotate image
    x0i, y0i = img_px(lon0, lat0)
    x1i, y1i = img_px(lon1, lat1)
    vfoh = complex(x1i - x0i, -(y1i - y0i))  # y-up vector on image plane
    ang = np.angle(vfoh)
    rot_radians = (np.pi / 2.0) - ang
    rot_deg = float(np.degrees(rot_radians))

    img_rot = img.rotate(rot_deg, resample=Image.BICUBIC, expand=True, fillcolor=(0, 0, 0, 0))
    W2, H2 = img_rot.width, img_rot.height
    c2x, c2y = W2 / 2.0, H2 / 2.0

    # 12) Rotate key points into rotated image space (no drawing yet)
    stage_rot = (c2x, c2y)
    foh_rot = _rotate_point(*img_px(lon1, lat1), cx, cy, c2x, c2y, rot_radians)
    meas_rot = [
        _rotate_point(*img_px(lon2, lat2), cx, cy, c2x, c2y, rot_radians)
        for (lat2, lon2) in meas_geo
    ]

    # 13) Compute ring radii in pixels on rotated image and their meter values
    mpp = (R0 * np.cos(np.radians(lat0))) / (2 ** zoom)  # meters per pixel
    ring_vals_px = [(r_m, r_m / mpp) for r_m in np.arange(ring_spacing, last_ring + 1e-9, ring_spacing)]

    # 14) Crop a tight square around rings, centered at Stage
    pad_px = 12
    side_pix = 2.0 * r_target / mpp + 2.0 * pad_px
    side = int(np.floor(min(side_pix, img_rot.width, img_rot.height)))
    left = int(round(c2x - side / 2.0))
    top = int(round(c2y - side / 2.0))
    right = left + side
    bottom = top + side
    cropped = img_rot.crop((left, top, right, bottom)).convert("RGB")

    # 15) Resize to final size if requested and precompute scale
    if final_size is not None:
        sx = float(final_size[0]) / side
        sy = float(final_size[1]) / side
        final = cropped.resize(final_size, Image.LANCZOS)
    else:
        sx = sy = 1.0
        final = cropped

    # 16) Draw labels after resize for a consistent font size
    draw = ImageDraw.Draw(final)
    font = _load_font(font_px)

    def to_final(p: tuple[float, float]) -> tuple[float, float]:
        # 1) Map from rotated image coords to cropped-and-scaled coords
        x, y = p
        return (x - left) * sx, (y - top) * sy

    # 16a) Stage and FOH labels
    _draw_centered_label(draw, to_final(stage_rot), "Stage", font, dy=10)
    _draw_centered_label(draw, to_final(foh_rot), "FOH", font, dy=10)

    # 16b) Measurement labels, using exact df[label_column]
    for (pt, lbl) in zip(meas_rot, meas_lbl):
        _draw_centered_label(draw, to_final(pt), lbl, font, dy=8)

    # 16c) Ring distance labels along positive y from center
    cx_f, cy_f = final.size[0] / 2.0, final.size[1] / 2.0
    for meters, rpx in ring_vals_px:
        r_final = rpx * sx
        _draw_centered_label(draw, (cx_f, cy_f + r_final - 7.0), f"{int(round(meters))} m", font, dy=0)

    # 17) Show result in the notebook
    display(final)
