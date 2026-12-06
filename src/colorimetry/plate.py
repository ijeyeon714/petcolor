"""Circular well ROI extraction and robust linear-RGB estimation."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import median_abs_deviation, trim_mean

from .config import InputError


@dataclass(frozen=True)
class Well:
    """Well estimate and auditable canonical ROI/masking arrays."""

    rgb: NDArray[np.float64]
    standard_error: NDArray[np.float64]
    mask_fraction: float
    saturated_fraction: float
    roi: NDArray[np.bool_]
    removed: NDArray[np.bool_]
    n_pixels: int


def well_center(well_id: str, fixture: dict[str, Any]) -> tuple[float, float]:
    """Parse row-letter and one-based column into fixture coordinates."""
    conf = fixture["plate"]
    try:
        row, col = ord(well_id[0])-ord("A"), int(well_id[1:])-1
    except (IndexError, ValueError) as exc:
        raise InputError(f"잘못된 웰 ID: {well_id}") from exc
    if not (0 <= row < conf["rows"] and 0 <= col < conf["cols"]):
        raise InputError(f"플레이트 밖 웰: {well_id}")
    x, y = np.asarray(conf["origin_center"])+np.asarray(conf["pitch"])*[col, row]
    return float(x), float(y)


def estimate_pixels(pixels: NDArray[np.float64], clipped: NDArray[np.bool_],
                    conf: dict[str, Any], noise_floor: NDArray | None = None) -> tuple[NDArray, NDArray, NDArray]:
    """Remove clipping, bright neutral highlights and MAD outliers."""
    bad = clipped | ~np.isfinite(pixels).all(axis=1) | (pixels < 0).any(axis=1)
    clean = pixels[~bad]
    if len(clean) < conf["min_pixels"]:
        raise InputError("유효 ROI 화소가 부족합니다.")
    median = np.median(clean, axis=0)
    floor = np.maximum(conf["mad_floor"], noise_floor if noise_floor is not None else conf["mad_floor"])
    mad = np.maximum(median_abs_deviation(clean, axis=0, scale="normal"), floor)
    bad |= (np.abs(pixels-median) > conf["mad_k"]*mad).any(axis=1)
    brightness = pixels.mean(axis=1)
    saturation = (pixels.max(axis=1)-pixels.min(axis=1))/np.maximum(
        pixels.max(axis=1), np.finfo(float).eps)
    b0, s0 = np.median(brightness[~clipped]), np.median(saturation[~clipped])
    bm = max(float(median_abs_deviation(brightness[~clipped], scale="normal")), float(np.max(floor)))
    sm = max(float(median_abs_deviation(saturation[~clipped], scale="normal")),
             float(np.max(floor))/max(float(median.max()), np.finfo(float).eps))
    bad |= ((brightness-b0 > conf["highlight_brightness_z"]*bm) &
            (s0-saturation > conf["highlight_low_saturation_z"]*sm))
    clean = pixels[~bad]
    if len(clean) < conf["min_pixels"]:
        raise InputError("마스킹 후 유효 ROI 화소가 부족합니다.")
    representative = (np.median(clean,axis=0) if conf['estimator'] == 'median'
                      else trim_mean(clean, conf["trim_fraction_each_tail"], axis=0))
    se = np.std(clean, axis=0, ddof=1)/np.sqrt(len(clean))
    return representative, se, bad


def extract_well(image: NDArray[np.float64], clipped: NDArray[np.bool_], valid: NDArray,
                 well_id: str, fixture: dict[str, Any], settings: dict[str, Any],
                 noise_floor: NDArray | None = None) -> Well:
    """Measure the central circular well ROI in linear space."""
    x, y = well_center(well_id, fixture)
    radius = fixture["plate"]["well_diameter"]*settings["plate"]["well_roi_diameter_frac"]/2
    yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
    roi = (xx-x)**2+(yy-y)**2 <= radius**2
    if not roi.any() or valid[roi].mean() < fixture["plate"]["min_roi_in_bounds_fraction"]:
        raise InputError(f"웰 {well_id} ROI가 프레임 밖입니다.")
    floor = np.median(noise_floor[roi],axis=0) if noise_floor is not None else None
    rgb, se, bad = estimate_pixels(image[roi], clipped[roi], settings["roi"], floor)
    removed = np.zeros_like(roi)
    removed[roi] = bad
    return Well(rgb, se, float(bad.mean()), float(clipped[roi].mean()), roi,
                removed, int((~bad).sum()))
