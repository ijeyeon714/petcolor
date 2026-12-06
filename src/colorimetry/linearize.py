"""Inverse transfer function and monotone neutral-patch tone correction."""

from dataclasses import dataclass
from typing import Any

import colour
import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import PchipInterpolator

from .config import InputError
from .raw_io import RawFrame


@dataclass(frozen=True)
class LinearFrame:
    """Linear RGB with conservative per-pixel invalid and saturation masks."""

    rgb: NDArray[np.float64]
    saturated: NDArray[np.bool_]
    invalid: NDArray[np.bool_]


def raw_superpixel(frame: RawFrame, saturation_fraction: float) -> LinearFrame:
    """Subtract per-site black, normalize headroom, and combine each Bayer tile."""
    if not 0 < saturation_fraction <= 1:
        raise InputError('RAW 포화 비율은 0 초과 1 이하여야 합니다.')
    if any(size % 2 for size in frame.mosaic.shape):
        raise InputError('RAW 가로·세로는 2의 배수여야 합니다. 가장자리를 조용히 버리지 않습니다.')
    channels: dict[str, list[np.ndarray]] = {'R': [], 'G': [], 'B': []}
    saturated, invalid = [], []
    for y in range(2):
        for x in range(2):
            samples = frame.mosaic[y::2, x::2].astype(np.float64)
            black, white = frame.black[y, x], frame.white[y, x]
            channels[frame.pattern[y, x]].append((samples-black)/(white-black))
            saturated.append(samples >= saturation_fraction*white)
            invalid.append(samples < black)
    rgb = np.stack([np.mean(channels[c], axis=0) for c in 'RGB'], axis=-1)
    return LinearFrame(rgb, np.logical_or.reduce(saturated), np.logical_or.reduce(invalid))


@dataclass(frozen=True)
class Burst:
    """Mean, sample SD, and union mask; no selective survivor averaging."""

    mean: NDArray[np.float64]
    sd: NDArray[np.float64]
    invalid: NDArray[np.bool_]
    count: int


def average_burst(frames: list[LinearFrame], expected_n: int) -> Burst:
    """Average registered linear images and retain any invalid pixel across frames."""
    if len(frames) != expected_n or expected_n < 2:
        raise InputError('burst 평균/표본 SD에는 설정된 수의 서로 다른 프레임(2장 이상)이 필요합니다.')
    shapes = {frame.rgb.shape for frame in frames}
    if len(shapes) != 1:
        raise InputError('burst 이미지 크기가 다릅니다.')
    stack = np.stack([frame.rgb for frame in frames])
    bad = np.logical_or.reduce([frame.invalid | frame.saturated for frame in frames])
    bad |= ~np.isfinite(stack).all(axis=(0, 3))
    mean, sd = stack.mean(axis=0), stack.std(axis=0, ddof=1)
    mean[bad], sd[bad] = np.nan, np.nan
    return Burst(mean, sd, bad, len(frames))


@dataclass(frozen=True)
class ToneModel:
    """Per-channel inverse curves and interior leave-one-neutral-out residual."""

    curves: tuple[PchipInterpolator, ...]
    residual: float
    bounds: NDArray[np.float64]


def inverse_eotf(rgb: NDArray[np.uint8], space: str) -> NDArray[np.float64]:
    """Decode the shared sRGB/Display-P3 transfer function in float64."""
    if space not in {"sRGB", "Display P3"}:
        raise InputError(f"지원하지 않는 전달함수: {space}")
    return colour.models.eotf_sRGB(rgb.astype(np.float64) / np.iinfo(np.uint8).max)


def saturation_mask(rgb: NDArray[np.uint8], config: dict[str, Any]) -> NDArray[np.bool_]:
    """Mark high and low clipping before linearization."""
    return ((rgb >= config["sat_hi"]) | (rgb <= config["sat_lo"])).any(axis=-1)


def fit_tone(neutral_rgb: NDArray[np.float64], neutral_y: NDArray[np.float64]) -> ToneModel:
    """Fit channel-wise inverse PCHIP curves to reference neutral luminance."""
    neutral_rgb, neutral_y = np.asarray(neutral_rgb), np.asarray(neutral_y)
    if neutral_rgb.shape != (6,3) or neutral_y.shape != (6,) or not np.isfinite(neutral_y).all():
        raise InputError("Finite neutral RGB (6,3) and Y (6,) required")
    order = np.argsort(neutral_y)
    target = neutral_y[order]
    measured = neutral_rgb[order]
    if len(target) != 6 or np.any(np.diff(target) <= 0):
        raise InputError("서로 다른 무채색 Y 기준값 6개가 필요합니다.")
    if not np.isfinite(measured).all() or np.any(np.diff(measured, axis=0) <= 0):
        raise InputError("무채색 패치가 포화됐거나 밝기 순서가 뒤집혀 톤커브를 적합할 수 없습니다.")
    curves, residuals, bounds = [], [], []
    for channel in range(3):
        x = measured[:, channel]
        curves.append(PchipInterpolator(x, target, extrapolate=True))
        bounds.append([x[0], x[-1]])
        # Endpoints have no bracketing support and are excluded from this diagnostic.
        for held in range(1, len(x)-1):
            keep = np.arange(len(x)) != held
            prediction = PchipInterpolator(x[keep], target[keep])(x[held])
            residuals.append(float(prediction-target[held]))
    return ToneModel(tuple(curves), float(np.sqrt(np.mean(np.square(residuals)))),
                     np.asarray(bounds))


def apply_tone(rgb: NDArray[np.float64], model: ToneModel) -> NDArray[np.float64]:
    """Correct linear RGB without silently clipping its numerical range."""
    result = []
    for i, curve in enumerate(model.curves):
        x = rgb[..., i]
        lo, hi = model.bounds[i]
        low_slope = (curve(curve.x[1])-curve(lo))/(curve.x[1]-lo)
        high_slope = (curve(hi)-curve(curve.x[-2]))/(hi-curve.x[-2])
        value = curve(np.clip(x, lo, hi))
        value = np.where(x < lo, curve(lo)+(x-lo)*low_slope, value)
        value = np.where(x > hi, curve(hi)+(x-hi)*high_slope, value)
        result.append(value)
    return np.stack(result, axis=-1)


def quantization_floor(rgb: NDArray[np.float64], model: ToneModel,
                       lsb: float) -> NDArray[np.float64]:
    """Propagate one encoded code step through EOTF and the fitted inverse curves."""
    encoded = colour.models.eotf_inverse_sRGB(np.clip(rgb,0,1))
    step = lsb / np.iinfo(np.uint8).max
    low = colour.models.eotf_sRGB(np.clip(encoded-step/2,0,1))
    high = colour.models.eotf_sRGB(np.clip(encoded+step/2,0,1))
    return np.abs(apply_tone(high,model)-apply_tone(low,model))
