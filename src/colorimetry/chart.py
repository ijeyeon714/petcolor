"""Median patch sampling in linear RGB."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .config import InputError


@dataclass(frozen=True)
class Patches:
    """Linear patch medians, within-patch CV and clipping fraction."""

    rgb: NDArray[np.float64]
    cv: NDArray[np.float64]
    saturation: NDArray[np.float64]
    noise_sd: NDArray[np.float64] | None = None
    original_rgb: NDArray[np.float64] | None = None


def sample_patches(image: NDArray[np.float64], saturated: NDArray[np.bool_],
                   boxes: list[tuple[int, int, int, int]]) -> Patches:
    """Read registered central patch areas; reject out-of-frame sampling."""
    rgb, cvs, sats, noise = [], [], [], []
    height, width = image.shape[:2]
    for x0, y0, x1, y1 in boxes:
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise InputError("색상표 패치가 프레임 밖입니다.")
        pixels = image[y0:y1, x0:x1].reshape(-1, 3)
        if not np.isfinite(pixels).all():
            raise InputError("색상표에 유효하지 않은 값이 있습니다.")
        median = np.median(pixels, axis=0)
        rgb.append(median)
        noise.append(np.std(pixels, axis=0, ddof=1))
        cvs.append(np.max(np.std(pixels, axis=0) / np.maximum(np.abs(median),
                                                            np.finfo(float).eps)))
        sats.append(saturated[y0:y1, x0:x1].mean())
    return Patches(np.asarray(rgb), np.asarray(cvs), np.asarray(sats), np.asarray(noise))
