"""Sensor-coordinate dark/flat correction and content-addressed session caching."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from .config import InputError, file_hash
from .provenance import digest


@dataclass(frozen=True)
class DarkFlat:
    """Linear calibration statistics, gain, and unusable sensor pixels."""

    dark: np.ndarray
    flat: np.ndarray
    dark_sd: np.ndarray
    flat_sd: np.ndarray
    gain: np.ndarray
    invalid: np.ndarray
    key: str = ''


def build_darkflat(darks: list[np.ndarray], flats: list[np.ndarray], masks: list[np.ndarray],
                   expected_n: int, sigma: float, denominator_min: float) -> DarkFlat:
    """Average each burst, smooth only spatial flat axes, and construct SOP 5.2 gain."""
    if len(darks) != expected_n or len(flats) != expected_n or expected_n < 2:
        raise InputError('Dark/flat 각각 설정된 수의 프레임(2장 이상)이 필요합니다.')
    if not isinstance(sigma, (float, int)) or not np.isfinite(sigma) or sigma < 0:
        raise InputError('flat_blur_sigma_px를 비음수로 확정하세요(TBD 사용 불가).')
    if not np.isfinite(denominator_min) or denominator_min <= 0:
        raise InputError('dark/flat 분모 하한은 양수여야 합니다.')
    arrays = darks + flats
    if len({a.shape for a in arrays}) != 1 or arrays[0].ndim != 3 or arrays[0].shape[-1] != 3:
        raise InputError('Dark/flat RGB 형상 불일치.')
    if len(masks) != len(arrays) or any(m.shape != arrays[0].shape[:2] for m in masks):
        raise InputError('Dark/flat 마스크 형상 불일치.')
    if not all(np.isfinite(a).all() for a in arrays):
        raise InputError('Dark/flat에 비유한 값이 있습니다.')
    dark = np.mean(darks, axis=0)
    flat = np.mean(flats, axis=0)
    invalid = np.logical_or.reduce(masks) | ((flat-dark) <= denominator_min).any(axis=-1)
    if invalid.all():
        raise InputError('Dark/flat의 유효한 화소가 없습니다.')
    # Normalized convolution avoids bleeding clipped calibration pixels into neighbours.
    valid = (~invalid).astype(float)
    weight = gaussian_filter(valid, sigma=sigma)
    smooth = gaussian_filter(flat*valid[..., None], sigma=(sigma, sigma, 0))
    smooth /= np.maximum(weight[..., None], np.finfo(float).eps)
    denominator = smooth-dark
    invalid |= (denominator <= denominator_min).any(axis=-1)
    if invalid.all():
        raise InputError('평활화 후 유효한 flat 신호가 없습니다.')
    scale = denominator[~invalid].mean(axis=0)
    gain = np.zeros_like(denominator)
    np.divide(scale, denominator, out=gain, where=~invalid[..., None])
    return DarkFlat(dark, smooth, np.std(darks, axis=0, ddof=1),
                    np.std(flats, axis=0, ddof=1), gain, invalid)


def apply_darkflat(image: np.ndarray, model: DarkFlat) -> np.ndarray:
    """Correct in the original sensor grid, without clipping valid signed results."""
    if image.shape != model.dark.shape or not np.isfinite(image).all():
        raise InputError('Dark/flat과 시료 형상 또는 유효값이 일치하지 않습니다.')
    corrected = (image-model.dark)*model.gain
    corrected[model.invalid] = 0
    return corrected


def cached_darkflat(cache: Path, identity: dict, builder) -> DarkFlat:
    """Reuse statistics only when inputs, transforms, settings, and code match."""
    key = digest(identity)
    path, meta = cache/f'{key}.npz', cache/f'{key}.json'
    if path.exists() and meta.exists():
        record = json.loads(meta.read_text(encoding='utf-8'))
        if record.get('identity') == identity and record.get('sha256') == file_hash(path):
            with np.load(path, allow_pickle=False) as saved:
                return DarkFlat(**{name: saved[name] for name in
                    ('dark','flat','dark_sd','flat_sd','gain','invalid')}, key=key)
        raise InputError('Dark/flat 캐시 무결성 검사 실패. 해당 캐시를 확인하세요.')
    model = builder()
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{name: getattr(model, name) for name in
                       ('dark','flat','dark_sd','flat_sd','gain','invalid')})
    meta.write_text(json.dumps({'identity': identity, 'sha256': file_hash(path)},
                              ensure_ascii=False, indent=2), encoding='utf-8')
    return DarkFlat(model.dark, model.flat, model.dark_sd, model.flat_sd,
                    model.gain, model.invalid, key)
