"""Unprocessed Bayer input behind a shared reader interface."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from .config import InputError


@dataclass(frozen=True)
class RawFrame:
    """Sensor samples, visible-origin CFA, and per-site sensor levels."""

    mosaic: np.ndarray
    pattern: np.ndarray
    black: np.ndarray
    white: np.ndarray
    metadata: dict

    def __post_init__(self) -> None:
        if (self.mosaic.ndim != 2 or min(self.mosaic.shape) < 2
                or not np.isfinite(self.mosaic).all()):
            raise InputError('RAW는 유한한 2차원 Bayer 배열이어야 합니다.')
        if self.pattern.shape != (2, 2) or sorted(self.pattern.ravel()) != ['B', 'G', 'G', 'R']:
            raise InputError('2×2 RGB Bayer만 지원합니다.')
        if (self.black.shape != (2, 2) or self.white.shape != (2, 2)
                or not np.isfinite(self.black).all() or not np.isfinite(self.white).all()
                or np.any(self.white <= self.black)):
            raise InputError('black/white는 유효한 2×2 센서 레벨이어야 합니다.')


class RawReader(Protocol):
    """Return raw sensor data without white balance, gamma, or demosaicing."""

    def read(self, path: Path) -> RawFrame:
        """Read one sensor frame."""
        ...


class SyntheticRawReader:
    """Read NPY/TIFF Bayer arrays with a required same-stem JSON sidecar."""

    def read(self, path: Path) -> RawFrame:
        """Preserve stored sensor values and explicitly supplied levels."""
        if path.suffix.lower() == '.npy':
            mosaic = np.load(path, allow_pickle=False)
        elif path.suffix.lower() in ('.tif', '.tiff'):
            with Image.open(path) as image:
                mosaic = np.array(image)
        else:
            raise InputError('합성 RAW 입력은 NPY/TIFF입니다.')
        meta = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        return RawFrame(mosaic, np.asarray(meta['pattern']), np.asarray(meta['black'], dtype=float),
                        np.asarray(meta['white'], dtype=float), meta)


class RawPyReader:
    """Optional LibRaw reader; never call camera postprocessing."""

    def read(self, path: Path) -> RawFrame:
        """Copy visible sensor data before closing LibRaw's buffer."""
        try:
            import rawpy
        except ImportError as exc:
            raise InputError('DNG 입력에는 선택 의존성 rawpy가 필요합니다: pip install -e ".[raw]"') from exc
        with rawpy.imread(str(path)) as raw:
            if raw.raw_pattern is None or raw.raw_pattern.shape != (2, 2):
                raise InputError('이 RAW CFA는 지원하지 않습니다.')
            sites = raw.raw_colors_visible[:2, :2].copy()
            names = np.array(list(raw.color_desc.decode('ascii')))
            white = raw.camera_white_level_per_channel
            if white is None or any(v is None or v <= 0 for v in white):
                white = [raw.white_level] * len(raw.black_level_per_channel)
            return RawFrame(raw.raw_image_visible.copy(), names[sites],
                            np.asarray(raw.black_level_per_channel)[sites],
                            np.asarray(white)[sites], {'source': str(path), 'synthetic': False})
