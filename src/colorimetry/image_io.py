"""Decode 8-bit images and identify supported embedded RGB profiles."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageOps
from numpy.typing import NDArray

from .config import InputError


@dataclass(frozen=True)
class Frame:
    """Encoded RGB pixels, source metadata and acquisition warnings."""

    rgb: NDArray[np.uint8]
    color_space: str
    flags: tuple[str, ...]
    exif: dict[str, str]


def decode_image(path: Path) -> Frame:
    """Decode JPEG/HEIF with orientation; reject unrecognized ICC profiles."""
    if path.suffix.lower() in {".heic", ".heif"}:
        from pillow_heif import register_heif_opener
        register_heif_opener()
    if path.suffix.lower() not in {".jpg", ".jpeg", ".heic", ".heif"}:
        raise InputError("실제 입력은 8-bit JPEG/HEIF만 지원합니다.")
    with Image.open(path) as original:
        from PIL.ExifTags import TAGS
        exif = {TAGS.get(k, str(k)): str(v) for k, v in original.getexif().items()}
        # ISO/shutter/app metadata can live in the nested Exif IFD.
        nested = original.getexif().get_ifd(34665)
        exif.update({TAGS.get(k,str(k)):str(v) for k,v in nested.items()})
        info = original.info.copy()
        if original.mode != "RGB":
            raise InputError(f"8-bit RGB 입력이 필요합니다: {original.mode}")
        if info.get("bit_depth", 8) != 8:
            raise InputError("이 단계는 8-bit 입력만 검증했습니다.")
        profile = info.get("icc_profile")
        flags: list[str] = []
        if profile:
            try:
                name = ImageCms.getProfileDescription(
                    ImageCms.ImageCmsProfile(BytesIO(profile))
                ).lower()
            except Exception as exc:
                raise InputError("ICC 프로파일을 읽을 수 없습니다.") from exc
            if "display p3" in name or "display-p3" in name:
                color_space = "Display P3"
            elif "srgb" in name:
                color_space = "sRGB"
            else:
                raise InputError(f"지원하지 않는 ICC 프로파일: {name.strip()}")
        else:
            color_space = "sRGB"
            flags.append("ASSUMED_SRGB")
        rgb = np.asarray(ImageOps.exif_transpose(original), dtype=np.uint8).copy()
    return Frame(rgb, color_space, tuple(flags), exif)
