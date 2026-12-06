"""Milestone-two frame preparation in linear sensor and fixture coordinates."""

from dataclasses import dataclass
from pathlib import Path

import colour
import numpy as np
import pandas as pd
import yaml

from .config import InputError, Settings, file_hash, source_provenance
from .darkflat import DarkFlat, apply_darkflat, build_darkflat, cached_darkflat
from .geometry import Geometry, chart_boxes, register, register_chart_fallback, rectify, rectify_mask
from .chart import Patches, sample_patches
from .linearize import (ToneModel, inverse_eotf, saturation_mask, fit_tone, apply_tone,
                        quantization_floor, raw_superpixel)
from .image_io import decode_image
from .raw_io import RawPyReader, SyntheticRawReader
from .provenance import digest


@dataclass(frozen=True)
class Session:
    """Explicit same-session source paths and JPEG response attestation."""

    path: Path
    session_id: str
    images: tuple[Path, ...]
    darks: tuple[Path, ...]
    flats: tuple[Path, ...]
    input_format: str
    jpeg_response_locked: bool
    sha256: str


def load_session(path: Path, synthetic: bool) -> Session:
    """Validate independent images without inferring session membership from filenames."""
    values = yaml.safe_load(path.read_text(encoding='utf-8'))
    if (not isinstance(values, dict) or not isinstance(values.get('session_id'), str)
            or values['session_id'].strip().upper() in ('', 'TBD', 'TODO')):
        raise InputError('세션 ID가 필요합니다.')
    if values.get('synthetic') is not synthetic:
        raise InputError('세션과 photometry의 synthetic 표시가 다릅니다.')
    if values.get('input_format') not in ('jpeg_heif', 'raw'):
        raise InputError('세션 input_format은 jpeg_heif 또는 raw입니다.')
    groups = []
    for key in ('images', 'dark', 'flat'):
        names = values.get(key, [])
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise InputError(f'{key}는 경로 목록이어야 합니다.')
        groups.append(tuple((path.parent/name).resolve() for name in names))
    all_paths = [p for group in groups for p in group]
    if not groups[0] or len(set(all_paths)) != len(all_paths):
        raise InputError('빈 시료 목록 또는 중복/재사용된 세션 이미지입니다.')
    if any(not p.is_file() for p in all_paths):
        raise InputError('세션 원본 파일이 없습니다.')
    if bool(groups[1]) != bool(groups[2]):
        raise InputError('Dark와 flat은 함께 제공해야 합니다.')
    return Session(path.resolve(), str(values['session_id']), *groups,
                   values['input_format'], values.get('jpeg_response_locked') is True, file_hash(path))


@dataclass(frozen=True)
class SensorFrame:
    """Pre-tone data; preview is used only for geometry and overlays."""

    rgb: np.ndarray
    saturated: np.ndarray
    invalid: np.ndarray
    preview: np.ndarray
    space: str
    flags: tuple[str, ...]
    metadata: dict
    signature: str


def read_sensor(path: Path, input_format: str, config: dict) -> SensorFrame:
    """Decode standard images or untouched Bayer sensor data."""
    if input_format == 'jpeg_heif':
        frame = decode_image(path)
        return SensorFrame(inverse_eotf(frame.rgb, frame.color_space),
            saturation_mask(frame.rgb, config['linearize']), np.zeros(frame.rgb.shape[:2], bool),
            frame.rgb, frame.color_space, frame.flags, frame.exif,
            digest({'space': frame.color_space, 'shape': list(frame.rgb.shape)}))
    reader = SyntheticRawReader() if path.suffix.lower() in ('.npy','.tif','.tiff') else RawPyReader()
    frame = reader.read(path)
    if frame.metadata.get('synthetic') is True and not config['input']['synthetic']:
        raise InputError('합성 RAW를 실제 입력으로 사용할 수 없습니다.')
    linear = raw_superpixel(frame, config['raw']['saturation_fraction'])
    preview = np.rint(np.clip(colour.models.eotf_inverse_sRGB(np.clip(linear.rgb,0,1)),0,1)*255).astype(np.uint8)
    signature = digest({'pattern': frame.pattern.tolist(), 'black': frame.black.tolist(),
                        'white': frame.white.tolist(), 'shape': list(frame.mosaic.shape)})
    return SensorFrame(linear.rgb, linear.saturated, linear.invalid, preview, 'camera_rgb',
                       (), frame.metadata, signature)


def path_identity(path: Path) -> dict:
    """Include synthetic RAW metadata as part of the source identity."""
    result = {'path': str(path.resolve()), 'sha256': file_hash(path)}
    if path.suffix.lower() in ('.npy','.tif','.tiff'):
        result['sidecar_sha256'] = file_hash(path.with_suffix('.json'))
    return result


def calibration_model(session: Session, sensor: SensorFrame, tone: ToneModel | None,
                      settings: Settings, cache: Path) -> tuple[DarkFlat, list[str]]:
    """Build per-tone linear calibration averages in the original sensor grid."""
    config = settings.values
    if len(session.darks) != config['burst_n'] or len(session.flats) != config['burst_n']:
        raise InputError('Dark/flat 프레임 수가 burst_n과 다릅니다.')
    if session.input_format == 'jpeg_heif' and not session.jpeg_response_locked:
        raise InputError('JPEG dark/flat에는 jpeg_response_locked: true 확인이 필요합니다.')
    identity = {'schema': 1, 'session_hash': session.sha256, 'session_id': session.session_id,
        'inputs': [path_identity(p) for p in session.darks+session.flats],
        'format': session.input_format, 'sensor': sensor.signature,
        'sample_acquisition': {key: sensor.metadata.get(key) for key in
                               ('Model','ISOSpeedRatings','ExposureTime')},
        'config_hash': settings.sha256, 'darkflat': config['darkflat'],
        'code_source_hash': source_provenance()['code_source_hash'],
        'tone': [{'x': c.x.tolist(), 'c': c.c.tolist()} for c in tone.curves] if tone else None}
    flags = ['JPEG_DARKFLAT_SHARED_TONE_ASSUMPTION', 'DARK_TONE_EXTRAPOLATION'] if tone else []

    def builder() -> DarkFlat:
        arrays, masks = [], []
        for index, path in enumerate(session.darks+session.flats):
            frame = read_sensor(path, session.input_format, config)
            if frame.signature != sensor.signature:
                raise InputError('Dark/flat과 시료의 센서/크기/색공간이 다릅니다.')
            for field in ('Model','ISOSpeedRatings','ExposureTime'):
                actual, expected = frame.metadata.get(field), sensor.metadata.get(field)
                if actual is not None and expected is not None and actual != expected:
                    raise InputError(f'Dark/flat 촬영 조건 불일치: {field}')
            if session.input_format == 'jpeg_heif':
                # Zero is expected in a dark exposure; only high clipping invalidates it.
                high = (frame.preview >= config['linearize']['sat_hi']).any(axis=-1)
                mask = high if index < len(session.darks) else frame.saturated
            else:
                # Read noise can fall below black in dark frames; retain signed values.
                mask = frame.saturated
            arrays.append(apply_tone(frame.rgb, tone) if tone else frame.rgb)
            masks.append(mask)
        n = len(session.darks)
        return build_darkflat(arrays[:n], arrays[n:], masks, config['burst_n'],
                              config['darkflat']['flat_blur_sigma_px'],
                              config['darkflat']['denominator_min'])

    return cached_darkflat(cache, identity, builder), flags


@dataclass(frozen=True)
class PreparedFrame:
    """Registered linear data, source geometry, patch QC, and processing audit."""

    sensor: SensorFrame
    geometry: Geometry
    rgb: np.ndarray
    saturated: np.ndarray
    valid: np.ndarray
    patches: Patches
    tone: ToneModel | None
    pre_tone: np.ndarray
    noise_floor: np.ndarray
    flags: tuple[str, ...]
    darkflat_key: str


def prepare_frame(path: Path, settings: Settings, fixture: dict, reference: pd.DataFrame,
                  session: Session | None = None, cache: Path | None = None,
                  allow_chart_only: bool = True, sensor: SensorFrame | None = None) -> PreparedFrame:
    """Linearize, correct sensor shading, then rectify once for quantitative sampling."""
    config = settings.values
    input_format = session.input_format if session else config['input']['format']
    if input_format != config['input']['format']:
        raise InputError('세션과 photometry의 input.format이 다릅니다.')
    sensor = sensor if sensor is not None else read_sensor(path, input_format, config)
    flags = list(sensor.flags)
    if not config['input']['synthetic']:
        from .acquisition import acquisition_metadata_flags
        flags += acquisition_metadata_flags(sensor.metadata,config['acquisition'])
    try:
        geometry = register(sensor.preview, fixture)
    except InputError as aruco_error:
        if not config['geometry']['chart_fallback'] or not allow_chart_only:
            raise
        # Orientation hints come from the supplied, sourced reference, never built-in chart values.
        from .synth import camera_matrix
        hint = reference[['X','Y','Z']].to_numpy() @ np.linalg.inv(camera_matrix('sRGB'))
        hint = np.clip(colour.models.eotf_inverse_sRGB(np.clip(hint,0,1)),0,1)
        try:
            geometry = register_chart_fallback(sensor.preview, fixture, hint)
        except InputError as exc:
            raise InputError(f'{aruco_error}; {exc}') from exc
        flags += ['CHART_ONLY_GEOMETRY', 'ARUCO_FAILED']
    boxes = chart_boxes(fixture, config['chart']['patch_area_frac'])
    clipped = rectify_mask(sensor.saturated, geometry, fixture)
    valid = rectify(np.ones(sensor.rgb.shape[:2], np.float32), geometry, fixture) >= 1-1e-6
    valid &= ~rectify_mask(sensor.invalid, geometry, fixture)
    if geometry.scope == 'chart':
        chart_region = np.zeros(valid.shape, bool)
        for x0,y0,x1,y1 in chart_boxes(fixture, 1):
            chart_region[y0:y1,x0:x1] = True
        valid &= chart_region
    if any(not valid[y0:y1,x0:x1].all() for x0,y0,x1,y1 in boxes):
        raise InputError('색상표 샘플링 영역에 프레임 밖/유효하지 않은 화소가 있습니다.')
    pre_tone = rectify(sensor.rgb, geometry, fixture)
    initial = sample_patches(pre_tone, clipped, boxes)
    if initial.saturation.max() > 0:
        raise InputError('CHART_SATURATION: 색상표 포화 화소가 있습니다.')
    tone = None
    linear = sensor.rgb
    floor = np.zeros_like(sensor.rgb)
    if input_format == 'jpeg_heif':
        neutral = reference.neutral.to_numpy()
        tone = fit_tone(initial.rgb[neutral], reference.loc[neutral,'Y'].to_numpy())
        linear = apply_tone(sensor.rgb, tone)
        floor = quantization_floor(sensor.rgb, tone, config['roi']['quantization_floor_lsb'])
    key = ''
    if config['darkflat']['enabled']:
        if session is None or not session.darks or cache is None:
            raise InputError('Dark/flat 활성화 시 세션의 dark/flat 원본과 캐시 경로가 필요합니다.')
        model, extra_flags = calibration_model(session, sensor, tone, settings, cache)
        linear = apply_darkflat(linear, model)
        floor *= np.abs(model.gain)
        valid &= ~rectify_mask(model.invalid, geometry, fixture)
        flags += extra_flags
        key = model.key
    else:
        if session is not None and (session.darks or session.flats):
            raise InputError('세션에 dark/flat이 있지만 보정이 꺼져 있습니다. 설정을 확인하세요.')
        flags.append('DARKFLAT_DISABLED')
    corrected = rectify(linear, geometry, fixture)
    if any(not valid[y0:y1,x0:x1].all() for x0,y0,x1,y1 in boxes):
        raise InputError('색상표 패치에 유효하지 않은 dark/flat 화소가 있습니다.')
    patches = sample_patches(corrected, clipped, boxes)
    from .linear_values import nonnegative
    patch_rgb, negative_flag = nonnegative(patches.rgb, patches.noise_sd, config.get('linear_values'))
    if negative_flag:
        flags.append(negative_flag)
    patches = Patches(patch_rgb, patches.cv, patches.saturation, patches.noise_sd, patches.rgb.copy())
    return PreparedFrame(sensor, geometry, corrected, clipped, valid, patches, tone,
                         pre_tone, rectify(floor, geometry, fixture), tuple(flags), key)
