"""V0 cylinder scenes with explicit, independently retained ground truth."""

from dataclasses import dataclass
import json
from pathlib import Path

import colour
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import yaml

from .config import InputError, Settings, source_provenance, git_commit, file_hash
from .geometry import chart_boxes, dictionary
from .synth import camera_matrix, embedded_profile


@dataclass(frozen=True)
class TubeScene:
    """Clean scene, perturbed sensor image, and pixel-level truth."""

    clean: np.ndarray
    observed: np.ndarray
    labels: np.ndarray
    path_length: np.ndarray
    artifacts: np.ndarray
    chart_rgb: np.ndarray
    matrix: np.ndarray


def build_scene(values: dict, fixture: dict, samples: pd.DataFrame, seed: int) -> TubeScene:
    """Render Beer-Lambert attenuation across four cylindrical tube sections."""
    cfg = values['synth_tubes']
    required = {'slot', 'sample_id', 'role', 'concentration_uM'}
    if (not required.issubset(samples) or len(samples) != 4 or samples.isna().any().any()
            or samples.slot.duplicated().any() or samples.sample_id.duplicated().any()):
        raise InputError('합성 튜브 CSV에는 서로 다른 슬롯/시료 4개와 농도·역할이 필요합니다.')
    concentrations = samples.concentration_uM.to_numpy(float)
    if not np.isfinite(concentrations).all() or (concentrations < 0).any():
        raise InputError('합성 농도는 유한한 비음수여야 합니다.')
    if cfg['temperature_K'] <= 0 or cfg['reference_temperature_K'] <= 0:
        raise InputError('합성 색온도는 양수여야 합니다.')
    for name in ('exposure', 'vignette', 'dark_offset', 'gaussian_sd', 'poisson_peak',
                 'highlight_fraction', 'bubble_fraction', 'saturation_fraction'):
        if not np.isfinite(cfg[name]) or cfg[name] < 0:
            raise InputError(f'잘못된 합성 옵션: {name}')
    if any(cfg[k] > 1 for k in ('vignette', 'highlight_fraction', 'bubble_fraction', 'saturation_fraction')):
        raise InputError('합성 비율은 0–1이어야 합니다.')
    rng = np.random.default_rng(seed)
    height, width = fixture['canvas']['height'], fixture['canvas']['width']
    yy, xx = np.indices((height, width))
    clean = np.full((height, width, 3), cfg['background'], dtype=float)
    labels = np.zeros((height, width), dtype=np.uint8)
    lengths = np.zeros((height, width))
    artifacts = np.zeros((height, width), dtype=np.uint8)
    matrix = camera_matrix(values['synth']['color_space'])
    camera = np.asarray(cfg['camera_response'], dtype=float)
    if camera.shape != (3, 3) or not np.isfinite(camera).all() or abs(np.linalg.det(camera)) < 1e-9:
        raise InputError('합성 카메라 응답은 가역 3×3 행렬이어야 합니다.')
    # Row-vector camera response; known XYZ remains tied to the original scene.
    matrix = np.linalg.solve(camera, matrix)
    patch_count = fixture['chart']['rows'] * fixture['chart']['cols']
    chart_rng = np.random.default_rng(values['synth']['seed'])
    patches = chart_rng.uniform(values['synth']['color_rgb_min'], values['synth']['color_rgb_max'], (patch_count, 3))
    patches[-6:] = np.asarray(values['synth']['neutral_y'])[:, None]
    for rgb, box in zip(patches, chart_boxes(fixture, 1.0)):
        x0, y0, x1, y1 = box
        clean[y0:y1, x0:x1] = rgb
    geometry = cfg['geometry']
    if len(geometry['centers_x']) != 4 or geometry['radius'] <= 0:
        raise InputError('합성 기하는 양의 반지름과 중심 4개가 필요합니다.')
    radius = geometry['radius']
    for index, (center, concentration) in enumerate(zip(geometry['centers_x'], concentrations), 1):
        path = 2 * np.sqrt(np.maximum(0, radius**2 - (xx-center)**2))
        mask = (abs(xx-center) < radius) & (yy >= geometry['top']) & (yy < geometry['bottom'])
        if not mask.any() or np.any(labels[mask]):
            raise InputError('합성 튜브가 비어 있거나 겹칩니다.')
        lengths[mask] = path[mask]
        labels[mask] = index
        attenuation = np.exp(-concentration * path[mask, None] / (2*radius)
                             * np.asarray(cfg['absorption_per_uM']))
        clean[mask] = np.asarray(cfg['base_rgb']) * attenuation
    clean = clean @ camera
    patches = patches @ camera
    observed = clean.copy()
    # Library blackbody spectra supply a reproducible colour-temperature perturbation.
    whites = []
    for temperature in (cfg['temperature_K'], cfg['reference_temperature_K']):
        xyz = colour.sd_to_XYZ(colour.sd_blackbody(temperature))
        whites.append((xyz / xyz[1]) @ np.linalg.inv(matrix))
    gain = whites[0] / whites[1]
    if not np.isfinite(gain).all() or (gain <= 0).any():
        raise InputError('설정한 색온도를 합성 카메라 RGB로 표현할 수 없습니다.')
    radial = ((xx-width/2)/(width/2))**2 + ((yy-height/2)/(height/2))**2
    observed *= cfg['exposure'] * gain * (1-cfg['vignette']*radial[..., None]/2)
    observed += cfg['dark_offset']
    if cfg['poisson_peak'] > 0:
        observed = rng.poisson(np.maximum(observed, 0)*cfg['poisson_peak'])/cfg['poisson_peak']
    observed += rng.normal(0, cfg['gaussian_sd'], observed.shape)
    for index in range(1, 5):
        locations = np.flatnonzero(labels == index)
        for code, name, value in ((1, 'highlight_fraction', cfg['highlight_rgb']),
                                  (2, 'bubble_fraction', cfg['bubble_rgb']),
                                  (3, 'saturation_fraction', [1, 1, 1])):
            count = int(len(locations)*cfg[name])
            selected = rng.choice(locations, count, replace=False)
            observed.reshape(-1, 3)[selected] = value
            artifacts.ravel()[selected] = code
    return TubeScene(clean, observed, labels, lengths, artifacts, patches, matrix)


def generate_tubes(output: Path, settings: Settings, fixture: dict, samples_path: Path,
                   raw: bool = False) -> Path:
    """Save a JPEG burst, optional Bayer data, truth arrays, and provenance."""
    from copy import deepcopy
    values = deepcopy(settings.values)
    values['frozen'] = False
    values['input'].update(synthetic=True, dataset='synthetic')
    samples = pd.read_csv(samples_path)
    output.mkdir(parents=True, exist_ok=True)
    cfg = values['synth_tubes']
    if not 0 <= cfg['raw_black'] < cfg['raw_white'] <= 65535:
        raise InputError('합성 RAW 레벨은 0 ≤ black < white ≤ 65535여야 합니다.')
    values['chart']['reference_csv'] = 'reference.csv'
    truth_rows = []
    for frame in range(values['burst_n']):
        scene = build_scene(values, fixture, samples, values['synth']['seed']+frame)
        linear = np.clip(scene.observed, 0, 1)**values['synth']['tone_power']
        mean = linear.mean(axis=-1, keepdims=True)
        linear = np.clip(mean + values['synth']['saturation_gain']*(linear-mean), 0, 1)
        encoded = np.where(linear <= .0031308, 12.92*linear, 1.055*linear**(1/2.4)-.055)
        rgb = np.rint(encoded*255).astype(np.uint8)
        aruco = fixture['aruco']
        for marker_id, (cx, cy) in zip(aruco['ids'], aruco['centers']):
            size = aruco['marker_size']
            marker = cv2.aruco.generateImageMarker(dictionary(aruco), marker_id, size)
            rgb[int(cy-size/2):int(cy+size/2), int(cx-size/2):int(cx+size/2)] = marker[..., None]
        stem = f'tubes_{frame+1:03d}'
        Image.fromarray(rgb).save(output/f'{stem}.jpg', quality=values['synth']['jpeg_quality'],
                                 subsampling=0, icc_profile=embedded_profile(values['synth']['color_space']))
        raw_linear = scene.observed.copy()
        for marker_id, (cx, cy) in zip(aruco['ids'], aruco['centers']):
            size = aruco['marker_size']
            marker = cv2.aruco.generateImageMarker(dictionary(aruco), marker_id, size)/255
            raw_linear[int(cy-size/2):int(cy+size/2), int(cx-size/2):int(cx+size/2)] = marker[..., None]
        np.savez_compressed(output/f'{stem}_truth.npz', clean=scene.clean, observed=scene.observed,
                            raw_linear=raw_linear,
                            labels=scene.labels, path_length=scene.path_length,
                            artifacts=scene.artifacts, chart_rgb=scene.chart_rgb,
                            chart_xyz=scene.chart_rgb @ scene.matrix, camera_matrix=scene.matrix)
        if frame == 0:
            xyz = scene.chart_rgb @ scene.matrix
            pd.DataFrame({'patch_id': np.arange(len(xyz)), 'X': xyz[:,0], 'Y': xyz[:,1],
                'Z': xyz[:,2], 'neutral': np.arange(len(xyz)) >= len(xyz)-6,
                'source': 'SYNTHETIC_V0_NOT_COLORCHECKER', 'edition': 'tube-v1',
                'white_point': 'D50', 'observer': '2deg', 'synthetic': True}).to_csv(output/'reference.csv', index=False)
        if raw:
            sensor = np.empty(scene.labels.shape, dtype=np.uint16)
            channels = ((0, 1), (1, 2))
            for row in range(2):
                for col in range(2):
                    signal = np.clip(raw_linear[row::2, col::2, channels[row][col]], 0, 1)
                    sensor[row::2, col::2] = np.rint(cfg['raw_black'] + signal*(cfg['raw_white']-cfg['raw_black']))
            np.save(output/f'{stem}.npy', sensor)
            (output/f'{stem}.json').write_text(json.dumps({'pattern': [['R','G'],['G','B']],
                'black': [[cfg['raw_black']]*2]*2, 'white': [[cfg['raw_white']]*2]*2,
                'synthetic': True}), encoding='utf-8')
        for index, sample in enumerate(samples.to_dict('records'), 1):
            xyz = scene.clean[scene.labels == index].mean(axis=0) @ scene.matrix
            truth_rows.append({**sample, 'frame': frame+1, 'X': xyz[0], 'Y': xyz[1], 'Z': xyz[2]})
    samples.to_csv(output/'samples.csv', index=False)
    pd.DataFrame(truth_rows).to_csv(output/'tube_truth.csv', index=False)
    (output/'photometry.yaml').write_text(yaml.safe_dump(values, allow_unicode=True, sort_keys=False), encoding='utf-8')
    (output/'fixture.yaml').write_text(yaml.safe_dump(fixture), encoding='utf-8')
    (output/'provenance.json').write_text(json.dumps({'synthetic': True, 'stage': 'MILESTONE_1_V0',
        'source_config_hash': settings.sha256, 'code_commit': git_commit(settings.path.parent),
        'config_hash': file_hash(output/'photometry.yaml'),
        'fixture_hash': file_hash(output/'fixture.yaml'), 'samples_hash': file_hash(samples_path),
        'reference_hash': file_hash(output/'reference.csv'),
        **source_provenance(), 'note': 'Cylinder-section truth; no tube detection or concentration inference.'},
        ensure_ascii=False, indent=2), encoding='utf-8')
    return output
