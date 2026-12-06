"""Freeze boundaries, unprocessed RAW input, and cylinder truth tests."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import yaml
from typer.testing import CliRunner

from colorimetry.cli import app
from colorimetry.config import InputError, load_settings
from colorimetry.provenance import freeze, freeze_warnings, measurement_gate
from colorimetry.raw_io import SyntheticRawReader, RawFrame, RawPyReader
from colorimetry.synth_tubes import build_scene, generate_tubes

ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    path.write_text(yaml.safe_dump(value), encoding='utf-8')


def test_two_stage_freeze_and_drift(tmp_path, config, fixture):
    config['input']['synthetic'] = True
    cp, fp = tmp_path/'config.yaml', tmp_path/'fixture.yaml'
    write(cp, config)
    write(fp, fixture)
    with pytest.raises(InputError, match='먼저'):
        freeze(cp, fp, 'analysis', 'test')
    freeze(cp, fp, 'acquisition', 'test acquisition')
    assert 'ANALYSIS_NOT_FROZEN' in freeze_warnings(cp, fp)
    freeze(cp, fp, 'analysis', 'test analysis')
    assert freeze_warnings(cp, fp) == []
    fixture['aruco']['marker_size'] += 2
    write(fp, fixture)
    assert 'FIXTURE_CHANGED' in freeze_warnings(cp, fp)
    fixture['aruco']['marker_size'] -= 2
    write(fp, fixture)
    cp.write_text(cp.read_text(encoding='utf-8')+'\n# edit\n', encoding='utf-8')
    assert 'CONFIG_HASH_CHANGED' in freeze_warnings(cp, fp)
    current = load_settings(cp).values
    current['acquisition']['iso'] = 123
    write(cp, current)
    with pytest.raises(InputError, match='먼저'):
        freeze(cp, fp, 'analysis', 'changed')
    freeze(cp, fp, 'acquisition', 'new acquisition')
    record = json.loads(cp.with_suffix('.freeze.json').read_text(encoding='utf-8'))
    assert len(record['history']) == 3 and 'analysis' not in record
    assert not load_settings(cp).values['frozen']


def test_real_freeze_and_validation_guards(tmp_path, config, fixture):
    cp, fp = tmp_path/'config.yaml', tmp_path/'fixture.yaml'
    write(cp, config)
    write(fp, fixture)
    with pytest.raises(InputError, match='TBD'):
        freeze(cp, fp, 'acquisition', 'real')
    with pytest.raises(InputError, match='동결'):
        measurement_gate(cp, fp)
    assert measurement_gate(cp, fp, exploratory=True)['status'] == 'EXPLORATORY'
    config['input'].update(dataset='Validation', synthetic=True)
    write(cp, config)
    for exploratory, final_eval in [(True, True), (False, False)]:
        with pytest.raises(InputError, match='Validation'):
            measurement_gate(cp, fp, exploratory, final_eval)
    assert measurement_gate(cp, fp, final_eval=True)['measurement_performed'] is False
    result = CliRunner().invoke(app, ['measure', '--config', str(cp), '--fixture', str(fp), '--final-eval'])
    assert result.exit_code == 2 and '--check-only' in result.output


@pytest.mark.parametrize('suffix', ['.npy', '.tiff'])
def test_raw_reader_preserves_values(tmp_path, suffix):
    pixels = np.arange(48, dtype=np.uint16).reshape(6, 8)+512
    path = tmp_path/('sensor'+suffix)
    if suffix == '.npy':
        np.save(path, pixels)
    else:
        Image.fromarray(pixels).save(path)
    path.with_suffix('.json').write_text(json.dumps({'pattern': [['R','G'],['G','B']],
        'black': [[510,511],[512,513]], 'white': [[16383]*2]*2}), encoding='utf-8')
    frame = SyntheticRawReader().read(path)
    np.testing.assert_array_equal(frame.mosaic, pixels)
    assert frame.black[1,1] == 513
    with pytest.raises(InputError):
        RawFrame(pixels, np.array([['R','R'],['G','B']]), frame.black, frame.white, {})


def test_cylinder_truth_and_seed(config, fixture):
    cfg = config['synth_tubes']
    cfg.update(gaussian_sd=0, poisson_peak=0)
    samples = pd.read_csv(ROOT/'config/synthetic_tubes.csv')
    scene = build_scene(config, fixture, samples, 42)
    np.testing.assert_allclose(scene.observed, scene.clean, atol=1e-14)
    center, radius = cfg['geometry']['centers_x'][1], cfg['geometry']['radius']
    y = cfg['geometry']['top']+10
    assert scene.path_length[y, center] == 2*radius
    expected = np.asarray(cfg['base_rgb'])*np.exp(-20*np.asarray(cfg['absorption_per_uM']))
    np.testing.assert_allclose(scene.clean[y, center], expected @ cfg['camera_response'])
    cfg.update(gaussian_sd=.003, poisson_peak=20000, highlight_fraction=.01,
               bubble_fraction=.01, saturation_fraction=.01, temperature_K=5000,
               vignette=.1, dark_offset=.002)
    noisy = build_scene(config, fixture, samples, 17)
    same = build_scene(config, fixture, samples, 17)
    np.testing.assert_array_equal(noisy.observed, same.observed)
    assert set(np.unique(noisy.artifacts)) == {0,1,2,3}
    assert np.all(noisy.observed[noisy.artifacts == 3] == 1)
    assert not np.allclose(noisy.observed, noisy.clean)


def test_tube_export(tmp_path, config, fixture):
    config['burst_n'] = 1
    path = tmp_path/'source.yaml'
    write(path, config)
    out = generate_tubes(tmp_path/'output', load_settings(path), fixture,
                         ROOT/'config/synthetic_tubes.csv', raw=True)
    frame = SyntheticRawReader().read(out/'tubes_001.npy')
    assert frame.metadata['synthetic']
    truth = np.load(out/'tubes_001_truth.npz')
    cfg = config['synth_tubes']
    expected = np.rint(cfg['raw_black'] + np.clip(truth['raw_linear'][::2,::2,0],0,1)
                      *(cfg['raw_white']-cfg['raw_black']))
    np.testing.assert_array_equal(frame.mosaic[::2,::2], expected)
    assert len(pd.read_csv(out/'tube_truth.csv')) == 4
    assert not load_settings(out/'photometry.yaml').values['frozen']


def test_rawpy_copies_visible_sensor_without_postprocess(monkeypatch):
    import sys
    from types import SimpleNamespace

    class FakeRaw:
        raw_pattern = np.array([[0,1],[3,2]])
        raw_colors_visible = np.array([[2,3],[1,0]])
        raw_image_visible = np.array([[901,902],[903,904]], dtype=np.uint16)
        color_desc = b'RGBG'
        black_level_per_channel = [10,11,12,13]
        camera_white_level_per_channel = None
        white_level = 16383

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.raw_image_visible[:] = 0

    monkeypatch.setitem(sys.modules, 'rawpy', SimpleNamespace(imread=lambda _: FakeRaw()))
    frame = RawPyReader().read(Path('fake.dng'))
    np.testing.assert_array_equal(frame.mosaic, [[901,902],[903,904]])
    np.testing.assert_array_equal(frame.pattern, [['B','G'],['G','R']])
    np.testing.assert_array_equal(frame.black, [[12,13],[11,10]])
