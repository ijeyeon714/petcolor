"""Numerical preprocessing truth, cache invalidation, and session QC boundaries."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from colorimetry.cli import app
from colorimetry.config import InputError
from colorimetry.darkflat import build_darkflat, apply_darkflat, cached_darkflat
from colorimetry.geometry import Geometry, rectify_mask
from colorimetry.linearize import raw_superpixel, LinearFrame, average_burst
from colorimetry.raw_io import RawFrame
from colorimetry.preprocess import load_session
from colorimetry.config import load_settings, load_reference


@pytest.mark.parametrize('pattern', [np.array([['R','G'],['G','B']]), np.array([['B','G'],['G','R']]),
                                    np.array([['G','R'],['B','G']]), np.array([['G','B'],['R','G']])])
def test_raw_superpixel_cfa_and_levels(pattern):
    black = np.array([[10,20],[30,40]])
    white = np.array([[1010,2020],[3030,4040]])
    values = {'R': .2, 'G': .4, 'B': .6}
    mosaic = np.empty((4,6))
    for y in range(2):
        for x in range(2):
            mosaic[y::2,x::2] = black[y,x]+values[pattern[y,x]]*(white[y,x]-black[y,x])
    frame = RawFrame(mosaic, pattern, black, white, {})
    result = raw_superpixel(frame, .98)
    np.testing.assert_allclose(result.rgb, np.broadcast_to([.2,.4,.6], (2,3,3)))
    assert not result.saturated.any() and not result.invalid.any()
    mosaic[0,0] = .98*white[0,0]
    assert raw_superpixel(frame, .98).saturated[0,0]
    mosaic[0,0] = black[0,0]-1
    assert raw_superpixel(frame, .98).invalid[0,0]
    with pytest.raises(InputError, match='2의 배수'):
        raw_superpixel(RawFrame(mosaic[:3], pattern, black, white, {}), .98)


def test_burst_sd_union_and_count():
    frames = [LinearFrame(np.full((3,4,3), value, dtype=float), np.zeros((3,4),bool),
                          np.zeros((3,4),bool)) for value in range(5)]
    result = average_burst(frames,5)
    np.testing.assert_array_equal(result.mean, 2)
    np.testing.assert_allclose(result.sd, np.sqrt(2.5))
    frames[0].saturated[1,1] = True
    assert np.isnan(average_burst(frames,5).mean[1,1]).all()
    with pytest.raises(InputError):
        average_burst(frames[:4],5)


def test_darkflat_equation_and_vignette_recovery():
    yy,xx = np.indices((20,24))
    shading = (1-.3*(xx/23)**2-.1*(yy/19)**2)[...,None]*np.array([1,.9,.8])
    dark = np.full((20,24,3), .02)
    flat = .7*shading+dark
    signal = np.array([.3,.4,.5])*shading+dark
    model = build_darkflat([dark]*5,[flat]*5,[np.zeros((20,24),bool)]*10,5,0,1e-6)
    corrected = apply_darkflat(signal,model)
    truth = np.array([.3,.4,.5])*shading.mean(axis=(0,1))
    np.testing.assert_allclose(corrected, np.broadcast_to(truth,signal.shape),atol=1e-14)
    assert corrected.std(axis=(0,1)).max() < 1e-14
    assert signal.std(axis=(0,1)).min() > .01
    np.testing.assert_allclose(model.dark_sd,0,atol=1e-16)


def test_flat_smoothing_channels_and_bad_denominator():
    dark = np.zeros((15,15,3))
    flat = np.broadcast_to([.2,.4,.8],dark.shape).copy()
    flat[7,7] += .1
    masks = [np.zeros((15,15),bool)]*10
    model = build_darkflat([dark]*5,[flat]*5,masks,5,2,1e-6)
    assert model.flat[7,7,0] < flat[7,7,0]
    np.testing.assert_allclose(model.flat[...,2]-model.flat[...,0],.6)
    bad = flat.copy()
    bad[0,0] = 0
    model = build_darkflat([dark]*5,[bad]*5,masks,5,1,1e-6)
    assert model.invalid[0,0]
    with pytest.raises(InputError):
        build_darkflat([dark]*5,[dark]*5,masks,5,1,1e-6)
    with pytest.raises(InputError):
        build_darkflat([dark]*4,[flat]*5,masks,5,1,1e-6)


def test_cache_content_identity_and_tampering(tmp_path):
    dark,flat = np.zeros((3,4,3)), np.ones((3,4,3))*.5
    calls = []
    def builder():
        calls.append(1)
        return build_darkflat([dark]*5,[flat]*5,[np.zeros((3,4),bool)]*10,5,0,1e-6)
    first = cached_darkflat(tmp_path, {'source':'a'}, builder)
    second = cached_darkflat(tmp_path, {'source':'a'}, builder)
    assert first.key == second.key and len(calls) == 1
    assert cached_darkflat(tmp_path, {'source':'b'},builder).key != first.key
    (tmp_path/f'{first.key}.npz').write_bytes(b'corrupt')
    with pytest.raises(InputError, match='무결성'):
        cached_darkflat(tmp_path, {'source':'a'}, builder)


def test_fractional_warp_propagates_bad_neighbours():
    fixture = {'canvas': {'width':5,'height':5}}
    mask = np.zeros((5,5),bool)
    mask[2,2] = True
    h = np.array([[1,0,.5],[0,1,.5],[0,0,1]],float)
    result = rectify_mask(mask,Geometry(h,np.empty((0,2))),fixture)
    assert result.sum() == 4


def test_session_duplicate_guard(dataset,tmp_path):
    path = tmp_path/'session.yaml'
    path.write_text(yaml.safe_dump({'session_id':'S01','synthetic':True,'input_format':'jpeg_heif',
        'images':[str(dataset.images[0])], 'dark':[str(dataset.images[0])],
        'flat':[str(dataset.images[1])]}), encoding='utf-8')
    with pytest.raises(InputError, match='중복'):
        load_session(path,True)


def test_preprocess_cli_burst_and_failed_rows(dataset,tmp_path):
    session = tmp_path/'session.yaml'
    values = {'session_id':'S01', 'synthetic':True, 'input_format':'jpeg_heif',
              'images':[str(p) for p in dataset.images]}
    session.write_text(yaml.safe_dump(values),encoding='utf-8')
    output = tmp_path/'out'
    args = ['preprocess','--session',str(session),'--config',str(dataset.config),
            '--fixture',str(dataset.fixture),'--output',str(output)]
    result = CliRunner().invoke(app,args)
    assert result.exit_code == 0, result.output
    with np.load(output/'burst_linear.npz') as burst:
        assert burst['mean'].shape == (900,1200,3)
        assert np.isfinite(burst['mean'][350,180]).all()
        assert json.loads(str(burst['provenance']))['burst_written']
    assert len(list(output.glob('*overlay.png'))) == 5
    bad = tmp_path/'bad.jpg'
    bad.write_bytes(b'not an image')
    values['images'][0] = str(bad)
    session.write_text(yaml.safe_dump(values),encoding='utf-8')
    result = CliRunner().invoke(app,args)
    assert result.exit_code == 1, result.output
    assert not (output/'burst_linear.npz').exists()
    import pandas as pd
    assert pd.read_csv(output/'frames.csv').qc_status.eq('reject').sum() == 1


@pytest.mark.parametrize('input_format',['raw','jpeg_heif'])
def test_calibrated_session_end_to_end(config,fixture,tmp_path,input_format):
    from colorimetry.synth_session import generate_session
    from colorimetry.preprocess import prepare_frame
    config['burst_n'] = 2
    config['synth']['tone_power'] = 1
    config['synth_tubes'].update(gaussian_sd=0,poisson_peak=0,vignette=.15,dark_offset=.01)
    source = tmp_path/'source.yaml'
    source.write_text(yaml.safe_dump(config),encoding='utf-8')
    root = Path(__file__).resolve().parents[1]
    session_path = generate_session(tmp_path/'session',load_settings(source),fixture,
                                    root/'config/synthetic_tubes.csv',input_format)
    settings = load_settings(session_path.parent/'photometry.yaml')
    session = load_session(session_path,True)
    reference = load_reference(session_path.parent/'reference.csv',True,24)
    frame = prepare_frame(session.images[0],settings,fixture,reference,session,tmp_path/'cache')
    assert frame.geometry.scope == 'fixture' and frame.darkflat_key
    assert np.isfinite(frame.patches.rgb).all()
    assert (tmp_path/'cache'/f'{frame.darkflat_key}.npz').exists()
    if input_format == 'raw':
        assert frame.tone is None
        # Constant blank cylinder colour becomes spatially uniform after correction.
        region = frame.rgb[410:700,210:270]
        assert region.std(axis=(0,1)).max() < .0002
    else:
        assert 'JPEG_DARKFLAT_SHARED_TONE_ASSUMPTION' in frame.flags
        values = yaml.safe_load(session_path.read_text(encoding='utf-8'))
        values['jpeg_response_locked'] = False
        session_path.write_text(yaml.safe_dump(values),encoding='utf-8')
        with pytest.raises(InputError,match='jpeg_response_locked'):
            prepare_frame(session.images[0],settings,fixture,reference,load_session(session_path,True),tmp_path/'other')


def test_real_segmentation_fallback_and_chart_scope(config,fixture,tmp_path):
    from colorimetry.synth import generate
    from colorimetry.preprocess import prepare_frame
    from PIL import Image
    config['burst_n'] = 1
    config['synth']['noise_sd'] = 0
    fixture['chart'].update(origin_center=[360,100],pitch=[60,60],patch_size=[50,50])
    path = tmp_path/'source.yaml'
    path.write_text(yaml.safe_dump(config),encoding='utf-8')
    dataset = generate(tmp_path/'data',load_settings(path),fixture)
    with Image.open(dataset.images[0]) as image:
        rgb = np.asarray(image).copy()
        original = rgb.copy()
        # A real Classic-style board has dark separators around square patches.
        rgb[65:315,325:695] = 15
        from colorimetry.geometry import chart_boxes
        for x0,y0,x1,y1 in chart_boxes(fixture,1):
            rgb[y0:y1,x0:x1] = original[y0:y1,x0:x1]
        for x,y in fixture['aruco']['centers']:
            rgb[y-40:y+40,x-40:x+40] = 215
        target = tmp_path/'no_markers.jpg'
        Image.fromarray(rgb).save(target,quality=100,subsampling=0,icc_profile=image.info['icc_profile'])
    settings = load_settings(dataset.config)
    reference = load_reference(dataset.config.parent/'reference.csv',True,24)
    frame = prepare_frame(target,settings,fixture,reference)
    assert frame.geometry.scope == 'chart'
    assert frame.geometry.method == 'colour_checker_segmentation'
    assert not frame.valid[500,500]
    rotated = tmp_path/'portrait.jpg'
    Image.fromarray(cv2.rotate(rgb,cv2.ROTATE_90_COUNTERCLOCKWISE)).save(
        rotated,quality=100,subsampling=0,icc_profile=image.info['icc_profile'])
    portrait = prepare_frame(rotated,settings,fixture,reference)
    assert portrait.geometry.scope == 'chart'
    np.testing.assert_allclose(portrait.patches.rgb,frame.patches.rgb,atol=.012)
    with pytest.raises(InputError):
        prepare_frame(target,settings,fixture,reference,allow_chart_only=False)


def test_projective_geometry_and_patch_medians(dataset):
    from PIL import Image
    from colorimetry.geometry import register, map_points, chart_boxes
    from colorimetry.chart import sample_patches
    fixture = load_settings(dataset.fixture).values
    with Image.open(dataset.images[0]) as image:
        rgb = np.array(image)
    source = np.array([[0,0],[1199,0],[1199,899],[0,899]],np.float32)
    target = np.array([[30,15],[1170,25],[1150,875],[45,860]],np.float32)
    h = cv2.getPerspectiveTransform(source,target)
    warped = cv2.warpPerspective(rgb,h,(1200,900))
    geometry = register(warped,fixture)
    points = np.array([[330,140],[500,500],[960,700]],float)
    np.testing.assert_allclose(map_points(points,geometry),cv2.perspectiveTransform(points[None],h)[0],atol=1)
    linear = np.full((900,1200,3),.4)
    boxes = chart_boxes(fixture,.5)
    x0,y0,x1,y1 = boxes[0]
    linear[y0,x0] = .9
    patches = sample_patches(linear,np.zeros((900,1200),bool),boxes)
    np.testing.assert_allclose(patches.rgb,.4)
    assert patches.cv[0] > patches.cv[1]


def test_plate_session_uses_darkflat(dataset,tmp_path):
    from PIL import Image
    from colorimetry.pipeline import analyze, load_layout
    settings = load_settings(dataset.config)
    settings.values['burst_n'] = 2
    settings.values['darkflat'].update(enabled=True,flat_blur_sigma_px=0)
    settings.values['chart']['reference_csv'] = str(dataset.config.parent/'reference.csv')
    config_path = tmp_path/'photometry.yaml'
    config_path.write_text(yaml.safe_dump(settings.values),encoding='utf-8')
    with Image.open(dataset.images[0]) as image:
        profile = image.info['icc_profile']
    for role,level in [('dark',0),('flat',200)]:
        for i in range(2):
            Image.new('RGB',(1200,900),(level,)*3).save(tmp_path/f'{role}{i}.jpg',icc_profile=profile)
    session_path = tmp_path/'session.yaml'
    session_path.write_text(yaml.safe_dump({'session_id':'S01','synthetic':True,
        'input_format':'jpeg_heif','jpeg_response_locked':True,
        'images':[str(p) for p in dataset.images[:2]],
        'dark':['dark0.jpg','dark1.jpg'],'flat':['flat0.jpg','flat1.jpg']}),encoding='utf-8')
    fixture = load_settings(dataset.fixture).values
    result = analyze(list(dataset.images[:2]),load_layout(dataset.layout,fixture),load_settings(config_path),
                     fixture,tmp_path/'out',session=load_session(session_path,True))
    assert not result.frames.qc_status.eq('reject').any(),result.frames.to_string()
    assert result.frames.darkflat_key.str.len().eq(64).all()
    assert result.wells['flags'].str.contains('JPEG_DARKFLAT_SHARED_TONE_ASSUMPTION').all()
