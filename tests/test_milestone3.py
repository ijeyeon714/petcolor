"""Milestone 3 numerical truth and Unicode image-path regressions."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from colorimetry.colormodel import features, fit_model, select_model, model_audit, patch_weights, white_xyz
from colorimetry.config import InputError
from colorimetry.linearize import fit_tone, apply_tone, inverse_eotf
from colorimetry.image_io import decode_image
from colorimetry.synth import camera_matrix


def chart(nonlinear=False):
    rgb = np.random.default_rng(45).uniform(.04,.8,(24,3))
    rgb[-6:] = np.linspace(.05,.8,6)[:,None]
    matrix = camera_matrix('sRGB')
    if nonlinear:
        extra = np.array([[.22,-.12,.06],[-.09,.2,-.04],[.08,-.06,.17]])
        matrix = np.vstack([matrix-extra, extra])
    xyz = features(rgb,'M2' if nonlinear else 'M1')@matrix
    ref = pd.DataFrame(xyz,columns=['X','Y','Z'])
    ref['neutral'] = [False]*18+[True]*6
    ref['patch_id'] = range(24)
    return rgb, ref, matrix


@pytest.mark.parametrize('nonlinear',[False,True])
def test_model_selection_truth_and_exposure(config, nonlinear):
    rgb,ref,matrix = chart(nonlinear)
    options = config['colormodel']; options['model']='auto'
    model, candidates = select_model(rgb,ref,options,dataset="Colorimetric-CC")
    assert model.name == ('M2' if nonlinear else 'M1')
    np.testing.assert_allclose(model.matrix,matrix,atol=1e-10)
    assert model.cv_de00.max() < 1e-8
    np.testing.assert_allclose(model.predict(rgb*.7), model.predict(rgb)*.7,atol=1e-12)
    audit = model_audit(model,candidates,rgb,model)
    assert audit['session_start_de00_max'] == 0
    changed = fit_model(rgb*.9,ref[['X','Y','Z']],np.ones(24),'M2')
    assert model_audit(changed,candidates,rgb,model)['session_start_de00_mean'] > 1


def test_wls_weights_and_de00_refinement(config):
    rgb,ref,_ = chart()
    options = config['colormodel']['weights']
    options.update(indicator_patch_ids=[1,2],indicator=4)
    weights = patch_weights(ref,options)
    assert weights[1] == 4 and weights[-1] == 2
    xyz = ref[['X','Y','Z']].to_numpy(); xyz[0] += [.01,-.004,.002]
    a = fit_model(rgb,xyz,weights)
    b = fit_model(rgb,xyz,weights,nonlinear=True)
    from colorimetry.colormodel import de00
    assert np.sum(weights*de00(b.predict(rgb),xyz)**2) <= np.sum(weights*de00(a.predict(rgb),xyz)**2)+1e-8
    np.testing.assert_allclose(b.matrix.sum(0),white_xyz(),atol=1e-12)
    options['indicator'] = -1
    with pytest.raises(InputError): patch_weights(ref,options)
    with pytest.raises(InputError): fit_model(np.ones((24,3)),xyz,np.ones(24),'M2')
    with pytest.raises(InputError): features(np.array([-.1,.2,.3]),'M2')


@pytest.mark.parametrize('suffix',['jpg','heic'])
def test_korean_folder_filename(tmp_path,suffix):
    from pillow_heif import register_heif_opener
    register_heif_opener()
    folder = tmp_path/'한글 경로'/'이미지 읽기'; folder.mkdir(parents=True)
    path = folder/f'색상표 시료 01.{suffix}'
    Image.new('RGB',(40,30),(90,120,150)).save(path,quality=100)
    frame = decode_image(path)
    assert frame.rgb.shape == (30,40,3)
    np.testing.assert_allclose(frame.rgb[15,20],[90,120,150],atol=3)
    assert frame.rgb.dtype == np.uint8
    assert inverse_eotf(frame.rgb,frame.color_space).dtype == np.float64


def test_nonlinear_tone_monotonic_extrapolation():
    y = np.array([.035,.13,.28,.45,.65,.88])
    measured = y[:,None]**np.array([.8,1.1,1.35])
    model = fit_tone(measured,y)
    np.testing.assert_allclose(apply_tone(measured,model),np.repeat(y[:,None],3,axis=1))
    grid = np.repeat(np.linspace(0,1,1000)[:,None],3,axis=1)
    assert (np.diff(apply_tone(grid,model),axis=0)>=0).all()
    bad = y.copy(); bad[0]=np.nan
    with pytest.raises(InputError): fit_tone(measured,bad)


def test_session_models_drift_and_failed_start(dataset,tmp_path):
    import yaml
    from colorimetry.config import load_settings
    from colorimetry.preprocess import load_session
    from colorimetry.preprocess_report import run_preprocess
    settings = load_settings(dataset.config)
    settings.values['burst_n']=2
    settings.values['input']['dataset']='Colorimetric-CC'
    settings.values['colormodel'].update(model='auto',session_start_de00_max=0)
    settings.values['qc'].update(chart_mean_de00_max=100,chart_neutral_de00_max=100)
    session_path = tmp_path/'session.yaml'
    images = list(dataset.images[:2])
    from colorimetry.geometry import chart_boxes
    fixture_values = load_settings(dataset.fixture).values
    with Image.open(images[1]) as original:
        pixels = np.asarray(original).copy()
    x0,y0,x1,y1 = chart_boxes(fixture_values,1.0)[0]
    pixels[y0:y1,x0:x1,0] = np.minimum(pixels[y0:y1,x0:x1,0].astype(int)+15,245)
    changed = tmp_path/'변경된 색상표.jpg'
    Image.fromarray(pixels).save(changed,quality=100,subsampling=0)
    images[1] = changed
    session_path.write_text(yaml.safe_dump(dict(session_id='M3',synthetic=True,input_format='jpeg_heif',images=[str(p) for p in images])),encoding='utf-8')
    session = load_session(session_path,True)
    fixture = load_settings(dataset.fixture)
    result = run_preprocess(session,settings,fixture,tmp_path/'out',dict(status='SYNTHETIC',warnings=[]))
    assert result.iloc[0].session_start_de00_max == 0
    assert result.iloc[1].session_start_de00_max > 0
    assert 'SESSION_MODEL_DRIFT' in result.iloc[1]['flags']
    assert result.iloc[1].qc_status == 'flag'
    assert (tmp_path/'out'/'burst_linear.npz').exists()
    assert len(pd.read_csv(tmp_path/'out'/'patches.csv')) == 48
    broken = tmp_path/'실패 이미지.jpg'; broken.write_bytes(b'broken')
    session_path.write_text(yaml.safe_dump(dict(session_id='M3',synthetic=True,input_format='jpeg_heif',images=[str(broken),str(images[1])])),encoding='utf-8')
    result = run_preprocess(load_session(session_path,True),settings,fixture,tmp_path/'failed',dict(status='SYNTHETIC',warnings=[]))
    assert result.iloc[0].qc_status == 'reject'
    assert result.iloc[0].m2_status == 'NOT_ATTEMPTED'
    assert 'SESSION_START_MODEL_UNAVAILABLE' in result.iloc[1]['flags']
    assert pd.isna(result.iloc[1].session_start_de00_max)


@pytest.mark.parametrize('advantage,expected',[(.299,'M1'),(.301,'M2')])
def test_simplicity_margin(config,monkeypatch,advantage,expected):
    import colorimetry.colormodel as cm
    rgb,ref,_ = chart()
    def fake_fit(rgb,xyz,weights,name,nonlinear):
        return cm.ColorModel(np.zeros((3 if name=='M1' else 6,3)),np.full(24,1 if name=='M1' else 1-advantage),name)
    monkeypatch.setattr(cm,'fit_model',fake_fit)
    options = config['colormodel']; options['model']='auto'
    assert cm.select_model(rgb,ref,options,dataset="Colorimetric-CC")[0].name == expected
