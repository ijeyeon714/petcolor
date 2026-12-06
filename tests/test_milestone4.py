"""M4 analytical geometry, robust estimation, rotation and full session regressions."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from colorimetry.config import InputError,load_settings
from colorimetry.tubes import detect_tube
from colorimetry.roi import extract_roi,fit_profile
from colorimetry.tube_report import summarize_tubes,run_tubes,load_tube_layout

ROOT = Path(__file__).resolve().parents[1]


def scene(slope=0, cone=False):
    image = np.full((220,160,3),.8)
    yy,xx = np.indices(image.shape[:2])
    radius = np.full(yy.shape,40.)
    if cone:
        radius = np.where(yy > 150,np.maximum(0,40-(yy-150)),radius)
    mask = (abs(xx-(80+slope*(yy-110))) < radius) & (yy >= 25) & (yy < 195)
    image[mask] = [.3,.4,.5]
    return image,np.ones(image.shape[:2],bool)


@pytest.mark.parametrize('slope,cone',[(0,False),(.1,False),(0,True)])
def test_geometry(config,slope,cone):
    image,valid = scene(slope,cone)
    tube = detect_tube(image,valid,[0,0,160,220],config['tubes'])
    assert abs(tube.slope-slope) < .01
    assert abs(tube.diameter-80) < 3
    assert abs(tube.top-25) < 3
    assert tube.rows.min() > 25
    assert tube.rows.max() < (156 if cone else 195)
    assert 26 <= np.median(tube.roi.sum(1)[tube.rows]) <= 30


def test_geometry_failure(config):
    image,valid = scene()
    with pytest.raises(InputError): detect_tube(np.ones_like(image),valid,[0,0,160,220],config['tubes'])
    with pytest.raises(InputError): detect_tube(image,valid,[-1,0,160,220],config['tubes'])
    image,valid = scene(.3)
    with pytest.raises(InputError): detect_tube(image,valid,[0,0,160,220],config['tubes'])
    image,valid = scene(); valid[100,80] = False
    with pytest.raises(InputError): detect_tube(image,valid,[0,0,160,220],config['tubes'])


def test_meniscus_inside_parallel_walls(config):
    image,valid = scene()
    image[25:65,42:119] = .7
    tube = detect_tube(image,valid,[0,0,160,220],config['tubes'])
    assert 62 <= tube.top <= 68
    assert tube.rows.min() > 65


def test_roi_rejection_and_se(config):
    rng = np.random.default_rng(19)
    image = np.array([.2,.4,.6])+rng.normal(0,.001,(100,100,3))
    roi = np.ones((100,100),bool)
    estimate = extract_roi(image,~roi,roi,roi,config['roi'])
    assert (estimate.standard_error > 0).all()
    np.testing.assert_allclose(estimate.rgb,[.2,.4,.6],atol=5e-5)
    assert estimate.standard_error.max() < 2e-5
    with pytest.raises(InputError): extract_roi(image,roi,roi,roi,config['roi'])


def test_rotation_layout_guards(tmp_path,fixture,config):
    from colorimetry.preprocess import Session
    paths = tuple((tmp_path/f'{i}.jpg').resolve() for i in range(6))
    session = Session(tmp_path/'s.yaml','rotation',paths,(),(),'jpeg_heif',True,'test')
    config['tubes']['rotation_enabled'] = True
    rows = [dict(image=str(p),slot=s['id'],sample_id=f"s{s['id']}",direction=str(i//2*120))
            for i,p in enumerate(paths) for s in fixture['slots']]
    path = tmp_path/'layout.csv'; pd.DataFrame(rows).to_csv(path,index=False)
    result = load_tube_layout(path,session,fixture,config['tubes'],2)
    assert len(result) == 24
    rows[0]['direction']='bad'; pd.DataFrame(rows).to_csv(path,index=False)
    with pytest.raises(InputError): load_tube_layout(path,session,fixture,config['tubes'],2)


@pytest.mark.parametrize('estimator',['trimmed_mean_20','median'])
def test_cleaning_truth_and_components(config,estimator):
    image = np.full((100,100,3),[.2,.4,.6]); roi = np.ones((100,100),bool)
    image[10:15,10:15] = .95
    image[30:35,30:35] = .02
    sat = np.zeros_like(roi); sat[50:52,50:52] = True
    image[70,70] = np.nan
    config['roi']['estimator'] = estimator
    result = extract_roi(image,sat,roi,roi,config['roi'])
    np.testing.assert_allclose(result.rgb,[.2,.4,.6],atol=1e-12)
    assert result.labels[11,11] == 3 and result.labels[31,31] == 4
    assert result.labels[50,50] == 1 and result.labels[70,70] == 2
    assert result.bubble_components == 1
    assert result.mask_fraction == 55/10000
    assert np.isfinite(result.standard_error).all()


def test_profile_truth(config):
    image,valid = scene()
    tube = detect_tube(image,valid,[0,0,160,220],config['tubes'])
    coef = np.array([.004,.002,.001]); incident = [.8,.8,.8]
    for y,left,right,c in zip(tube.rows,tube.left,tube.right,tube.center):
        x = np.arange(int(left),int(right)+1)
        length = 2*np.sqrt(np.maximum(0,((right-left)/2)**2-(x-c)**2))
        image[y,x] = incident*np.exp(-length[:,None]*coef)
    result = fit_profile(image,valid,~valid,tube,incident)
    np.testing.assert_allclose(result['coefficient_per_pixel'],coef,atol=1e-12)
    assert max(result['rmse']) < 1e-12


def test_rotation_linear_mean_and_failed_burst():
    rows = []
    for d,scale in [('0',1),('120',1.1),('240',1.2)]:
        for delta in [0,.01]:
            rgb = np.array([.2,.3,.4])*scale+delta
            rows.append(dict(sample_id='A',direction=d,qc_status='pass',**dict(zip(['R','G','B'],rgb)),**dict(zip(['X','Y','Z'],rgb))))
    table = pd.DataFrame(rows)
    directions,differences = summarize_tubes(table,2,True)
    assert len(differences) == 3 and (differences.de00 > 0).all()
    np.testing.assert_allclose(directions.iloc[0][['X','Y','Z']].to_numpy(float),[.205,.305,.405])
    table.loc[0,'qc_status'] = 'reject'
    directions,differences = summarize_tubes(table,2,True)
    assert directions.iloc[0].qc_status == 'reject'
    assert differences.qc_status.eq('reject').sum() == 2


@pytest.mark.parametrize('selected_model',['auto','M1'])
def test_m3_unavailable_optional_candidate(config,selected_model):
    from colorimetry.colormodel import select_model,model_audit
    from colorimetry.synth import camera_matrix
    rgb = np.tile([[.2,.3,.4],[.4,.2,.1],[.1,.5,.2]],(8,1))
    xyz = rgb@camera_matrix('sRGB')
    ref = pd.DataFrame(xyz,columns=['X','Y','Z']); ref['neutral']=False; ref['patch_id']=range(24)
    config['colormodel']['model']=selected_model
    model,candidates = select_model(rgb,ref,config['colormodel'],dataset='Colorimetric-CC')
    assert model.name == 'M1' and candidates['M2'] is None
    assert model_audit(model,candidates,rgb,model)['m2_status'] == 'FIT_FAILED'
    config['colormodel']['model']='M2'
    with pytest.raises(InputError): select_model(rgb,ref,config['colormodel'],dataset='Colorimetric-CC')


@pytest.mark.parametrize('selected_model',['auto','M1'])
def test_m3_failed_m2_csv_fields_are_empty(dataset,tmp_path,monkeypatch,selected_model):
    """Exercise real M1 fitting/report writing while only M2 fitting fails."""
    import csv
    import yaml
    import colorimetry.colormodel as cm
    from colorimetry.preprocess import load_session
    from colorimetry.preprocess_report import run_preprocess

    settings = load_settings(dataset.config)
    values = settings.values
    values['burst_n'] = 1
    values['colormodel']['model'] = selected_model
    values['input']['dataset'] = 'Colorimetric-CC'
    values['chart']['reference_csv'] = str(
        (settings.path.parent/values['chart']['reference_csv']).resolve())
    config_path = tmp_path/'photometry.yaml'
    config_path.write_text(yaml.safe_dump(values),encoding='utf-8')
    session_path = tmp_path/'session.yaml'
    session_path.write_text(yaml.safe_dump(dict(
        session_id='M2_FAILURE_CSV',synthetic=True,input_format='jpeg_heif',
        images=[str(dataset.images[0].resolve())])),encoding='utf-8')

    original_fit = cm.fit_model
    calls = []
    def fail_only_m2(rgb,xyz,weights,name,nonlinear):
        calls.append(name)
        if name == 'M2':
            raise InputError('Injected M2 fitting failure')
        return original_fit(rgb,xyz,weights,name,nonlinear)
    monkeypatch.setattr(cm,'fit_model',fail_only_m2)
    output = tmp_path/'report'
    result = run_preprocess(load_session(session_path,True),load_settings(config_path),
                            load_settings(dataset.fixture),output,
                            dict(status='SYNTHETIC',warnings=[]))
    assert calls == ['M1','M2']
    assert len(result) == 1 and not result.qc_status.eq('reject').any()

    # Read raw CSV strings: pandas NaN parsing alone cannot distinguish an empty
    # field from literal "NaN"/"None" or a placeholder written by the reporter.
    with (output/'frames.csv').open(encoding='utf-8',newline='') as stream:
        frames = list(csv.DictReader(stream))
    assert len(frames) == 1
    frame = frames[0]
    assert frame['color_model'] == 'M1' and frame['m2_status'] == 'FIT_FAILED'
    assert frame['qc_status'] != 'reject' and frame['qc_reason'] == ''
    with (output/'qc_log.csv').open(encoding='utf-8',newline='') as stream:
        qc = list(csv.DictReader(stream))
    assert len(qc) == 1 and qc[0]['m2_status'] == 'FIT_FAILED'
    assert qc[0]['qc_status'] != 'reject'
    assert frame['m2_matrix'] == '' and frame['m2_cv_de00'] == ''
    assert frame['m1_matrix'] and frame['color_matrix']
    assert np.isfinite(float(frame['m1_cv_de00']))
    with (output/'patches.csv').open(encoding='utf-8',newline='') as stream:
        patches = list(csv.DictReader(stream))
    assert len(patches) == 24
    assert all(row['m2_lopo_de00'] == '' for row in patches)
    assert all(row['qc_status'] != 'reject' for row in patches)
    assert all(np.isfinite(float(row['m1_lopo_de00'])) for row in patches)
    assert all(row['lopo_de00'] == row['m1_lopo_de00'] for row in patches)


@pytest.mark.parametrize('input_format',['jpeg_heif','raw'])
def test_full_tube_session(tmp_path,input_format):
    from colorimetry.synth_session import generate_session
    from colorimetry.preprocess import load_session
    settings = load_settings(ROOT/'config/photometry.yaml')
    session_path = generate_session(tmp_path/'input',settings,load_settings(ROOT/'config/fixture.yaml').values,ROOT/'config/synthetic_tubes.csv',input_format)
    settings = load_settings(session_path.parent/'photometry.yaml')
    fixture = load_settings(session_path.parent/'fixture.yaml')
    session = load_session(session_path,True)
    layout = tmp_path/'layout.csv'
    log = pd.read_csv(session_path.parent/'tube_layout.csv')
    log['image'] = log.image.map(lambda name: str(session_path.parent/name))
    log.to_csv(layout,index=False)
    table = run_tubes(session,settings,fixture,layout,tmp_path/'out',dict(status='SYNTHETIC',warnings=[]))
    assert len(table) == 20
    assert not table.qc_status.eq('reject').any(), table[['slot','qc_reason']].to_string()
    assert table.m2_status.eq('available').all()
    qc = pd.read_csv(tmp_path/'out'/'qc_log.csv')
    assert len(qc) == 20 and qc.m2_status.eq('available').all()
    assert len(pd.read_csv(tmp_path/'out'/'directions.csv')) == 4
    pairs = pd.read_csv(tmp_path/'out'/'pair_differences.csv')
    assert len(pairs) == 25 and not pairs.qc_status.eq('reject').any()
    assert set(pairs.pair) == {'active-neg','active-heat','heat-neg'}
    assert pairs.loc[pairs.primary,'pair'].eq('active-neg').all()
    assert np.isfinite(pairs[['de00','deltaA_rgb_R','deltaA_xyz_Y','multichannel_deltaA_l2']]).all().all()
    assert table.loc[table.role.str.startswith('control_'),'flags'].str.contains('control_reused').all()
    assert np.isfinite(table[['slot_x','slot_y','L_star','reaction_elapsed_h','post_indicator_s','evap_frac']]).all().all()
    assert len(pd.read_csv(tmp_path/'out'/'burst_pair_differences.csv')) == 5
    assert (tmp_path/'out'/'000_tube_overlay.png').exists()
    assert not (tmp_path/'out'/'preprocess'/'burst_linear.npz').exists()
    from scipy.stats import trim_mean
    with np.load(session_path.parent/'tubes_001_truth.npz') as truth, np.load(tmp_path/'out'/'000_tube_masks.npz') as masks:
        expected_xyz = {}
        for row in table.iloc[:4].itertuples():
            roi = masks[str(row.slot)+'_roi']
            expected = trim_mean(truth['clean'][roi],.2,axis=0)@truth['camera_matrix']
            np.testing.assert_allclose([row.X,row.Y,row.Z],expected,atol=.015)
            expected_xyz[row.slot] = expected
        for pair in pairs[pairs.image.eq(str(session.images[0]))].itertuples():
            expected_delta = -np.log10(expected_xyz[pair.active_slot]/expected_xyz[pair.control_slot])
            np.testing.assert_allclose([pair.deltaA_xyz_X,pair.deltaA_xyz_Y,pair.deltaA_xyz_Z],
                                       expected_delta,atol=.03 if input_format == 'jpeg_heif' else .002)
    bad = pd.read_csv(layout).iloc[:-1]; bad.to_csv(layout,index=False)
    with pytest.raises(InputError): load_tube_layout(layout,session,fixture.values,settings.values['tubes'],5)
