"""Selection-stage restrictions and stable per-frame M2 failures."""
import csv
import numpy as np
import pytest
import yaml

from colorimetry.colormodel import features, select_model, validate_model_stage
from colorimetry.config import InputError, load_settings, validate_photometry


@pytest.mark.parametrize('dataset',['composition','synthetic','calibration','timeseries','Validation','lay',None])
def test_auto_restricted_to_colorimetric_cc(config,dataset):
    config['colormodel']['model']='auto'
    config['input']['dataset']=dataset
    with pytest.raises(InputError,match='AUTO_MODEL_REQUIRES_COLORIMETRIC_CC'):
        validate_photometry(config)
    with pytest.raises(InputError,match='AUTO_MODEL_REQUIRES_COLORIMETRIC_CC'):
        select_model(None,None,config['colormodel'],dataset=dataset)


def test_cc_auto_allowed_but_measurement_and_freeze_require_fixed_model(config,fixture,tmp_path):
    from colorimetry.tube_report import run_tubes
    from colorimetry.provenance import freeze
    config['colormodel']['model']='auto'
    config['input'].update(dataset='Colorimetric-CC',synthetic=True)
    validate_photometry(config)
    validate_model_stage(config['colormodel'],'Colorimetric-CC')
    cp,fp = tmp_path/'config.yaml',tmp_path/'fixture.yaml'
    cp.write_text(yaml.safe_dump(config),encoding='utf-8')
    fp.write_text(yaml.safe_dump(fixture),encoding='utf-8')
    with pytest.raises(InputError,match='AUTO_MODEL_REQUIRES_COLORIMETRIC_CC'):
        run_tubes(None,load_settings(cp),load_settings(fp),None,tmp_path/'out',{})
    with pytest.raises(InputError,match='AUTO_MODEL_REQUIRES_COLORIMETRIC_CC'):
        freeze(cp,fp,'analysis','test cannot freeze auto')
    for model in ['M1','M2']:
        config['colormodel']['model']=model
        validate_model_stage(config['colormodel'],'timeseries',measurement=True)


def test_m2_zero_features_are_finite_and_exact():
    rgb=np.array([[0,0,0],[0,4,9],[4,0,9],[4,9,0]],float)
    expected=np.array([[0,0,0,0,0,0],[0,4,9,0,6,0],
                       [4,0,9,0,0,6],[4,9,0,6,0,0]],float)
    with np.errstate(all='raise'):
        np.testing.assert_array_equal(features(rgb,'M2'),expected)
    np.testing.assert_array_equal(rgb,expected[:,:3])


@pytest.mark.parametrize('bad',[-1e-15,-1.,np.nan,np.inf,-np.inf])
def test_m2_invalid_linear_values_rejected_without_clipping(bad):
    rgb=np.array([[bad,.2,.3]])
    with np.errstate(all='raise'), pytest.raises(InputError):
        features(rgb,'M2')
    if np.isfinite(bad):
        assert rgb[0,0] == bad


@pytest.mark.parametrize('failure',['rank','negative','zero_rank'])
def test_fixed_m2_rejects_failed_frame_and_continues_csv(dataset,tmp_path,monkeypatch,failure):
    import colorimetry.colormodel as cm
    from colorimetry.preprocess import load_session
    from colorimetry.preprocess_report import run_preprocess
    settings=load_settings(dataset.config)
    config=settings.values
    config['colormodel']['model']='M2'
    config['input']['dataset']='timeseries'
    config['burst_n']=2
    config['qc'].update(chart_mean_de00_max=100,chart_neutral_de00_max=100)
    path=tmp_path/'session.yaml'
    path.write_text(yaml.safe_dump(dict(session_id='M2_FIXED',synthetic=True,
        input_format='jpeg_heif',images=[str(p.resolve()) for p in dataset.images[:2]])),encoding='utf-8')
    original=cm.fit_model
    calls=[]
    def fail_first_m2(rgb,xyz,weights,name,nonlinear):
        calls.append(name)
        if name == 'M2' and calls.count('M2') == 1:
            rgb=rgb.copy()
            if failure == 'rank':
                rgb[:]=.2
            elif failure == 'zero_rank':
                rgb[:]=0
            else:
                rgb[0,0]=-1e-12
        return original(rgb,xyz,weights,name,nonlinear)
    monkeypatch.setattr(cm,'fit_model',fail_first_m2)
    output=tmp_path/'out'
    run_preprocess(load_session(path,True),settings,load_settings(dataset.fixture),output,
                   dict(status='SYNTHETIC',warnings=[]))
    assert calls == ['M1','M2','M1','M2']
    def read(name):
        with (output/name).open(encoding='utf-8',newline='') as stream:
            return list(csv.DictReader(stream))
    frames=read('frames.csv'); qc=read('qc_log.csv'); patches=read('patches.csv')
    assert len(frames) == len(qc) == 2 and len(patches) == 48
    for table in (frames,qc):
        assert table[0]['qc_status'] == 'reject'
        assert table[0]['qc_reason'].startswith('M2_FIT_FAILED:')
        assert table[0]['m2_status'] == 'FIT_FAILED'
        assert table[0]['model_fit_error']
        assert table[1]['qc_status'] != 'reject'
        assert table[1]['m2_status'] == 'available'
    assert frames[0]['color_model'] == frames[0]['color_matrix'] == ''
    assert frames[0]['m2_matrix'] == frames[0]['m2_cv_de00'] == ''
    assert frames[1]['color_model'] == 'M2'
    assert 'SESSION_START_MODEL_UNAVAILABLE' in frames[1]['flags']
    assert all(p['m2_status']=='FIT_FAILED' and p['m2_lopo_de00']=='' for p in patches[:24])
    assert not (output/'burst_linear.npz').exists()
