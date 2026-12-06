"""Independent truth, exposure invariance, schema and serialized M5 regression tests."""
import json
from types import SimpleNamespace

import colour
import numpy as np
import pandas as pd
from PIL import Image
import pytest

from colorimetry.colormodel import ColorModel, features
from colorimetry.config import InputError, Settings, validate_photometry
from colorimetry.linear_values import nonnegative, propagated_noise
from colorimetry.metrics import representative_metrics, pair_metrics, frame_differences, absorbance
from colorimetry.slots import ROLES, parse_label, validate_log
from colorimetry.tube_report import summarize_tubes, run_tubes


OPTIONS = dict(label_year=2026, experiment_codes={'TS':'Time series'},
               condition_codes={'ACT':'Active','NEG':'Negative','HEAT':'Heat'})


def log_row(**changes):
    row = dict(image='frame1',slot=1,sample_id='A',direction='0',role='sample',
               label='1017-TS-ACT-06-2',container_id='tube-A',mass_before_g=10.,mass_after_g=9.8,
               enzyme_added_at='2026-10-17T09:05:00+09:00',buffer_added_at='2026-10-17T09:00:00+09:00',
               incubator_position='B2',aliquot_at='2026-10-17T15:00:00+09:00',
               indicator_added_at='2026-10-17T15:01:00+09:00',captured_at='2026-10-17T15:01:30+09:00',
               sample_temperature_c='',room_temperature_c=23.)
    return {**row,**changes}


def test_enzyme_free_standard_uses_actual_buffer_time_and_sample_still_requires_enzyme():
    standard = validate_log(pd.DataFrame([log_row(role='standard', enzyme_added_at='')]), OPTIONS).iloc[0]
    assert standard.enzyme_added_at == ''
    assert standard.reaction_elapsed_h == pytest.approx(6.0)
    with pytest.raises(InputError, match='MISSING_TIMESTAMP: enzyme_added_at'):
        validate_log(pd.DataFrame([log_row(role='sample', enzyme_added_at='')]), OPTIONS)


def metric_row(role, rgb, xyz=None, **changes):
    row = dict(image='frame1',sample_id=role,container_id=role,role=role,slot=role,
               slot_x=1.,slot_y=2.,direction='0',qc_status='pass',flags='',
               **representative_metrics(rgb,rgb if xyz is None else xyz))
    return {**row,**changes}


def test_absorbance_exposure_invariance_and_known_change():
    control = np.array([.53,.61,.48])
    truth = np.array([.12,.31,-.08])
    active = control * 10 ** (-truth)
    camera = np.array([[.6,.2,.1],[.3,.7,.1],[.1,.1,.8]])
    outputs = []
    for exposure in (.8,1.,1.2):
        a = representative_metrics(active*exposure,active@camera*exposure)
        b = representative_metrics(control*exposure,control@camera*exposure)
        pair = pair_metrics(a,b)
        np.testing.assert_allclose([pair['deltaA_rgb_'+c] for c in 'RGB'],truth,atol=1e-14)
        expected_xyz = -np.log10((active@camera)/(control@camera))
        np.testing.assert_allclose([pair['deltaA_xyz_'+c] for c in 'XYZ'],expected_xyz,atol=1e-14)
        outputs.append(json.loads(pair['multichannel_deltaA_rgb_xyz']))
    np.testing.assert_allclose(outputs,np.broadcast_to(outputs[1],(3,6)),atol=1e-14)


def test_noisy_linear_aggregation_exposure_invariance(config):
    from colorimetry.roi import extract_roi
    rng = np.random.default_rng(514)
    truth = np.array([.18,.06,.27])
    values = []
    valid = np.ones((50,60),bool)
    for exposure in (.8,1.,1.2):
        reps = []
        for rgb in [np.array([.5,.6,.4])*10**(-truth),np.array([.5,.6,.4])]:
            pixels = np.broadcast_to(rgb*exposure,(50,60,3)) + rng.normal(0,1e-4,(50,60,3))
            reps.append(extract_roi(pixels,~valid,valid,valid,config['roi']).rgb)
        result,_ = absorbance(*reps)
        np.testing.assert_allclose(result,truth,atol=1e-5)
        values.append(result)
    assert np.max(np.ptp(values,axis=0)) < 1e-5


def test_known_lab_and_delta_e_restored():
    # Published CIEDE2000 numerical example, independent of any fitted model.
    labs = [np.array([50.,2.6772,-79.7751]), np.array([50.,0.,-82.7485])]
    white = colour.CCS_ILLUMINANTS['CIE 1931 2 Degree Standard Observer']['D50']
    rows = [representative_metrics([.2,.3,.4],colour.Lab_to_XYZ(lab,white)) for lab in labs]
    for row,expected in zip(rows,labs):
        np.testing.assert_allclose([row[k] for k in ('L_star','a_star','b_star')],expected,atol=1e-10)
    assert pair_metrics(*rows)['de00'] == pytest.approx(2.0425,abs=5e-5)


def test_transform_only_after_linear_burst_mean():
    data = np.array([[.04,.15,.5],[.5,.35,.1]])
    rows = [dict(sample_id='A',direction='0',qc_status='pass',**representative_metrics(x,x)) for x in data]
    directions,_ = summarize_tubes(pd.DataFrame(rows),2,False)
    expected = representative_metrics(data.mean(0),data.mean(0))
    for key in ('u','v','L_star','a_star','b_star'):
        assert directions.iloc[0][key] == pytest.approx(expected[key])
    assert abs(directions.iloc[0].u-np.mean([row['u'] for row in rows])) > .001
    pair = pair_metrics(expected,representative_metrics([.4]*3,[.4]*3))
    assert pair['deltaA_rgb_R'] != pytest.approx(np.mean(-np.log10(data[:,0]/.4)))


@pytest.mark.parametrize('primary',['neg','heat','background'])
def test_all_pairs_positions_and_primary(primary):
    rows = [metric_row('sample',[.2,.3,.4],slot_x=900),
            metric_row('control_neg',[.4,.4,.4],slot_x=50),
            metric_row('control_heat',[.3,.35,.4],slot_x=600),
            metric_row('control_background',[.5,.5,.5],slot_x=300)]
    pairs = frame_differences(pd.DataFrame(rows),dict(mode='pairwise',frame_control=primary))
    assert set(pairs.pair) == {'active-neg','active-heat','heat-neg','active-background'}
    assert pairs.loc[pairs.primary,'pair'].tolist() == ['active-'+primary]
    assert pairs.loc[pairs.pair.eq('active-neg'),'active_slot_x'].iloc[0] == 900
    truth = pairs.deltaA_rgb_R.copy()
    for row in rows:
        row['slot_x'] = 2000-row['slot_x']
    moved = frame_differences(pd.DataFrame(rows),dict(frame_control=primary))
    np.testing.assert_array_equal(truth,moved.deltaA_rgb_R)


def test_missing_failed_and_multiple_controls_are_retained():
    rows = [metric_row('sample',[.2]*3),metric_row('control_neg',[.4]*3),
            metric_row('control_neg',[.3]*3,sample_id='neg2',qc_status='reject')]
    pairs = frame_differences(pd.DataFrame(rows),{})
    assert len(pairs[pairs.pair.eq('active-neg')]) == 2
    assert 'PAIR_MEMBER_REJECTED' in set(pairs.qc_reason)
    assert 'MISSING_CONTROL_CONTROL_HEAT' in set(pairs.qc_reason)


def test_zero_is_not_silently_logged_or_replaced_with_epsilon():
    pair = pair_metrics(representative_metrics([0,.3,.2],[.2,.3,.2]),
                        representative_metrics([.4,.4,.4],[.4,.4,.4]))
    assert np.isnan(pair['deltaA_rgb_R'])
    assert pair['deltaA_rgb_status'] == 'ABSORBANCE_NONPOSITIVE'
    assert json.loads(pair['multichannel_deltaA_rgb_xyz'])[0] is None
    assert np.isfinite(pair['deltaA_xyz_X'])


def test_label_and_log_derived_values():
    parsed = parse_label('1017-TS-ACT-06-2',OPTIONS)
    assert parsed['repeat'] == 2 and parsed['nominal_timepoint_h'] == 6
    row = validate_log(pd.DataFrame([log_row()]),OPTIONS).iloc[0]
    assert row.reaction_elapsed_h == pytest.approx(5+55/60)
    assert row.post_indicator_s == 30 and row.evap_frac == pytest.approx(.02)
    assert not row.evaporation_correction_applied
    assert np.isnan(row.sample_temperature_c)
    assert parse_label('20261017-TS-ACT-06-2',{**OPTIONS,'label_year':None}) == parsed


@pytest.mark.parametrize('label',['0230-TS-ACT-06-2','1017-X-ACT-06-2','1017-TS-X-06-2',
                                  '1017-TS-ACT-06-0','1017-TS-ACT-six-2','1017-TS-ACT-06-2-extra'])
def test_invalid_labels(label):
    with pytest.raises(InputError):
        parse_label(label,OPTIONS)


@pytest.mark.parametrize('change',[
    {'role':'active'},{'container_id':''},{'mass_before_g':0},{'mass_after_g':-1},
    {'mass_before_g':float('inf')},{'room_temperature_c':''},
    {'enzyme_added_at':''},{'captured_at':'2026-10-17T15:01:30'},
    {'captured_at':'2026-10-17T14:00:00+09:00'},
    {'indicator_added_at':'not-a-time'},
    {'sample_temperature_c':float('inf')},
])
def test_invalid_logs(change):
    with pytest.raises(InputError):
        validate_log(pd.DataFrame([log_row(**change)]),OPTIONS)


def test_schema_roles_reuse_and_mass_gain():
    for role in ROLES:
        assert validate_log(pd.DataFrame([log_row(role=role)]),OPTIONS).iloc[0].role == role
    rows = [log_row(role='control_neg',enzyme_added_at=''),
            log_row(role='control_neg',image='frame2',sample_id='renamed',enzyme_added_at='',mass_after_g=10.1)]
    table = validate_log(pd.DataFrame(rows),OPTIONS)
    assert table.log_flags.str.contains('control_reused').all()
    assert 'MASS_GAIN' in table.iloc[1].log_flags
    with pytest.raises(InputError,match='MISSING_LOG_FIELDS'):
        validate_log(pd.DataFrame(rows).drop(columns='captured_at'),OPTIONS)
    rows[1]['image'] = 'frame1'
    with pytest.raises(InputError,match='CONTAINER_DUPLICATED'):
        validate_log(pd.DataFrame(rows),OPTIONS)


def test_overnight_reaction_keeps_label_date_separate():
    row = log_row(label='1017-TS-ACT-24-2',aliquot_at='2026-10-18T09:05:00+09:00',
                  indicator_added_at='2026-10-18T09:06:00+09:00',captured_at='2026-10-18T09:06:40+09:00')
    parsed = validate_log(pd.DataFrame([row]),OPTIONS).iloc[0]
    assert parsed.reaction_elapsed_h == 24 and parsed.post_indicator_s == 40
    assert parsed.label_date == '2026-10-17'


def test_negative_noise_policy_and_m2_boundary(config):
    policy = config['linear_values']
    original = np.array([-.003,.2,.3])
    corrected,flag = nonnegative(original,[.001]*3,policy)
    assert flag == 'NEGATIVE_WITHIN_NOISE' and corrected[0] == 0 and original[0] == -.003
    np.testing.assert_array_equal(features(corrected,'M2'),[0,.2,.3,0,np.sqrt(.06),0])
    for value in (-.00300001,-.1):
        with pytest.raises(InputError,match='NEGATIVE_BEYOND_NOISE'):
            nonnegative([value,.2,.3],[.001]*3,policy)
    with pytest.raises(InputError,match='NEGATIVE_LINEAR_VALUE'):
        nonnegative(original,[.001]*3,{'negative_policy':'reject'})
    with pytest.raises(InputError,match='PATCH_NOISE_UNAVAILABLE'):
        nonnegative(original,[np.nan]*3,policy)
    matrix = np.array([[.5,.2,.1],[.1,.8,.3],[.4,.1,.6]])
    expected = np.sqrt(np.array([.01,.02,.03])**2 @ matrix**2)
    np.testing.assert_allclose(propagated_noise(ColorModel(matrix,np.array([])),[.5]*3,[.01,.02,.03]),expected)


@pytest.mark.parametrize('section,key,value',[
    ('differencing','mode','interpolate'),('differencing','frame_control','guessed'),
    ('linear_values','noise_sigma_multiplier',-1),('linear_values','negative_policy','clip'),
    ('capture_log','apply_evaporation_correction',True),
])
def test_configuration_rejects_unsupported_choices(config,section,key,value):
    config[section][key] = value
    with pytest.raises(InputError):
        validate_photometry(config)


@pytest.mark.parametrize('negative,expected_status,expected_reason',[
    (-.001,'flag','NEGATIVE_WITHIN_NOISE'),(-.01,'reject','NEGATIVE_BEYOND_NOISE'),
])
def test_noise_policy_and_background_are_serialized(tmp_path,monkeypatch,config,negative,expected_status,expected_reason):
    import colorimetry.tube_report as report
    config['burst_n'] = 1
    config['capture_log'] = OPTIONS.copy()
    config['metrics']['background_window'] = [90,0,120,60]
    source = tmp_path/'config.yaml'; source.write_text('synthetic: true')
    fixture = {'slots':[dict(id=i+1,window=[i*30,0,(i+1)*30,60]) for i in range(3)]}
    image_path = tmp_path/'test.png'
    rgb = np.full((60,120,3),.4)
    rgb[:,:30] = [negative,.2,.3]
    rgb[:,90:] = .8
    Image.fromarray(np.full((60,120,3),100,np.uint8)).save(image_path)
    layout = tmp_path/'layout.csv'
    pd.DataFrame([log_row(image=str(image_path),slot=i+1,sample_id=role,container_id=role,role=role)
                  for i,role in enumerate(['sample','control_neg','control_heat'])]).to_csv(layout,index=False)
    session = SimpleNamespace(images=[image_path])
    def preprocess(*args,**kwargs):
        output = args[3]; output.mkdir()
        Image.open(image_path).save(output/'000_overlay.png')
        np.savez(output/'000_linear.npz',rgb=rgb,valid=np.ones(rgb.shape[:2],bool),
                 saturated=np.zeros(rgb.shape[:2],bool),noise_floor=np.zeros_like(rgb))
        (output/'provenance.json').write_text('{}')
        row = dict(image=str(image_path),qc_status='pass',flags='',geometry_scope='fixture',
                   color_matrix=np.eye(3).tolist(),color_model='M1',patch_noise_rgb=[.001]*3,
                   m2_status='available',model_fit_error='',homography=np.eye(3))
        row.update({k:'hash' for k in ('config_hash','fixture_hash','reference_hash','session_hash',
                                      'code_commit','code_source_hash','image_hash')})
        return pd.DataFrame([row])
    def tube(image,valid,window,options):
        x0,y0,x1,y1 = window
        roi = np.zeros(valid.shape,bool); roi[y0:y1,x0:x1] = True
        rows = np.arange(y0,y1)
        return SimpleNamespace(roi=roi,rows=rows,left=np.full(len(rows),x0),right=np.full(len(rows),x1-1),
                               center=np.full(len(rows),(x0+x1)/2),top=y0,bottom=y1-1,diameter=x1-x0,slope=0)
    monkeypatch.setattr(report,'run_preprocess',preprocess)
    monkeypatch.setattr(report,'detect_tube',tube)
    out = tmp_path/'out'
    run_tubes(session,Settings(config,source,'cfg'),Settings(fixture,source,'fixture'),layout,out,
              dict(status='SYNTHETIC',warnings=[]))
    saved = pd.read_csv(out/'tubes.csv',keep_default_na=False)
    row = saved.iloc[0]
    assert row.qc_status == expected_status
    assert expected_reason in row['flags']+';'+row.qc_reason
    assert row.R_unadjusted == pytest.approx(negative)
    if expected_status == 'flag':
        assert row.R == 0 and row.deltaA_paper_rgb_G == pytest.approx(-np.log10(.2/.8))
        pairs = pd.read_csv(out/'pair_differences.csv')
        assert pairs.loc[pairs.primary,'deltaA_rgb_R'].isna().all()
        assert 'NEGATIVE_WITHIN_NOISE' in pd.read_csv(out/'qc_log.csv').iloc[0]['flags']
    provenance = json.loads((out/'provenance.json').read_text())
    assert provenance['metrics']['white_point'] == 'D50'
    assert provenance['metrics']['observer'] == '2deg'
