"""PROMPT/SOP final audit regressions, including previously disconnected paths."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner
import yaml

from colorimetry.acquisition import acquisition_metadata_flags
from colorimetry.bootstrap import prediction_bootstrap
from colorimetry.buffer import fit_buffer_correction
from colorimetry.buffer_report import run_buffer_overlap
from colorimetry.calibration import detection_limits, Trajectory
from colorimetry.calibration_models import Quantifier, PLS, GaussianProcess, FourPL
from colorimetry.calibration_report import run_calibration, primary_feature_columns
from colorimetry.cli import app
from colorimetry.colormodel import features, fit_model, select_model
from colorimetry.config import InputError, load_settings
from colorimetry.gates import co2_drift
from colorimetry.reporting import read_table
from colorimetry.v7_stages import stage_plan, run_stage_v7
from test_milestone6 import csv_case, levels, signal, training, truth
from test_milestone7 import saved_settings, v7_inputs, co2_inputs
from test_milestone8 import qc_case, evaluate, reference_case

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('metric,expected',[('uv',['u','v']),('Lab',['L_star','a_star','b_star']),
    ('deltaA',['deltaA_rgb_R','deltaA_rgb_G','deltaA_rgb_B']),('multichannel',['deltaA_rgb_R','deltaA_rgb_G','deltaA_rgb_B'])])
def test_primary_metric_setting_actually_changes_calibration_features(config,metric,expected):
    config['metrics']['primary']=metric
    assert primary_feature_columns(config)==expected


@pytest.mark.parametrize('kind',['pls','gp'])
def test_alternative_models_reject_broadcastable_wrong_feature_dimension(kind):
    c,x=training(noise=0)
    model=PLS(c,x,1) if kind=='pls' else GaussianProcess(c,x)
    with pytest.raises(InputError,match='dimension mismatch'):
        model.predict([[.2]])


def test_four_pl_exact_upper_endpoint_does_not_become_extrapolation_from_roundoff():
    c=np.repeat(levels(),3)
    model=FourPL(c,signal(c))
    prediction,boundary=model.predict(model.response([c.min(),c.max()]))
    np.testing.assert_array_equal(prediction,[c.min(),c.max()])
    np.testing.assert_array_equal(boundary,[0,0])


def test_minimum_four_level_design_can_reach_1000_bootstrap_refits_without_forcing_clusters():
    c=np.repeat(levels()[:4],2)
    x=(.2+c*.002)[:,None]
    summary,distribution,audit=prediction_bootstrap(c,x,[[.2+float(levels()[2])*.002]],np.zeros((1,1,1)),
        n_resamples=1000,seed=1079)
    assert len(distribution)==1000 and audit.status.eq('available').sum()==1000
    assert len(audit)>10000  # The old 10x attempt cap rejected this identifiable design.
    assert audit.status.eq('fit_failed').any()
    assert summary.bootstrap_draws.iloc[0]==1000


def test_hplus_tpa_division_overflow_is_an_explicit_error():
    from colorimetry.agreement import tpa_equivalent
    with pytest.raises(InputError,match='overflow'):
        tpa_equivalent(1e100,0,0,h_per_tpa=1e-250)


def test_measurement_reuse_cannot_silently_change_image_processing_settings(tmp_path,config):
    from colorimetry.result_report import verify_measurement_settings
    from test_milestone7 import report_case
    settings,measurement,_,_=report_case(tmp_path,config)
    snapshot=measurement/'preprocess/photometry.used.yaml'
    snapshot.write_bytes(settings.path.read_bytes())
    settings.values['roi']['estimator']='median'
    with pytest.raises(InputError,match='processing settings changed: roi'):
        verify_measurement_settings(settings,measurement)


def test_primary_calibration_model_and_features_cannot_be_mislabelled_at_report_time(tmp_path,config):
    from colorimetry.result_report import attach_concentrations, CONCENTRATION_COLUMNS
    from test_milestone7 import report_case
    settings,measurement,calibration,_=report_case(tmp_path,config)
    path=calibration/'provenance.json'
    meta=json.loads(path.read_text(encoding='utf-8'))
    meta.update(primary_model='four_pl',primary_columns=['deltaA_rgb_R'],synthetic=True)
    path.write_text(json.dumps(meta),encoding='utf-8')
    with pytest.raises(InputError,match='primary model differs'):
        attach_concentrations(pd.DataFrame(columns=CONCENTRATION_COLUMNS),calibration,settings)
    meta['primary_model']='trajectory_pchip'
    path.write_text(json.dumps(meta),encoding='utf-8')
    with pytest.raises(InputError,match='primary features differ'):
        attach_concentrations(pd.DataFrame(columns=CONCENTRATION_COLUMNS),calibration,settings)


def test_m3_thirteen_homogeneous_terms_known_solution_and_140_patch_guard():
    rng = np.random.default_rng(319)
    rgb = rng.uniform(.05,.9,(140,3))
    design = features(rgb,'M3')
    assert design.shape == (140,13)
    np.testing.assert_allclose(features(rgb*.8,'M3'),design*.8,rtol=1e-14)
    r,g,b = rgb[0]
    np.testing.assert_allclose(design[0], [r,g,b,np.sqrt(r*g),np.sqrt(g*b),np.sqrt(r*b),
        np.cbrt(r*g*g),np.cbrt(g*b*b),np.cbrt(r*b*b),np.cbrt(g*r*r),np.cbrt(b*g*g),np.cbrt(b*r*r),np.cbrt(r*g*b)])
    matrix = rng.uniform(.001,.02,(13,3))
    matrix[:3] += np.eye(3)*.65
    xyz = design@matrix
    model = fit_model(rgb,xyz,np.ones(140),'M3')
    np.testing.assert_allclose(model.predict(rgb),xyz,atol=1e-12)
    assert model.cv_de00.max() < 1e-9
    with pytest.raises(InputError,match='140'):
        fit_model(rgb[:24],xyz[:24],np.ones(24),'M3')
    with pytest.raises(InputError,match='M3_NEGATIVE'):
        features([-.1,.2,.3],'M3')


def test_color_simplicity_margin_is_configured_not_hardcoded(config,monkeypatch):
    from colorimetry import colormodel
    from colorimetry.colormodel import ColorModel
    monkeypatch.setattr(colormodel,'fit_model',lambda rgb,xyz,w,name,nonlinear:
        ColorModel(np.zeros((3 if name=='M1' else 6,3)),np.full(24,1.2 if name=='M1' else 1.),name))
    reference=pd.DataFrame(dict(patch_id=np.arange(24),neutral=False,X=.1,Y=.1,Z=.1))
    opts=deepcopy(config['colormodel'])
    opts.update(model='auto',simplicity_margin_dE00=.1)
    assert select_model(np.ones((24,3)),reference,opts,dataset='Colorimetric-CC')[0].name=='M2'
    opts['simplicity_margin_dE00']=.3
    assert select_model(np.ones((24,3)),reference,opts,dataset='Colorimetric-CC')[0].name=='M1'


@pytest.mark.parametrize('kind',['four_pl','pls','gp'])
def test_each_selected_alternative_has_known_inversion_and_actual_1000_draw_pi(kind):
    c=np.repeat(levels(),3)
    known=float(levels()[5])
    f=signal if kind=='four_pl' else lambda value:.2+np.asarray(value)/levels().max()
    x=np.asarray(f(c))[:,None]
    sample=np.array([[float(f(known))]])
    model=Quantifier(c,x,kind,max_components=1)
    value,_=model.predict(sample)
    assert value[0]==pytest.approx(known,abs=.1)
    sd=float(np.ptp(x))*.003
    summary,distribution,audit=prediction_bootstrap(c,x,sample,np.array([[[sd**2]]]),
        n_resamples=1000,seed=1019,model_kind=kind,max_components=1,sample_ids=['blind'])
    row=summary.iloc[0]
    lower=-np.inf if row.pi_lower_censored else row.pi_lower
    upper=np.inf if row.pi_upper_censored else row.pi_upper
    assert lower <= known <= upper
    assert audit.status.eq('available').sum()==1000
    assert len(distribution)==1000 and distribution.model.eq(kind).all()
    out,_=model.predict(np.array([[float(f(levels().max()*2))]]))
    assert np.isnan(out[0])


def expanded_csv_case(tmp_path,config):
    config_path,paths,known=csv_case(tmp_path,config)
    options=yaml.safe_load(config_path.read_text(encoding='utf-8'))
    options['calibration'].update(model='four_pl',alternative_columns=['deltaA_rgb_G'])
    config_path.write_text(yaml.safe_dump(options),encoding='utf-8')
    sample=read_table(paths[2])
    sample['deltaA_rgb_R_reposition_sd']=.002
    sample['deltaA_rgb_G_reposition_sd']=.002
    sample.to_csv(paths[2],index=False)
    blank=read_table(paths[3])
    blank['deltaA_rgb_R']=float(signal(0))+np.linspace(-.00003,.00003,len(blank))
    blank['deltaA_rgb_G']=np.linspace(-.00003,.00003,len(blank))
    blank.to_csv(paths[3],index=False)
    return load_settings(config_path),paths,known


def test_calibration_routes_selected_model_all_alternative_intervals_and_export(tmp_path,config):
    settings,paths,known=expanded_csv_case(tmp_path,config)
    output=tmp_path/'out'
    result=run_calibration(settings,*paths,output,dict(warnings=[]))
    row=result.iloc[0]
    assert row.calibration_model=='four_pl'
    assert row.concentration==pytest.approx(known,abs=1e-5)
    assert row.pi_lower <= known <= row.pi_upper
    metadata=json.loads((output/'provenance.json').read_text(encoding='utf-8'))
    assert metadata['primary_columns']==['deltaA_rgb_R'] and metadata['primary_model']=='four_pl'
    assert metadata['prediction_interval']['model']=='four_pl'
    assert metadata['code_commit'] and metadata['rules']['model']=='four_pl'
    alternatives=read_table(output/'alternative_predictions.csv')
    assert alternatives.pi_status.eq('available').all()
    for _,group in read_table(output/'alternative_bootstrap_distribution.csv').groupby('model'):
        assert len(group)==1000
    from colorimetry.uncertainty import CalibrationDistribution
    store=CalibrationDistribution(output)
    assert len(store.export_distribution('unknown'))==1000
    with pytest.raises(InputError,match='empty output'):
        run_calibration(settings,*paths,output,dict(warnings=[]))


@pytest.mark.parametrize('issue',['truth','fail'])
def test_calibration_does_not_accept_blind_truth_or_failed_qc(tmp_path,config,issue):
    config_path,paths,_=csv_case(tmp_path,config)
    cal=read_table(paths[0])
    cal['true_concentration' if issue=='truth' else 'qc_status']=1 if issue=='truth' else 'fail'
    cal.to_csv(paths[0],index=False)
    with pytest.raises(InputError,match='Blind|Rejected'):
        run_calibration(load_settings(config_path),*paths,tmp_path/'out',dict(warnings=[]))


def test_sop_qc_scope_keeps_marker_diagnostic_but_rejects_any_roi_saturation(tmp_path,config):
    case=qc_case(tmp_path,config)
    case[4]['saturation_fraction']=.5  # Marker/background only; no usable pixel is saturated.
    result,_=evaluate(case,reference_case())
    assert result.qc_frame_saturation_status.eq('pass').all() and not result.rejected.any()
    case[1].loc[0,'saturation_fraction']=.001
    rejected,_=evaluate(case,reference_case())
    assert rejected.qc_frame_saturation_status.eq('reject').all()
    assert rejected.rejected.all()


def test_known_chart_saturation_failure_rejects_frame_even_without_numeric_evidence(tmp_path,config):
    case=qc_case(tmp_path,config)
    case[4].loc[0,'patch_saturation_fraction']=np.nan
    case[4].loc[0,'qc_reason']='CHART_SATURATION: unusable patch'
    rejected,_=evaluate(case)
    assert rejected.qc_frame_saturation_status.eq('reject').all()
    assert rejected.qc_frame_saturation_reason.eq('SATURATION_DETECTED_UPSTREAM').all()


def test_reference_start_holds_session_but_end_only_flags(tmp_path,config):
    case=qc_case(tmp_path,config)
    data=reference_case()
    data.loc[data.phase.eq('end'),'value']=1.1
    flagged,_=evaluate(case,data)
    assert flagged.qc_reference_end_status.eq('flag').all() and not flagged.rejected.any()
    data.loc[data.phase.eq('previous'),'value']=.8
    rejected,_=evaluate(case,data)
    assert rejected.qc_reference_previous_status.eq('reject').all() and rejected.rejected.all()


def test_exif_automatic_controls_cannot_pass_silently_without_expected_fields():
    flags=acquisition_metadata_flags(dict(WhiteBalance=0,ExposureMode=0,FocusMode='auto'),{})
    assert set(flags)=={'AUTO_WHITE_BALANCE','AUTO_EXPOSURE','AUTO_FOCUS'}
    assert not acquisition_metadata_flags(dict(WhiteBalance=1,ExposureMode=1),
                                          dict(white_balance='manual',exposure_mode='manual'))


def test_legacy_variance_is_diagnostic_only_and_keeps_squared_units():
    c,x=training(noise=0)
    curve=Trajectory(c,x)
    rng=np.random.default_rng(109)
    blank=truth(np.zeros(20))+rng.normal(0,.00002,(20,2))
    limits,_=detection_limits(curve,blank,np.arange(20),['session']*20)
    assert limits['legacy_three_variance']==pytest.approx(3*np.var(blank,axis=0,ddof=1).sum())
    assert limits['lod']==pytest.approx(3*limits['sigma_s']/limits['near_zero_ds_dc'])
    assert 'squared' in limits['legacy_note']


def test_co2_sd_equal_expected_signal_fails_even_when_optional_thresholds_are_relaxed():
    data,pilot,opts=co2_inputs()
    pilot['expected_signal']=.02
    opts={key:100. for key in opts}
    summary=co2_drift(data,pilot,opts)[1].iloc[0]
    assert summary.verdict=='FAIL'
    assert not summary.container_sd_below_signal
    data['container_id']=np.where(data.role.eq('sample'),'same-vessel',data.container_id)
    with pytest.raises(InputError,match='Duplicate|independent vessels'):
        co2_drift(data,pilot,opts)


@pytest.mark.parametrize('mutation',[
    lambda p:p['variants'][0]['changes'].update({'roi.estimator':'median'}),
    lambda p:p['variants'][0].update(stage='unknown'),
    lambda p:p['variants'][0].update(id='../escape'),
    lambda p:p['variants'][0].update(simplicity_rank=-1)])
def test_v7_stages_enforces_one_stage_and_predeclared_safe_rules(config,mutation):
    config=deepcopy(config)
    mutation(config['selection']['stage_comparison'])
    with pytest.raises(InputError):
        stage_plan(config)


def test_v7_stages_reprocesses_only_image_stages_on_same_sources_and_keeps_failures(tmp_path,config,monkeypatch):
    import colorimetry.v7_stages as stages
    settings,paths=v7_inputs(tmp_path,config)
    cal,blank,level_table=map(read_table,paths)
    mapping=cal[['observation_id','concentration_id']].rename(columns={'observation_id':'sample_id'})
    mapping.to_csv(tmp_path/'map.csv',index=False)
    image=tmp_path/'source.jpg'; image.write_bytes(b'unchanged source bytes')
    session=tmp_path/'session.yaml'
    session.write_text(yaml.safe_dump(dict(session_id='S01',synthetic=True,input_format='jpeg_heif',images=[str(image)])),encoding='utf-8')
    layout=tmp_path/'layout.csv'
    pd.DataFrame([dict(dataset='Colorimetric-CC',synthetic=True)]).to_csv(layout,index=False)
    settings.values['selection']['stage_comparison']['variants']=[
        v for v in settings.values['selection']['stage_comparison']['variants'] if v['id'] in ('color_m2','median','lab','profile_roi')]
    calls=[]
    def measured(session,cfg,fixture,layout,output,gate):
        assert (tmp_path/'out/rules.json').exists()
        assert gate['status']=='SYNTHETIC' and gate['config_hash']==cfg.sha256
        assert gate['source_config_hash']==settings.sha256
        assert 'V7_VARIANT_SETTINGS_NOT_FROZEN' in gate['warnings']
        calls.append((cfg.values['colormodel']['model'],cfg.values['roi']['estimator'],tuple(session.images)))
        output.mkdir(parents=True)
    monkeypatch.setattr(stages,'run_tubes',measured)
    monkeypatch.setattr(stages,'_features',lambda *args:(cal.copy(),blank.copy()))
    scores=run_stage_v7(settings,load_settings(ROOT/'config/fixture.yaml'),session,layout,tmp_path/'map.csv',paths[1],tmp_path/'out',dict(status='SYNTHETIC'))
    assert len(calls)==3  # baseline, color, estimator; metric reuses baseline, missing incident is rejected.
    assert calls[1][0]=='M2' and calls[2][1]=='median'
    assert all(call[2]==(image,) for call in calls)
    failed=scores[scores.candidate_id.eq('profile_roi')].iloc[0]
    assert failed.status=='ineligible' and 'incident' in failed.error.lower()
    assert len(scores)==5
    rules=json.loads((tmp_path/'out/rules.json').read_text(encoding='utf-8'))
    assert rules['rules']['kind']=='V7_one_stage'
    pd.DataFrame([dict(dataset='Validation',synthetic=True)]).to_csv(layout,index=False)
    with pytest.raises(InputError,match='never Validation'):
        run_stage_v7(settings,None,session,layout,tmp_path/'map.csv',paths[1],tmp_path/'mixed',{})
    assert len(calls)==3  # No source image stage was entered for mislabeled evaluation rows.
    before=settings.values['input']['dataset']
    settings.values['input']['dataset']='Validation'
    with pytest.raises(InputError,match='never Validation'):
        run_stage_v7(settings,None,session,layout,tmp_path/'map.csv',paths[1],tmp_path/'blocked',{})
    assert not (tmp_path/'blocked').exists()
    settings.values['input']['dataset']=before


def test_buffer_plate_adapter_preserves_independent_18_wells_and_differences(tmp_path,dataset):
    settings=load_settings(dataset.config)
    source=read_table(dataset.layout).iloc[:18]
    layout=pd.DataFrame(dict(well=source.well.to_numpy(),buffer_type=np.repeat(['phosphate','TAPS'],9),
        pH=np.tile(np.repeat([7.4,7.6,7.8],3),2),replicate_id=np.tile(['01','02','03'],6)))
    path=tmp_path/'overlap.csv'; layout.to_csv(path,index=False)
    result=run_buffer_overlap(settings,load_settings(dataset.fixture),list(dataset.images),path,tmp_path/'out',source.well.iloc[0])
    assert len(result)==18 and not result.qc_status.eq('reject').any()
    assert {'deltaA_rgb_R','deltaA_xyz_X','L_star','replicate_id'}.issubset(result)
    assert set(result.replicate_id)=={'01','02','03'}
    diff=read_table(tmp_path/'out/paired_differences.csv')
    assert len(diff)==3
    expected=result.groupby(['pH','buffer_type'])[['u','v']].mean().unstack()
    np.testing.assert_allclose(diff.u,expected['u']['TAPS']-expected['u']['phosphate'])
    assert len(list((tmp_path/'out/plate').glob('*overlay.png')))==len(dataset.images)


def test_buffer_ph_extension_requires_explicit_permission_and_records_each_extended_point():
    rows=[]
    for ph in (7.4,7.6,7.8):
        for buffer in ('phosphate','TAPS'):
            for rep in range(3):
                rows.append(dict(pH=ph,buffer_type=buffer,replicate_id=rep,u=.2+(buffer=='TAPS')*.01))
    correction=fit_buffer_correction(pd.DataFrame(rows),['u'],.001)
    inputs=pd.DataFrame(dict(pH=[6.,7.6],buffer_type=['phosphate','TAPS'],u=[.2,.3]))
    with pytest.raises(InputError,match='extrapolation forbidden'):
        correction.apply(inputs)
    output=correction.apply(inputs,allow_ph_extrapolation=True)
    np.testing.assert_allclose(output.u,[.21,.3])
    assert output.buffer_shift_ph_extrapolated.tolist()==[True,False]


def test_measure_single_command_runs_full_qc_by_default(tmp_path):
    input_dir=tmp_path/'input'
    args=['--config',str(ROOT/'config/photometry.yaml'),'--fixture',str(ROOT/'config/fixture.yaml')]
    generated=CliRunner().invoke(app,['synth-session','--report-ready','--output',str(input_dir),*args])
    assert generated.exit_code==0,generated.output
    out=tmp_path/'out'
    measured=CliRunner().invoke(app,['measure','--session',str(input_dir/'session.yaml'),'--layout',str(input_dir/'tube_layout.csv'),
        '--config',str(input_dir/'photometry.yaml'),'--fixture',str(input_dir/'fixture.yaml'),'--output',str(out)])
    assert measured.exit_code==0,measured.output+str(measured.exception)
    assert len(read_table(out/'report/results.csv'))==4
    assert (out/'report/qc_log.csv').is_file() and (out/'measurement/000_tube_overlay.png').is_file()


def test_held_out_known_concentration_through_actual_jpeg_measurement_calibration_pi_and_qc(tmp_path,config,fixture):
    """Independent ideal CC/blank equations; the held-out sample alone goes through JPEG.

    This checks image-to-concentration integration, not real experimental accuracy.
    No image truth arrays or blind correspondence file are used for inversion.
    """
    from scipy.stats import trim_mean
    from colorimetry.synth import camera_matrix
    from colorimetry.synth_session import generate_session
    from colorimetry.workflow import run_workflow
    from colorimetry.result_report import run_result_report
    from colorimetry.metrics import representative_metrics, pair_metrics
    from test_milestone6 import matrix
    values=deepcopy(config)
    known=float(levels()[5])
    values['input'].update(synthetic=True,dataset='synthetic')
    values['calibration'].update(concentration_unit='uM TPA equivalent',standard_matrix_id='std')
    values['matrix']['descriptors']={'std':matrix()}
    settings=saved_settings(tmp_path,values)
    samples=read_table(ROOT/'config/synthetic_tubes.csv')
    samples.loc[samples.role.eq('active'),'concentration_uM']=known
    sample_path=tmp_path/'physical_samples.csv'; samples.to_csv(sample_path,index=False)
    generated=tmp_path/'images'
    session=generate_session(generated,settings,fixture,sample_path,'jpeg_heif',report_ready=True)
    settings=load_settings(generated/'photometry.yaml')
    fixture_settings=load_settings(generated/'fixture.yaml')
    table=run_workflow(settings,fixture_settings,tmp_path/'measured',dict(status='SYNTHETIC',warnings=[]),
                       session=session,layout=generated/'tube_layout.csv')
    assert not table.rejected.any()
    active=table[table.role.eq('sample')].copy()
    feature_columns=['u','v','deltaA_rgb_R','deltaA_rgb_G','deltaA_rgb_B']
    sample_data=active[['sample_id',*feature_columns]].copy()
    common=dict(frame_id='synthetic-frame',session_id='S01',matrix_id='std',dataset='synthetic',synthetic=True)
    for key,value in common.items():
        sample_data[key]=value
    sample_data['reposition_n']=20
    sample_data['reposition_sd_source']='independent_repositioning'
    sample_data['u_reposition_sd']=sample_data['v_reposition_sd']=.0007
    radius=values['synth_tubes']['geometry']['radius']
    width=values['tubes']['width_fraction']
    transverse=np.arange(-int(radius*width),int(radius*width)+1)/radius
    chord=np.sqrt(1-transverse**2)
    base=np.array(values['synth_tubes']['base_rgb'])
    absorption=np.array(values['synth_tubes']['absorption_per_uM'])
    color_matrix=camera_matrix(values['synth']['color_space'])
    camera=np.asarray(values['synth_tubes']['camera_response'])
    def ideal(c):
        rgb=trim_mean(base*np.exp(-c*chord[:,None]*absorption),.2,axis=0)
        return representative_metrics(rgb@camera/camera.sum(0),rgb@color_matrix)
    control=ideal(0)
    level_table=read_table(ROOT/'tests/data/m6_concentrations.csv')
    rng=np.random.default_rng(1019)
    rows=[]
    for level in level_table.itertuples():
        record=ideal(float(level.nominal)); record.update(pair_metrics(record,control))
        for rep in range(3):
            rows.append(dict(common,**{key:record[key] for key in feature_columns},
                observation_id=f'{level.concentration_id}-{rep}',concentration_id=level.concentration_id))
    cal=pd.DataFrame(rows)
    cal['dataset']='calibration'
    cal[['u','v']]+=rng.normal(0,.00003,(len(cal),2))
    b=ideal(0)
    blank=pd.DataFrame([dict(common,dataset='calibration',blank_id=f'b{i:02}',u=b['u']+rng.normal(0,.00002),
                            v=b['v']+rng.normal(0,.00002)) for i in range(20)])
    paths=[]
    for name,data in [('cc',cal),('levels',level_table),('sample_features',sample_data),('blank',blank)]:
        path=tmp_path/(name+'.csv'); data.to_csv(path,index=False); paths.append(path)
    result=run_calibration(settings,*paths,tmp_path/'calibrated',dict(warnings=[]))
    for row in result.itertuples():
        low=-np.inf if row.pi_lower_censored else row.pi_lower
        high=np.inf if row.pi_upper_censored else row.pi_upper
        assert low <= known <= high
        assert row.status=='quantified' and abs(row.concentration-known)<2
    report=run_result_report(settings,tmp_path/'measured/measurement',tmp_path/'final',tmp_path/'calibrated')
    assert report[report.role.eq('sample')].status.eq('quantified').all()
    assert json.loads((tmp_path/'final/completion.json').read_text())['concentrations_complete']
