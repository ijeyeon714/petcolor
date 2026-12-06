"""Frozen selection, paired CV, dimensional gates, auditable tube reports and blind isolation."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest
from typer.testing import CliRunner
import yaml

from colorimetry.acquisition import acquisition_metadata_flags,parse_capture_filename
from colorimetry.config import InputError,file_hash,load_settings
from colorimetry.gates import co2_drift,time_color,run_gate
from colorimetry.image_io import decode_image
from colorimetry.metrics import representative_metrics,frame_differences
from colorimetry.model_selection import selection_rules,choose_candidate,run_v7
from colorimetry.reporting import begin_run,read_table,write_json
from colorimetry.result_report import tube_table,validated_capture_log,run_result_report,unblind_report
from colorimetry.cli import app

ROOT=Path(__file__).resolve().parents[1]


def saved_settings(tmp_path,config):
    path=tmp_path/'photometry.yaml'
    path.write_text(yaml.safe_dump(config,allow_unicode=True),encoding='utf-8')
    return load_settings(path)


def feature_truth(c):
    maximum=pd.read_csv(ROOT/'tests/data/m6_concentrations.csv').nominal.max()
    q=np.asarray(c,float)/maximum
    return np.stack([.2+.15*q,.3+.03*q*q,50+20*q,10+10*q*q,5-7*q,
                     .01+.6*q/(.4+q),.015+.4*q/(.5+q),.1+.3*q,
                     .05+.25*q,.06+.15*q*q,.07+.2*q**3],axis=-1)


def v7_inputs(tmp_path,config):
    config=deepcopy(config)
    config['input'].update(dataset='Colorimetric-CC',synthetic=True)
    config['calibration']['concentration_unit']='uM TPA equivalent'
    settings=saved_settings(tmp_path,config)
    levels=pd.read_csv(ROOT/'tests/data/m6_concentrations.csv')
    c=np.repeat(levels.nominal.to_numpy(),3)
    columns=['u','v','L_star','a_star','b_star','deltaA_rgb_R','deltaA_rgb_G','deltaA_rgb_B',
             'deltaA_xyz_X','deltaA_xyz_Y','deltaA_xyz_Z']
    rng=np.random.default_rng(717)
    scale=np.array([1,1,100,100,100,1,1,1,1,1,1])*.00001
    cal=pd.DataFrame(feature_truth(c)+rng.normal(size=(len(c),len(columns)))*scale,columns=columns)
    cal['observation_id']=[f'obs{i:03}' for i in range(len(cal))]
    cal['concentration_id']=np.repeat(levels.concentration_id.to_numpy(),3)
    blank=pd.DataFrame(feature_truth(np.zeros(20))+rng.normal(size=(20,len(columns)))*scale,columns=columns)
    blank['blank_id']=[f'b{i:03}' for i in range(len(blank))]
    blank['frame_id']=[f'F{i:03}' for i in range(len(blank))]
    blank['session_id']='S01'
    for table in (cal,blank):
        table['dataset']='Colorimetric-CC'
        table['synthetic']=True
        table['matrix_id']='matched'
    paths=[]
    for name,table in [('cal',cal),('concentrations',levels),('blank',blank)]:
        path=tmp_path/(name+'.csv')
        table.to_csv(path,index=False)
        paths.append(path)
    return settings,paths


@pytest.mark.parametrize('uv_rmse,expected',[(11.,'uv'),(11.0001,'multi')])
def test_selection_tolerance_and_simplicity_boundary(config,uv_rmse,expected):
    config['calibration']['concentration_unit']='uM TPA equivalent'
    rules=selection_rules(config)
    scores=pd.DataFrame([dict(candidate_id='uv',metric='uv',model='trajectory_pchip',cv_rmse=uv_rmse,lod=2.,status='available'),
                         dict(candidate_id='multi',metric='multichannel',model='pls',cv_rmse=10.,lod=.1,status='available'),
                         dict(candidate_id='failed',metric='uv',model='four_pl',cv_rmse=.01,lod=.001,status='ineligible')])
    result,winner=choose_candidate(scores,rules)
    assert winner==expected
    assert result.selected.sum()==1
    assert not result[result.candidate_id.eq('failed')].within_rmse_band.any()


def test_lod_secondary_and_configured_order(config):
    config['calibration']['concentration_unit']='uM TPA equivalent'
    rules=selection_rules(config)
    scores=pd.DataFrame([dict(candidate_id='one',metric='deltaA',model='four_pl',cv_rmse=10.,lod=2.,status='available'),
                         dict(candidate_id='two',metric='deltaA',model='trajectory_pchip',cv_rmse=10.5,lod=1.,status='available'),
                         dict(candidate_id='simple',metric='uv',model='trajectory_pchip',cv_rmse=10.5,lod=8.,status='available')])
    assert choose_candidate(scores,rules)[1]=='simple'
    rules['simplicity_order']=['deltaA','uv','Lab','multichannel']
    assert choose_candidate(scores,rules)[1]=='two'
    scores['status']='ineligible'
    assert choose_candidate(scores,rules)[1] is None


def test_v7_real_models_common_folds_and_failed_candidate(tmp_path,config):
    settings,paths=v7_inputs(tmp_path,config)
    values=deepcopy(settings.values)
    values['selection']['candidates'].append(dict(id='constant',metric='multichannel',model='pls',columns=['constant']))
    for path in (paths[0],paths[2]):
        table=read_table(path)
        table['constant']=1.
        table.to_csv(path,index=False)
    settings=saved_settings(tmp_path,values)
    result=run_v7(settings,*paths,tmp_path/'v7')
    assert result.selected.sum()==1
    assert set(result.candidate_id)=={c['id'] for c in values['selection']['candidates']}
    assert result.set_index('candidate_id').loc['constant','status']=='ineligible'
    predictions=pd.read_csv(tmp_path/'v7/cv_predictions.csv')
    assert len(predictions)==len(result)*30
    assert predictions.groupby('candidate_id').scored.sum().eq(24).all()
    endpoint=predictions[~predictions.scored]
    assert endpoint.prediction.isna().all() and endpoint.status.eq('endpoint_censored').all()
    cal=pd.read_csv(paths[0])
    lookup=cal.set_index('observation_id').concentration_id.to_dict()
    for row in predictions.itertuples():
        assert all(lookup[key]!=row.concentration_id for key in row.training_observation_ids.split(';'))
    tuning=json.loads((tmp_path/'v7/fold_tuning.json').read_text(encoding='utf-8'))
    pls=[row for row in tuning if row['candidate_id']=='multi_pls']
    assert pls and all(1<=row['components']<=3 for row in pls)
    assert all('inner_cv_rmse' in row for row in pls)
    assert (tmp_path/'v7/completion.json').is_file()
    print('\nV7 synthetic scores:',result[['candidate_id','cv_rmse','lod','status','selected']].to_dict('records'))


def test_rules_written_before_input_read_and_no_retuning(tmp_path,config):
    config['input'].update(dataset='Colorimetric-CC',synthetic=True)
    config['calibration']['concentration_unit']='uM TPA equivalent'
    settings=saved_settings(tmp_path,config)
    output=tmp_path/'audit'
    with pytest.raises(FileNotFoundError):
        run_v7(settings,tmp_path/'missing.csv',tmp_path/'other.csv',tmp_path/'blank.csv',output)
    recorded=json.loads((output/'rules.json').read_text(encoding='utf-8'))
    assert recorded['rules']['rmse_tolerance_fraction']==.1
    with pytest.raises(InputError,match='immutable'):
        run_v7(settings,tmp_path/'missing.csv',tmp_path/'other.csv',tmp_path/'blank.csv',output)
    rules=selection_rules(config)
    rules['rmse_tolerance_fraction']=.2
    second=begin_run(tmp_path/'new',rules,settings)
    assert second['rule_hash']!=recorded['rule_hash']


@pytest.mark.parametrize('which',['config','data','blank'])
def test_v7_validation_data_never_used(tmp_path,config,which):
    settings,paths=v7_inputs(tmp_path,config)
    if which=='config':
        settings.values['input']['dataset']='Validation'
    else:
        path=paths[0] if which=='data' else paths[2]
        table=read_table(path)
        table.loc[0,'dataset']='Validation'
        table.to_csv(path,index=False)
    with pytest.raises(InputError,match='CC|Validation'):
        run_v7(settings,*paths,tmp_path/'blocked')
    assert not (tmp_path/'blocked/completion.json').exists()


def co2_inputs():
    rows=[]
    for time in (0.,3.,6.,12.):
        for i,offset in enumerate((-.02,0.,.02)):
            rows.append(dict(time_h=time,container_id=f'vessel{time}_{i}',role='sample',metric='deltaA_R',
                             value=.2+.01*time+offset,unit='absorbance'))
        rows.append(dict(time_h=time,container_id='reference',role='reference',metric='deltaA_R',value=.2,unit='absorbance'))
    pilot=pd.DataFrame([dict(metric='deltaA_R',expected_signal=.5,unit='absorbance')])
    options=dict(max_drift_fraction=.3,max_container_sd_fraction=.1,max_slope_fraction_per_h=.03,
                 max_reference_difference_fraction=.3)
    return pd.DataFrame(rows),pilot,options


def test_co2_between_container_sd_trend_reference_and_gate():
    data,pilot,options=co2_inputs()
    points,summary=co2_drift(data,pilot,options)
    np.testing.assert_allclose(points.container_sd,.02)
    np.testing.assert_allclose(points.reference_difference,[0.,.03,.06,.12],atol=1e-15)
    row=summary.iloc[0]
    assert row.slope_per_h==pytest.approx(.01)
    assert row.drift_fraction==pytest.approx(.24)
    assert row.verdict=='PASS'
    assert co2_drift(data,pilot,{**options,'max_drift_fraction':.1})[1].iloc[0].verdict=='FAIL'
    assert co2_drift(data,pilot,{})[1].iloc[0].verdict=='INDETERMINATE'
    data['concentration']=data.value*pd.read_csv(ROOT/'tests/data/m6_concentrations.csv').nominal.max()
    data['concentration_status']='quantified'
    data['concentration_unit']='uM TPA equivalent'
    calibrated,converted_summary=co2_drift(data,pilot,options)
    np.testing.assert_allclose(calibrated.concentration_container_sd,2.)
    assert converted_summary.iloc[0].concentration_slope_per_h==pytest.approx(1.)
    assert converted_summary.iloc[0].concentration_max_abs_drift==pytest.approx(12.)
    data.loc[0,'concentration_status']='below_loq'
    assert co2_drift(data,pilot,options)[0].iloc[0].concentration_summary_status=='CENSORED_OR_UNAVAILABLE'


@pytest.mark.parametrize('issue',['duplicates','replicate','unit','pilot','time'])
def test_co2_design_and_unit_guards(issue):
    data,pilot,options=co2_inputs()
    if issue=='duplicates':
        data=pd.concat([data,data.iloc[:1]])
    elif issue=='replicate':
        data=data.iloc[1:]
    elif issue=='unit':
        pilot['unit']='uM'
    elif issue=='pilot':
        pilot['expected_signal']=0
    else:
        data.loc[0,'time_h']=1
    with pytest.raises(InputError):
        co2_drift(data,pilot,options)


def timing_inputs():
    rows=[]
    for time in np.arange(0,601,10):
        for i in range(3):
            rows.append(dict(time_s=time,container_id=f'v{i}',frame_id=f'F{time:03}',metric='u',
                             value=.2+.4*np.exp(-time/20)+i*.0001,unit='chromaticity'))
    blank=pd.DataFrame(dict(blank_id=[f'b{i}' for i in range(20)],metric='u',value=np.linspace(-.003,.003,20),unit='chromaticity'))
    return pd.DataFrame(rows),blank


def test_timing_candidates_and_n_plus_minus_five():
    data,blank=timing_inputs()
    curve,segments,candidates,summary,common=time_color(data,blank,dict(max_gap_s=10),120)
    assert len(curve)==61 and len(segments)==60
    assert 40<common[0][0]<200 and common[-1][1]==595
    assert summary.iloc[0].configured_N_status=='PROPOSED_STABLE'
    assert summary.iloc[0].configured_N_max_change<=summary.iloc[0].blank_sd
    assert candidates.decision.eq('HUMAN_CONFIRMATION_REQUIRED').all()
    assert time_color(data,blank,dict(max_gap_s=10),600)[3].iloc[0].configured_N_status=='OUTSIDE_OBSERVED_WINDOW'
    assert time_color(data,blank,{},120)[3].iloc[0].verdict=='INDETERMINATE'
    assert time_color(data,blank,dict(max_gap_s=5))[3].iloc[0].verdict=='FAIL'


def test_timing_opposite_slopes_not_hidden_by_mean():
    data,blank=timing_inputs()
    data=data[data.container_id.isin(['v0','v1'])].copy()
    data['value']=np.where(data.container_id.eq('v0'),1.,-1.)*data.time_s*.01
    assert data.groupby('time_s').value.mean().eq(0).all()
    *_,summary,common=time_color(data,blank,dict(max_gap_s=10))
    assert summary.iloc[0].verdict=='FAIL' and common==[]
    data=data.drop(data.index[0])
    with pytest.raises(InputError,match='Every timing vessel'):
        time_color(data,blank,dict(max_gap_s=10))


def test_gate_cli_reports_and_unresolved_exit_status(tmp_path,config):
    data,pilot,options=co2_inputs()
    config['input'].update(synthetic=True,dataset='synthetic')
    config['gates']['co2-drift']=options
    settings=saved_settings(tmp_path,config)
    paths=[]
    for name,table in [('data',data),('pilot',pilot)]:
        table['dataset']='synthetic'
        table['synthetic']=True
        path=tmp_path/(name+'.csv')
        table.to_csv(path,index=False)
        paths.append(path)
    result=CliRunner().invoke(app,['gates','co2-drift','--data',str(paths[0]),'--pilot',str(paths[1]),
                                 '--config',str(settings.path),'--fixture',str(ROOT/'config/fixture.yaml'),
                                 '--output',str(tmp_path/'gate')])
    assert result.exit_code==0,result.output+str(result.exception)
    assert json.loads((tmp_path/'gate/decision.json').read_text())['verdict']=='PASS'
    config['gates']['co2-drift']={}
    settings=saved_settings(tmp_path,config)
    _,verdict=run_gate('co2-drift',settings,*paths,tmp_path/'unresolved')
    assert verdict=='INDETERMINATE'


@pytest.mark.parametrize('name',['20260230_S01_F001_1.dng','20261016_S1_F001_1.dng',
                                '20261016_S01_F01_1.dng','20261016_S01_F001_0.dng','sample35.jpg'])
def test_capture_filename_rejects_invalid(name):
    with pytest.raises(InputError):
        parse_capture_filename(name)


def test_capture_filename_has_no_sample_identity():
    record=parse_capture_filename('20261016_S02_F123_4.dng')
    assert record==dict(capture_date='2026-10-16',session_id='S02',frame_id='F123',capture_index=4,extension='dng')
    assert 'sample_id' not in record


def test_exif_app_version_and_rational_settings(tmp_path):
    expected=dict(phone='Camera',app='Capture',app_version='1.2',iso=100,shutter='1/125',focus='manual')
    actual=dict(Model='Camera',Software='Capture 1.2',ISOSpeedRatings='100',ExposureTime='0.008',FocusMode='manual')
    assert acquisition_metadata_flags(actual,expected)==[]
    wrong={**actual,'Software':'Capture 2.0','ISOSpeedRatings':'200'}
    assert set(acquisition_metadata_flags(wrong,expected))=={'EXIF_MISMATCH_APP_VERSION','EXIF_MISMATCH_ISO'}
    assert 'EXIF_UNVERIFIED_FOCUS' in acquisition_metadata_flags({},expected)
    exif=Image.Exif()
    exif[272]='Camera'
    exif[305]='Capture 1.2'
    exif[34665]={33434:1/125,34855:100}
    path=tmp_path/'metadata.jpg'
    Image.new('RGB',(12,12),(100,110,120)).save(path,exif=exif)
    metadata=decode_image(path).exif
    assert metadata['Model']=='Camera' and metadata['Software']=='Capture 1.2'
    assert metadata['ISOSpeedRatings']=='100'
    assert not acquisition_metadata_flags(metadata,{key:expected[key] for key in ('phone','app','app_version','iso','shutter')})


def report_inputs(tmp_path):
    observations,logs,frames=[],[],[]
    for frame in range(1,6):
        path=tmp_path/f'20261016_S01_F{frame:03}_1.jpg'
        Image.new('RGB',(12,12),(120,130,140)).save(path)
        frames.append(dict(image=str(path),image_hash=file_hash(path),metadata='{}',qc_status='pass',qc_reason='',
                           reprojection_error_px=.2,chart_mean_de00=.4))
        for slot,container,sample,role,rgb in [(1,'T01','BLIND_A','sample',[.3+.01*frame,.4,.5]),
                                               (2,'T02','CONTROL','control_neg',[.6,.7,.8])]:
            xyz=np.array(rgb)*.9
            observations.append(dict(image=str(path),slot=str(slot),container_id=container,sample_id=sample,role=role,
                                     direction='0',qc_status='pass',qc_reason='',flags='',
                                     mask_fraction=.01,**representative_metrics(rgb,xyz)))
            logs.append(dict(image=str(path),slot=str(slot),session_id='S01',frame_id=f'F{frame:03}',sample_id=sample,
                             container_id=container,role=role,indicator_added_at='2026-10-16T10:00:00+09:00',
                             captured_at=f'2026-10-16T10:00:{frame:02}+09:00',direction='0',room_temperature_c=23.,
                             operator='operator A',tube_lot='lot X',notes=''))
    observations=pd.DataFrame(observations)
    pairs=frame_differences(observations,dict(mode='pairwise',frame_control='neg'))
    return observations,pd.DataFrame(logs),pairs,pd.DataFrame(frames)


def test_one_row_per_tube_linear_average_and_qc_preserved(tmp_path):
    observations,log,pairs,frames=report_inputs(tmp_path)
    result=tube_table(observations,log,pairs,frames,{},'hash','commit')
    assert len(result)==2 and not result.container_id.duplicated().any()
    sample=result[result.role.eq('sample')].iloc[0]
    expected=representative_metrics(observations[observations.role.eq('sample')][['R','G','B']].mean(),
                                    observations[observations.role.eq('sample')][['X','Y','Z']].mean())
    for key in ('R','X','u','v','L_star','a_star','b_star'):
        assert sample[key]==pytest.approx(expected[key])
    assert sample.deltaA_rgb_R==pytest.approx(-np.log10(expected['R']/.6))
    assert len(json.loads(sample.observation_details))==5
    assert json.loads(sample.observation_details)[0]['mask_fraction']==.01
    assert json.loads(sample.frame_qc_details)[0]['reprojection_error_px']==.2
    assert sample.blind_label=='BLIND_A'
    observations.loc[0,'qc_status']='reject'
    observations.loc[0,'qc_reason']='ARTIFACT'
    result=tube_table(observations,log,pairs,frames,{},'hash','commit')
    row=result[result.role.eq('sample')].iloc[0]
    assert row.rejected and pd.isna(row.concentration) and pd.isna(row.R)
    assert 'ARTIFACT' in row.qc_reason


@pytest.mark.parametrize('issue',['frame','id','duplicate','event','control'])
def test_report_identity_and_ambiguity_guards(tmp_path,issue):
    observations,log,pairs,frames=report_inputs(tmp_path)
    if issue=='frame':
        log.loc[0,'frame_id']='F999'
    elif issue=='id':
        observations.loc[0,'sample_id']='wrong'
    elif issue=='duplicate':
        log=pd.concat([log,log.iloc[:1]])
    elif issue=='event':
        log.loc[2,'indicator_added_at']='2026-10-16T09:59:00+09:00'
    else:
        alternate=pairs.iloc[:1].copy()
        alternate['control_container_id']='T03'
        pairs=pd.concat([pairs,alternate])
    with pytest.raises(InputError):
        tube_table(observations,log,pairs,frames,{},'hash','commit')


def report_case(tmp_path,config):
    observations,log,pairs,frames=report_inputs(tmp_path)
    measurement=tmp_path/'measurement'
    (measurement/'preprocess').mkdir(parents=True)
    for name,table in [('tubes.csv',observations),('capture_log.csv',log),('pair_differences.csv',pairs),('preprocess/frames.csv',frames)]:
        table.to_csv(measurement/name,index=False)
    config=deepcopy(config)
    config['input'].update(synthetic=True,dataset='synthetic')
    settings=saved_settings(tmp_path,config)
    aggregate=tube_table(observations,log,pairs,frames,{},settings.sha256,'commit')
    sample=aggregate[aggregate.role.eq('sample')].copy()
    calibration=tmp_path/'calibration'
    calibration.mkdir()
    features=['u','v','deltaA_rgb_R','deltaA_rgb_G','deltaA_rgb_B']
    sample[['sample_id',*features]].to_csv(calibration/'samples.used.csv',index=False)
    truth=float(pd.read_csv(ROOT/'tests/data/m6_concentrations.csv').nominal.iloc[5])
    prediction=pd.DataFrame([dict(sample_id='BLIND_A',concentration=truth,report=str(truth),status='quantified',
                                   pi_lower=truth*.9,pi_upper=truth*1.1,pi_lower_report=str(truth*.9),
                                   pi_upper_report=str(truth*1.1),pi_lower_censored=False,pi_upper_censored=False,
                                   s=.03,d=.0001,lod=1.,loq=3.,x_basis='nominal',concentration_unit='uM TPA equivalent')])
    prediction.to_csv(calibration/'concentrations.csv',index=False)
    write_json(calibration/'provenance.json',dict(calibration=dict(trajectory_columns=['u','v'],baseline_column='deltaA_rgb_R'),
                                                alternative_columns=['deltaA_rgb_R','deltaA_rgb_G','deltaA_rgb_B']))
    mapping=tmp_path/'private_map.csv'
    pd.DataFrame([dict(blind_label='BLIND_A',true_concentration=truth,concentration_unit='uM TPA equivalent')]).to_csv(mapping,index=False)
    return settings,measurement,calibration,mapping


def test_report_cli_completion_and_separate_unblind(tmp_path,config):
    settings,measurement,calibration,mapping=report_case(tmp_path,config)
    output=tmp_path/'report'
    response=CliRunner().invoke(app,['report','--measurement-dir',str(measurement),'--calibration-dir',str(calibration),
                                    '--config',str(settings.path),'--fixture',str(ROOT/'config/fixture.yaml'),'--output',str(output)])
    assert response.exit_code==0,response.output+str(response.exception)
    table=read_table(output/'results.csv')
    assert 'true_concentration' not in table
    completion=json.loads((output/'completion.json').read_text(encoding='utf-8'))
    assert completion['concentrations_complete']
    unblinded=unblind_report(output,mapping,tmp_path/'unblind')
    assert unblinded.loc[unblinded.blind_label.eq('BLIND_A'),'error'].iloc[0]==0
    assert read_table(output/'results.csv').equals(table)
    metadata=json.loads((tmp_path/'unblind/unblinding.json').read_text(encoding='utf-8'))
    assert metadata['result_hash']==file_hash(output/'results.csv')


def test_unblind_refuses_incomplete_and_tampered_results(tmp_path,config):
    settings,measurement,calibration,mapping=report_case(tmp_path,config)
    with pytest.raises(InputError,match='completion'):
        unblind_report(tmp_path/'absent',mapping,tmp_path/'unblind')
    run_result_report(settings,measurement,tmp_path/'metrics_only')
    with pytest.raises(InputError,match='not complete'):
        unblind_report(tmp_path/'metrics_only',tmp_path/'nonexistent_secret.csv',tmp_path/'unblind')
    run_result_report(settings,measurement,tmp_path/'complete',calibration)
    with (tmp_path/'complete/results.csv').open('a',encoding='utf-8') as stream:
        stream.write('\n')
    with pytest.raises(InputError,match='modified'):
        unblind_report(tmp_path/'complete',tmp_path/'nonexistent_secret.csv',tmp_path/'unblind')


def test_report_rejects_wrong_calibration_aggregate(tmp_path,config):
    settings,measurement,calibration,_=report_case(tmp_path,config)
    samples=read_table(calibration/'samples.used.csv')
    samples['u']+=.1
    samples.to_csv(calibration/'samples.used.csv',index=False)
    with pytest.raises(InputError,match='features do not match'):
        run_result_report(settings,measurement,tmp_path/'report',calibration)


def test_real_m6_prediction_integrates_into_m7_report(tmp_path,config):
    from test_milestone6 import csv_case
    from colorimetry.calibration_report import run_calibration
    input_dir=tmp_path/'m6_input'
    input_dir.mkdir()
    config_path,paths,known=csv_case(input_dir,config)
    sample=read_table(paths[2])
    sample['sample_id']='BLIND_A'
    sample.to_csv(paths[2],index=False)
    row=sample.iloc[0]
    observations,log,pairs,frames=report_inputs(tmp_path)
    rgb=np.array([.6,.7,.8])*10**(-np.array([row.deltaA_rgb_R,row.deltaA_rgb_G,row.deltaA_rgb_B]))
    y=.2
    xyz=np.array([9*row.u*y/(4*row.v),y,y*(12-3*row.u-20*row.v)/(4*row.v)])
    for key,value in representative_metrics(rgb,xyz).items():
        observations.loc[observations.role.eq('sample'),key]=value
    pairs=frame_differences(observations,dict(mode='pairwise',frame_control='neg'))
    measurement=tmp_path/'measurement'
    (measurement/'preprocess').mkdir(parents=True)
    for name,table in [('tubes.csv',observations),('capture_log.csv',log),('pair_differences.csv',pairs),('preprocess/frames.csv',frames)]:
        table.to_csv(measurement/name,index=False)
    settings=load_settings(config_path)
    run_calibration(settings,*paths,tmp_path/'m6',dict(warnings=[]))
    result=run_result_report(settings,measurement,tmp_path/'m7',tmp_path/'m6')
    predicted=result[result.role.eq('sample')].iloc[0]
    assert predicted.pi_lower<=known<=predicted.pi_upper
    assert abs(predicted.concentration-known)<1
    assert predicted.matrix_mismatch
    assert predicted.s>0 and predicted.d>=0
    assert json.loads((tmp_path/'m7/completion.json').read_text())['concentrations_complete']


def test_time_color_cli_common_intervals_and_units(tmp_path,config):
    data,blank=timing_inputs()
    config['input'].update(synthetic=True,dataset='synthetic')
    config['gates']['time-color']['max_gap_s']=10
    config['acquisition']['N_sec']=120
    settings=saved_settings(tmp_path,config)
    for name,table in [('time',data),('blank',blank)]:
        table['dataset']='synthetic'
        table['synthetic']=True
        table.to_csv(tmp_path/(name+'.csv'),index=False)
    result=CliRunner().invoke(app,['gates','time-color','--data',str(tmp_path/'time.csv'),'--blank',str(tmp_path/'blank.csv'),
                                 '--config',str(settings.path),'--fixture',str(ROOT/'config/fixture.yaml'),
                                 '--output',str(tmp_path/'timing')])
    assert result.exit_code==0,result.output+str(result.exception)
    decision=json.loads((tmp_path/'timing/decision.json').read_text())
    assert decision['verdict']=='PASS' and decision['common_N_intervals']
    blank['unit']='wrong'
    with pytest.raises(InputError,match='matching metric units'):
        time_color(data,blank,dict(max_gap_s=10))


def test_v7_cli_and_failed_interior_fold_not_scored(tmp_path,config,monkeypatch):
    import colorimetry.model_selection as selection
    settings,paths=v7_inputs(tmp_path,config)
    result=CliRunner().invoke(app,['v7-compare','--calibration-data',str(paths[0]),'--concentrations',str(paths[1]),
                                 '--blank',str(paths[2]),'--config',str(settings.path),'--fixture',str(ROOT/'config/fixture.yaml'),
                                 '--output',str(tmp_path/'cli')])
    assert result.exit_code==0,result.output+str(result.exception)
    original=selection.predict_candidate
    count=0
    def failed_fold(candidate,model,x,lower,upper):
        nonlocal count
        if candidate['id']=='uv_spline':
            count+=1
            if count==1:
                return np.full(len(x),np.nan),np.zeros(len(x),bool)
        return original(candidate,model,x,lower,upper)
    monkeypatch.setattr(selection,'predict_candidate',failed_fold)
    scores=run_v7(settings,*paths,tmp_path/'missing')
    row=scores[scores.candidate_id.eq('uv_spline')].iloc[0]
    assert row.status=='ineligible' and pd.isna(row.cv_rmse)
    assert row.scored_levels==row.required_levels-1
    assert np.isfinite(row.diagnostic_partial_rmse)
    assert not row.selected


def test_unblind_duplicate_and_unit_mismatch(tmp_path,config):
    settings,measurement,calibration,mapping=report_case(tmp_path,config)
    run_result_report(settings,measurement,tmp_path/'complete',calibration)
    data=read_table(mapping)
    pd.concat([data,data]).to_csv(mapping,index=False)
    with pytest.raises(InputError,match='unique'):
        unblind_report(tmp_path/'complete',mapping,tmp_path/'unblind')
    data['concentration_unit']='different unit'
    data.to_csv(mapping,index=False)
    with pytest.raises(InputError,match='units differ'):
        unblind_report(tmp_path/'complete',mapping,tmp_path/'unblind')
