"""One row per physical tube, log-only sample identity, and post-completion unblinding."""
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .acquisition import acquisition_metadata_flags, parse_capture_filename
from .calibration import numeric
from .config import InputError, file_hash, load_settings
from .metrics import representative_metrics, pair_metrics, RGB, XYZ
from .reporting import begin_run, complete_run, markdown_table, read_table, require_columns, write_json, verified_completion
from .qc import apply_qc, rejection_summary

LOG_COLUMNS=['image','slot','session_id','frame_id','sample_id','container_id','role','indicator_added_at',
             'captured_at','direction','room_temperature_c','operator','tube_lot']
CONCENTRATION_COLUMNS=['concentration','report','status','pi_lower','pi_upper','pi_lower_report','pi_upper_report',
                       'pi_lower_censored','pi_upper_censored','s','d','lod','loq','x_basis','concentration_unit',
                       'matrix_mismatch','matrix_mismatch_fields','confidence','d_limit','distance_flag',
                       'calibration_min','calibration_max','negative_control_receives_storage_buffer',
                       'bootstrap_draws','finite_draws','below_loq_fraction','above_range_fraction','unavailable_fraction']
CONCENTRATION_COLUMNS += ['calibration_model']


def validated_capture_log(table):
    if 'true_concentration' in table:
        raise InputError('Blind truth must be kept in a separate correspondence file')
    require_columns(table,LOG_COLUMNS,'M7 capture log')
    if 'notes' not in table:
        raise InputError('Capture log requires notes (may be empty)')
    log=table.copy()
    for key in ('image','slot','session_id','frame_id','sample_id','container_id','direction'):
        log[key]=log[key].astype(str)
    if log.duplicated(['image','slot']).any():
        raise InputError('Duplicate frame/slot in capture log')
    if log.duplicated(['image','container_id']).any():
        raise InputError('Same tube appears in multiple slots of one frame')
    for row in log.to_dict('records'):
        identity=parse_capture_filename(row['image'])
        if row['session_id']!=identity['session_id'] or row['frame_id']!=identity['frame_id']:
            raise InputError('Filename session/frame disagrees with capture log')
        try:
            added=datetime.fromisoformat(row['indicator_added_at'].replace('Z','+00:00'))
            captured=datetime.fromisoformat(row['captured_at'].replace('Z','+00:00'))
        except ValueError as exc:
            raise InputError('Invalid capture timestamp') from exc
        if added.utcoffset() is None or captured.utcoffset() is None or captured<added:
            raise InputError('Capture timestamps require timezone and chronological order')
        if captured.date().isoformat()!=identity['capture_date']:
            raise InputError('Filename date disagrees with capture timestamp')
    temperature=numeric(log.room_temperature_c,1)
    if np.any(temperature < -273.15):
        raise InputError('Invalid room temperature')
    capture_times=pd.to_datetime(log.captured_at,utc=True)
    if capture_times.groupby(log.image).nunique().gt(1).any():
        raise InputError('One image must have one capture timestamp across slots')
    for _,group in log.groupby('container_id'):
        for key in ('sample_id','role','session_id','indicator_added_at','tube_lot',
                    *(['treatment_group'] if 'treatment_group' in log else [])):
            if group[key].nunique()!=1:
                raise InputError('AMBIGUOUS_TUBE_EVENT: report one sampling/indicator event per physical tube')
    if log.groupby('sample_id').container_id.nunique().gt(1).any():
        raise InputError('Sample IDs must identify one physical tube in this report')
    dates=log.image.map(lambda value: parse_capture_filename(value)['capture_date'])
    if dates.groupby(log.session_id).nunique().gt(1).any():
        raise InputError('A report session_id cannot span multiple capture dates')
    return log


def tube_table(observations,log,pairs,frames,expected,config_hash,commit):
    if any('true_concentration' in table for table in (observations, pairs, frames)):
        raise InputError('Blind truth must be kept in a separate correspondence file')
    log=validated_capture_log(log)
    require_columns(observations,['image','slot','qc_status'])
    observations=observations.copy()
    observations['slot']=observations.slot.astype(str)
    if observations.duplicated(['image','slot']).any():
        raise InputError('Duplicate measurement frame/slot')
    if set(zip(observations.image,observations.slot))!=set(zip(log.image,log.slot)):
        raise InputError('Every measurement frame/slot requires exactly one capture-log row')
    merged=observations.merge(log,on=['image','slot'],suffixes=('_measured',''),validate='one_to_one')
    for key in ('sample_id','container_id','role','direction'):
        if key+'_measured' in merged and not merged[key+'_measured'].astype(str).eq(merged[key].astype(str)).all():
            raise InputError('Measurement identity differs from capture log: '+key)
    require_columns(frames,['image','metadata','qc_status'])
    if frames.image.duplicated().any() or set(frames.image)!=set(log.image):
        raise InputError('Frame metadata must cover every measured image exactly once')
    frame_map=frames.set_index('image')
    rows=[]
    for container,group in merged.groupby('container_id',sort=False):
        frame_group=frame_map.loc[group.image.unique()]
        flags={flag for value in group.get('flags',[]) for flag in str(value).split(';') if flag and flag!='nan'}
        flags.update(flag for value in frame_group.get('flags',[]) for flag in str(value).split(';') if flag and flag!='nan')
        for image,frame in frame_group.iterrows():
            try:
                metadata=json.loads(frame.metadata)
            except (ValueError,TypeError) as exc:
                raise InputError('Invalid recorded EXIF metadata') from exc
            flags.update(acquisition_metadata_flags(metadata,expected))
        rejected=group.qc_status.eq('reject').any() or frame_group.qc_status.eq('reject').any()
        reasons=sorted({str(value) for value in [*group.get('qc_reason',[]),*frame_group.get('qc_reason',[])] if pd.notna(value) and str(value)})
        row=dict(container_id=str(container),sample_id=str(group.sample_id.iloc[0]),blind_label=str(group.sample_id.iloc[0]),
                 role=group.role.iloc[0],n_frames=len(group),n_directions=group.direction.nunique(),
                 rejected=bool(rejected),qc_status='reject' if rejected else 'flag' if flags else 'pass',
                 qc_reason=';'.join(reasons),flags=';'.join(sorted(flags)),
                 config_hash=config_hash,code_commit=commit,
                 observation_details=group.to_json(orient='records',force_ascii=False),
                 frame_qc_details=frame_group.reset_index().to_json(orient='records',force_ascii=False),
                 capture_log=log[log.container_id.eq(container)].to_json(orient='records',force_ascii=False))
        if not rejected:
            require_columns(group,[*RGB,*XYZ])
            values=numeric(group[[*RGB,*XYZ]],2)
            if np.any(values<0):
                raise InputError('Negative representatives must pass the existing M5 policy first')
            # Equal direction weight; aggregate linear representatives, then transform once.
            direction_means=group.groupby('direction')[[*RGB,*XYZ]].mean()
            means=direction_means.mean().to_numpy(float)
            row.update(representative_metrics(means[:3],means[3:]))
        for key in [*RGB,*XYZ,'u','v','L_star','a_star','b_star']:
            row.setdefault(key,np.nan)
        for key in CONCENTRATION_COLUMNS:
            row[key]=np.nan
        row['status']='not_calibrated'
        row['report']='미산출'
        rows.append(row)
    result=pd.DataFrame(rows).set_index('container_id',drop=False)
    require_columns(pairs,['image','active_container_id','primary','qc_status'])
    if 'control_container_id' not in pairs:
        raise InputError('Pair table requires control_container_id, including failed/missing controls')
    primary=pairs.primary.astype(str).str.lower()
    if not primary.isin(['true','false']).all():
        raise InputError('Pair primary field must be boolean')
    primary_pairs=pairs[primary.eq('true')]
    result['pair_qc_details']=''
    for container,row in result.iterrows():
        result.loc[container,'pair_qc_details']=pairs[pairs.active_container_id.astype(str).eq(container)].to_json(orient='records',force_ascii=False)
        candidates=primary_pairs[primary_pairs.active_container_id.astype(str).eq(container)]
        for space,names in [('rgb',RGB),('xyz',XYZ)]:
            for name in names:
                result.loc[container,f'deltaA_{space}_{name}']=np.nan
        if candidates.empty:
            if row.role=='sample':
                result.loc[container,'rejected']=True
                result.loc[container,'qc_status']='reject'
                result.loc[container,'qc_reason']=';'.join(filter(None,[row.qc_reason,'PRIMARY_DIFFERENCE_UNAVAILABLE']))
            continue
        expected_frames=set(merged.loc[merged.container_id.eq(container),'image'])
        if set(candidates.image)!=expected_frames or candidates.image.duplicated().any():
            raise InputError('Every tube frame needs exactly one declared primary pair')
        if candidates.qc_status.eq('reject').any() or candidates.control_container_id.isna().any() or candidates.control_container_id.astype(str).eq('').any():
            result.loc[container,'rejected']=True
            result.loc[container,'qc_status']='reject'
            result.loc[container,'qc_reason']=';'.join(filter(None,[row.qc_reason,'PRIMARY_DIFFERENCE_UNAVAILABLE']))
            continue
        if candidates.control_container_id.nunique()!=1:
            raise InputError('AMBIGUOUS_PRIMARY_CONTROL: preselect a single declared control')
        control=str(candidates.control_container_id.iloc[0])
        if control not in result.index:
            raise InputError('Primary control tube missing from report')
        for image in candidates.image:
            if not ((merged.image.eq(image))&(merged.container_id.eq(control))).any():
                raise InputError('Primary control was not measured in the same frame')
        result.loc[container,'control_container_id']=control
        if row.rejected or result.loc[control,'rejected'] or candidates.qc_status.eq('reject').any():
            result.loc[container,'rejected']=True
            result.loc[container,'qc_status']='reject'
            result.loc[container,'qc_reason']=';'.join(filter(None,[row.qc_reason,'PRIMARY_DIFFERENCE_UNAVAILABLE']))
            continue
        metrics=pair_metrics(row,result.loc[control])
        for key,value in metrics.items():
            result.loc[container,key]=value
        if metrics['metric_flags']:
            result.loc[container,'flags']=';'.join(filter(None,[row['flags'],metrics['metric_flags']]))
            result.loc[container,'qc_status']='flag'
    return result.reset_index(drop=True)


def attach_concentrations(table,calibration_dir,settings=None):
    result=table.copy()
    result['concentration_details']=''
    for key in CONCENTRATION_COLUMNS:
        result[key]=result[key].astype(object)
    prediction=read_table(calibration_dir/'concentrations.csv')
    samples=read_table(calibration_dir/'samples.used.csv')
    if 'true_concentration' in samples or 'true_concentration' in prediction:
        raise InputError('Blind truth must be kept in a separate correspondence file')
    provenance=json.loads((calibration_dir/'provenance.json').read_text(encoding='utf-8'))
    if settings is not None and 'primary_model' in provenance:
        from .calibration_report import primary_feature_columns
        if provenance['primary_model'] != settings.values['calibration'].get('model','trajectory_pchip'):
            raise InputError('Calibration primary model differs from the configured model; re-run calibration')
        if provenance.get('primary_columns') != primary_feature_columns(settings.values):
            raise InputError('Calibration primary features differ from the configured metric; re-run calibration')
        if provenance.get('synthetic') is not settings.values['input']['synthetic']:
            raise InputError('Calibration synthetic/real status differs from the current report')
    require_columns(prediction,['sample_id','status','report','x_basis','concentration_unit'])
    require_columns(samples,['sample_id'])
    if prediction.sample_id.duplicated().any() or samples.sample_id.duplicated().any():
        raise InputError('Concentration input must contain one row per sample')
    if set(prediction.sample_id)!=set(samples.sample_id) or not set(prediction.sample_id).issubset(result.sample_id):
        raise InputError('Concentration/sample/report identity mismatch')
    if not set(result.loc[result.role.eq('sample') & ~result.rejected,'sample_id']).issubset(prediction.sample_id):
        raise InputError('Concentration calculation is incomplete for sample tubes')
    if prediction.concentration_unit.nunique()!=1 or prediction.x_basis.nunique()!=1:
        raise InputError('Concentration results must use one unit and one concentration axis')
    columns=list(dict.fromkeys([*provenance.get('primary_columns',provenance['calibration']['trajectory_columns']),
                                provenance['calibration']['baseline_column'],*provenance['alternative_columns']]))
    for index,row in result.iterrows():
        match=prediction[prediction.sample_id.eq(row.sample_id)]
        if match.empty:
            if row.role=='sample' and row.rejected:
                result.loc[index,'status']='rejected'
                result.loc[index,'concentration_unit']=prediction.iloc[0].concentration_unit
                result.loc[index,'x_basis']=prediction.iloc[0].x_basis
            continue
        result.loc[index,'concentration_details']=match.to_json(orient='records',force_ascii=False)
        if row.rejected:
            result.loc[index,'status']='rejected'
            result.loc[index,'x_basis']=match.iloc[0].x_basis
            result.loc[index,'concentration_unit']=match.iloc[0].concentration_unit
            continue
        source=samples[samples.sample_id.eq(row.sample_id)].iloc[0]
        if not np.allclose(numeric(row[columns],1),numeric(source[columns],1),rtol=1e-7,atol=1e-10):
            raise InputError('Calibration features do not match the reported tube aggregate; re-run calibration on this aggregate')
        record=match.iloc[0]
        if record.status not in ('quantified','below_loq','above_range','unavailable'):
            raise InputError('Unknown concentration result status')
        if record.status=='quantified':
            numeric([record.concentration],1)
        elif record.get('concentration','') not in ('',None) and pd.notna(record.get('concentration')):
            raise InputError('Censored concentration must not contain an extrapolated numeric result')
        for key in CONCENTRATION_COLUMNS:
            if key in record:
                result.loc[index,key]=record[key]
        flags=set(filter(None,str(row['flags']).split(';')))|set(filter(None,str(record.get('flags','')).split(';')))
        result.loc[index,'flags']=';'.join(sorted(flags))
        if flags:
            result.loc[index,'qc_status']='flag'
    return result


def verify_measurement_settings(settings,measurement_dir):
    """Do not relabel old pixel measurements with a different image-processing recipe."""
    source = measurement_dir/'preprocess/photometry.used.yaml'
    if not source.is_file():
        if settings.values['input']['synthetic']:
            return ['LEGACY_SYNTHETIC_MEASUREMENT_SETTINGS_UNVERIFIED']
        raise InputError('Measurement settings snapshot is required for real report reuse')
    before, after = load_settings(source).values, settings.values
    for key in ('input','linearize','colormodel','roi','tubes','darkflat','linear_values','differencing','raw','burst_n','illumination'):
        if before.get(key)!=after.get(key):
            raise InputError('Measurement processing settings changed: '+key+'; reprocess the original images')
    for key in ('chart','metrics'):
        excluded = {'reference_csv'} if key=='chart' else {'primary'}
        if ({k:v for k,v in before[key].items() if k not in excluded} !=
                {k:v for k,v in after[key].items() if k not in excluded}):
            raise InputError('Measurement processing settings changed: '+key+'; reprocess the original images')
    reference = measurement_dir/'preprocess/reference.used.csv'
    expected = (settings.path.parent/after['chart']['reference_csv']).resolve()
    if not reference.is_file() or not expected.is_file() or file_hash(reference)!=file_hash(expected):
        raise InputError('Measurement ColorChecker reference changed or is unavailable')
    return []


def run_result_report(settings,measurement_dir,output,calibration_dir=None,capture_log=None,access=None,reference_data=None):
    rules=dict(kind='tube_report',identity='capture log image/slot only; filenames carry no sample identity',
               averaging='linear representatives per direction, equal direction average, then transform',
               rejection='any rejected observation/frame/control rejects tube',
               blinding='no correspondence map is read; separate unblind command after completion',
               qc=settings.values['qc'], burst_n=settings.values['burst_n'],
               rotation_enabled=settings.values['tubes']['rotation_enabled'],
               capture_N_sec=settings.values['acquisition'].get('N_sec'),
               missing_evidence='flag; incomplete/rejected bursts reject',
               frame_saturation='maximum saturation in sampled chart patches or detected tube ROIs; whole image diagnostic only',
               rejection_bias='sample tube rejection rate above other labeled treatment groups; descriptive warning, no significance claim')
    record=begin_run(output,rules,settings)
    reuse_warnings=verify_measurement_settings(settings,measurement_dir)
    paths=dict(observations=measurement_dir/'tubes.csv',capture_log=capture_log or measurement_dir/'capture_log.csv',
               pairs=measurement_dir/'pair_differences.csv',frames=measurement_dir/'preprocess/frames.csv')
    for name in ('photometry.used.yaml','reference.used.csv'):
        if (measurement_dir/'preprocess'/name).is_file():
            paths['measurement_'+name]=measurement_dir/'preprocess'/name
    observations,log,pairs,frames=[read_table(paths[key]) for key in ('observations','capture_log','pairs','frames')]
    # Layout images are relative to their CSV, never to the shell working directory.
    log['image']=log.image.map(lambda value: str((paths['capture_log'].parent/value).resolve()))
    log=validated_capture_log(log)
    # Recorded EXIF is tied to exact source image bytes, including rejected frames.
    require_columns(frames,['image_hash'])
    for row in frames.itertuples():
        if not Path(row.image).is_file() or file_hash(Path(row.image))!=row.image_hash:
            raise InputError('Source image missing/changed since measurement')
    table=tube_table(observations,log,pairs,frames,settings.values['acquisition'],settings.sha256,record['code_commit'])
    if reuse_warnings:
        table['flags']=table['flags'].map(lambda value:';'.join(filter(None,[value,*reuse_warnings])))
        table.loc[~table.rejected,'qc_status']='flag'
    references=None
    if reference_data is not None:
        paths['reference_data']=reference_data
        references=read_table(reference_data)
    if calibration_dir is not None:
        # Known QC rejections need no fabricated calibration input or prediction.
        # Attach only after checking the measurement rules; then evaluate concentration QC.
        preliminary,pre_audit=apply_qc(table,observations,log,pairs,frames,settings.values,references)
        for index,row in preliminary[preliminary.rejected].iterrows():
            table.loc[index,'rejected']=True
            table.loc[index,'qc_status']='reject'
            reasons=pre_audit[pre_audit.container_id.eq(row.container_id)&pre_audit.status.eq('reject')]
            table.loc[index,'qc_reason']=';'.join(filter(None,[table.loc[index,'qc_reason'],
                *[f'QC_{item.rule.upper()}:{item.reason}' for item in reasons.itertuples()]]))
        table=attach_concentrations(table,calibration_dir,settings)
        for name in ('concentrations.csv','samples.used.csv','provenance.json'):
            paths['calibration_'+name]=calibration_dir/name
        for name in ('bootstrap_distribution.csv','bootstrap_resamples.csv'):
            if (calibration_dir/name).is_file():
                paths['calibration_'+name]=calibration_dir/name
    table,audit=apply_qc(table,observations,log,pairs,frames,settings.values,references)
    table['negative_control_receives_storage_buffer']=settings.values['matrix']['negative_control_receives_storage_buffer']
    sessions,treatments=rejection_summary(table)
    table.to_csv(output/'results.csv',index=False)
    audit.to_csv(output/'qc_log.csv',index=False)
    sessions.to_csv(output/'session_qc.csv',index=False)
    treatments.to_csv(output/'treatment_qc.csv',index=False)
    report='# 튜브별 결과\n\n'
    report+=f'튜브 {len(table)}개, 기각 {table.rejected.sum()}개. 촬영 로그의 시료 ID로 연결했습니다.\n\n'
    report+=markdown_table(table[['container_id','sample_id','role','qc_status','qc_reason','report','pi_lower_report','pi_upper_report','s','d','flags']])+'\n\n'
    report+='results.csv에 선형 RGB·XYZ·u′v′·Lab*·ΔA·농도·예측구간·s/d와 모든 관측/프레임 QC, 촬영 로그, 설정 해시·커밋을 보존했습니다. 기각/불완전 튜브는 농도로 복구하지 않습니다. 맹검 대응표는 읽지 않았습니다.\n'
    report+='\n## 세션별 기각률\n\n'+markdown_table(sessions)+'\n\n'
    report+='## 처리군별 기각률\n\n'+markdown_table(treatments)+'\n\n'
    report+='처리군은 촬영 로그의 treatment_group으로만 연결합니다. 다른 처리군보다 기각률이 높으면 편중 경고를 남기며 유의성 검정을 뜻하지 않습니다. 분모는 프레임 수가 아닌 물리적 튜브 수입니다.\n\n'
    report+='QC별 상태·사유·값·한계는 results.csv의 qc_* 열, 단위·원근거는 qc_log.csv에 있습니다. 누락/TBD는 flag이며 통과로 취급하지 않습니다. SOP 9장의 포화 대상은 샘플링 패치·튜브 ROI이며 마커·배경의 전체 화면 포화율은 진단값으로만 보존합니다.\n'
    (output/'report.md').write_text(report,encoding='utf-8')
    complete_run(output,record,paths,concentrations_complete=calibration_dir is not None,stage='MILESTONE_8_QC_REPORT',access=access,
                 measurement_reuse_warnings=reuse_warnings)
    return table


def unblind_report(report_dir,mapping_path,output):
    """The only entry point that reads a label -> true-concentration correspondence file."""
    completion_path=report_dir/'completion.json'
    completion=verified_completion(report_dir)
    if output.exists() and any(output.iterdir()):
        raise InputError('Use a new empty unblinding output directory')
    results=read_table(report_dir/'results.csv')
    mapping=read_table(mapping_path)  # Read only AFTER verifying completion and the result hashes.
    require_columns(mapping,['blind_label','true_concentration','concentration_unit'])
    if mapping.blind_label.duplicated().any() or results.blind_label.duplicated().any():
        raise InputError('Blind labels must be unique')
    truth=numeric(mapping.true_concentration,1)
    if np.any(truth<0):
        raise InputError('True concentrations must be nonnegative')
    eligible=results.status.ne('not_calibrated')
    if set(mapping.blind_label)!=set(results.loc[eligible,'blind_label']):
        raise InputError('Blind map must exactly cover calculated sample labels')
    joined=results.merge(mapping.rename(columns={'concentration_unit':'truth_unit'}),on='blind_label',how='left',validate='one_to_one')
    quantitative=joined.status.eq('quantified')
    matched=joined.true_concentration.notna()
    if not joined.loc[matched,'concentration_unit'].eq(joined.loc[matched,'truth_unit']).all():
        raise InputError('Blind truth and concentration result units differ')
    joined['error']=np.nan
    joined.loc[quantitative,'error']=numeric(joined.loc[quantitative,'concentration'],1)-numeric(joined.loc[quantitative,'true_concentration'],1)
    output.mkdir(parents=True,exist_ok=True)
    joined.to_csv(output/'unblinded.csv',index=False)
    write_json(output/'unblinding.json',dict(source_completion_hash=file_hash(completion_path),
                                            result_hash=file_hash(report_dir/'results.csv'),mapping_hash=file_hash(mapping_path),
                                            source_rule_hash=completion['rule_hash'],operation='post-completion merge only'))
    (output/'report.md').write_text('# 맹검 해제\n\n농도 계산 완료 파일을 검증한 뒤 대응표를 병합했습니다. 모델을 재학습하거나 설정을 변경하지 않았습니다.\n\n'+
                                   markdown_table(joined[['blind_label','report','true_concentration','truth_unit','error']])+'\n',encoding='utf-8')
    return joined
