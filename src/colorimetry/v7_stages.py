"""SOP 10.1 one-stage-at-a-time comparisons from identical CC source images."""
from copy import deepcopy
import json
from pathlib import Path
import re

import pandas as pd
import yaml

from .config import InputError, load_settings
from .model_selection import compare_candidates, choose_candidate, selection_rules
from .preprocess import load_session
from .reporting import begin_run, complete_run, markdown_table, read_table, require_columns, write_json
from .result_report import run_result_report
from .tube_report import run_tubes


ALLOWED = {
    'color_model': ('colormodel.model', 'colormodel.nonlinear_de00', 'colormodel.weights.'),
    'roi': ('tubes.roi_method', 'tubes.profile_enabled', 'tubes.profile_incident_rgb',
            'tubes.width_fraction', 'tubes.end_margin_diameter_frac'),
    'estimator': ('roi.estimator',),
    'metric': ('candidate.metric', 'candidate.columns'),
    'calibration_model': ('candidate.model', 'candidate.max_components', 'candidate.smoothing'),
}


def stage_plan(config):
    """Validate every proposed change before any images or outcomes are read."""
    plan = deepcopy(config.get('selection', {}).get('stage_comparison', {}))
    baseline, variants = plan.get('baseline'), plan.get('variants')
    if not isinstance(baseline, dict) or not isinstance(variants, list) or not variants or not all(isinstance(v,dict) for v in variants):
        raise InputError('selection.stage_comparison requires baseline candidate and explicit variants')
    all_ids = [baseline.get('id')] + [v.get('id') for v in variants]
    if any(not isinstance(v,str) or not re.fullmatch('[a-z0-9_-]+',v) for v in all_ids) or len(set(all_ids)) != len(all_ids):
        raise InputError('V7 stage IDs must be unique safe lowercase names')
    ranks = [plan.get('baseline_simplicity_rank'), *[v.get('simplicity_rank') for v in variants]]
    if any(type(rank) is not int or rank < 0 for rank in ranks):
        raise InputError('Declare nonnegative integer simplicity ranks before V7 data are read')
    for variant in variants:
        stage, changes = variant.get('stage'), variant.get('changes')
        if stage not in ALLOWED or not isinstance(changes,dict) or not changes:
            raise InputError('Each V7 variant requires one declared stage and nonempty changes')
        for key in changes:
            if not isinstance(key,str) or not any(key.startswith(prefix) if prefix.endswith('.') else key == prefix for prefix in ALLOWED[stage]):
                raise InputError('V7 one-stage rule violated: '+key)
    return plan


def variant_settings(settings, baseline, variant, directory):
    values, candidate = deepcopy(settings.values), deepcopy(baseline)
    for path, value in variant.get('changes', {}).items():
        target = candidate if path.startswith('candidate.') else values
        parts = path.split('.')[1:] if path.startswith('candidate.') else path.split('.')
        for part in parts[:-1]:
            if part not in target or not isinstance(target[part],dict):
                raise InputError('Unknown V7 setting path: '+path)
            target = target[part]
        target[parts[-1]] = value
    candidate['id'] = variant['id']
    values['selection']['candidates'] = [candidate]
    selection_rules(values)
    # Resolve the reference before saving the immutable variant settings elsewhere.
    values['chart']['reference_csv'] = str((settings.path.parent/values['chart']['reference_csv']).resolve())
    directory.mkdir(parents=True,exist_ok=True)
    path = directory/'photometry.yaml'
    path.write_text(yaml.safe_dump(values,allow_unicode=True,sort_keys=False),encoding='utf-8')
    return load_settings(path), candidate


def _features(measurement, settings, mapping, directory, gate):
    report = run_result_report(settings,measurement,directory,access=gate)
    # These are independent tubes, not individual burst frames.
    cal, blank = report[report.role.eq('standard')].copy(), report[report.role.eq('blank')].copy()
    require_columns(cal,['sample_id'])
    require_columns(blank,['sample_id'])
    if cal.rejected.any() or blank.rejected.any():
        raise InputError('V7 cannot drop rejected CC/blank tubes; reacquire or compare a predeclared common set')
    if set(mapping.sample_id) != set(cal.sample_id):
        raise InputError('Concentration map must exactly cover independent standard tubes')
    cal = cal.merge(mapping,on='sample_id',validate='one_to_one')
    cal['observation_id'] = cal.sample_id
    blank['blank_id'] = blank.sample_id
    log = read_table(measurement/'capture_log.csv')
    first = log.groupby('sample_id',sort=False).first()
    blank['frame_id'] = blank.sample_id.map(first.frame_id)
    blank['session_id'] = blank.sample_id.map(first.session_id)
    for table in (cal,blank):
        table['dataset'], table['synthetic'] = 'Colorimetric-CC', settings.values['input']['synthetic']
    # Matrix descriptors are shared by the same physical input set in every variant.
    if 'matrix_id' in log:
        for sample, group in log.groupby('sample_id'):
            if group.matrix_id.nunique()!=1:
                raise InputError('V7 sample matrix changed within its burst')
        for table in (cal,blank):
            table['matrix_id'] = table.sample_id.map(first.matrix_id)
        if cal.matrix_id.nunique()!=1 or set(cal.matrix_id)!=set(blank.matrix_id):
            raise InputError('V7 requires one matched CC/blank matrix')
    else:
        raise InputError('V7 capture log requires explicit matrix_id for standards and blanks')
    return cal,blank


def run_stage_v7(settings, fixture, session_path, layout_path, mapping_path, levels_path, output, gate):
    """Reprocess color-model/ROI/estimator alternatives; reuse images for metric/model alternatives."""
    if str(settings.values['input']['dataset']).lower() != 'colorimetric-cc':
        raise InputError('V7 stages require Colorimetric-CC; never Validation')
    plan = stage_plan(settings.values)
    rules = selection_rules(dict(settings.values, selection=dict(settings.values['selection'],candidates=[plan['baseline']])))
    record = begin_run(output,dict(kind='V7_one_stage',plan=plan,scoring=rules,
        source='identical session/layout/independent standards/blanks/concentration folds',
        decision='compare each alternative against the fixed baseline; no automatic combined changes'),settings)
    output = Path(output)
    capture = read_table(layout_path)
    require_columns(capture,['dataset','synthetic'])
    if (not capture.dataset.astype(str).str.lower().eq('colorimetric-cc').all() or
            not capture.synthetic.astype(str).str.lower().eq(str(settings.values['input']['synthetic']).lower()).all()):
        raise InputError('V7 source capture log must contain only matching Colorimetric-CC rows; never Validation')
    session = load_session(session_path,settings.values['input']['synthetic'])
    mapping, levels = read_table(mapping_path), read_table(levels_path)
    require_columns(mapping,['sample_id','concentration_id'])
    if 'true_concentration' in mapping:
        raise InputError('Blind truth must be kept in a separate correspondence file')
    require_columns(levels,['concentration_id',rules['x_basis']])
    if mapping.sample_id.duplicated().any() or levels.concentration_id.duplicated().any():
        raise InputError('V7 duplicate tube or concentration identity')
    if set(mapping.concentration_id)!=set(levels.concentration_id):
        raise InputError('V7 concentration map and list must match')
    levels['concentration'] = pd.to_numeric(levels[rules['x_basis']],errors='raise')
    if levels.concentration.duplicated().any():
        raise InputError('V7 concentrations must be distinct')
    variants = [dict(id=plan['baseline']['id'],stage='baseline',changes={}),*plan['variants']]
    rows, predictions, baseline_data, baseline_score = [], [], None, None
    for variant in variants:
        directory = output/variant['id']
        try:
            variant_config, candidate = variant_settings(settings,plan['baseline'],variant,directory)
            # A recipe variant is a declared CC experiment, never a newly frozen run.
            variant_gate = dict(gate, status='SYNTHETIC' if settings.values['input']['synthetic'] else 'EXPLORATORY',
                config_hash=variant_config.sha256, source_config_hash=settings.sha256,
                warnings=[*gate.get('warnings',[]),'V7_VARIANT_SETTINGS_NOT_FROZEN'])
            if variant['stage'] in ('metric','calibration_model'):
                if baseline_data is None:
                    raise InputError('Baseline measurement unavailable')
                cal, blank = [table.copy() for table in baseline_data]
            else:
                measurement = directory/'measurement'
                run_tubes(session,variant_config,fixture,layout_path,measurement,variant_gate)
                cal,blank = _features(measurement,variant_config,mapping,directory/'report',variant_gate)
                cal = cal.merge(levels[['concentration_id','concentration']],on='concentration_id',validate='many_to_one')
                if variant['stage']=='baseline':
                    baseline_data = cal.copy(),blank.copy()
                elif baseline_data is not None:
                    for table, base, identity in [(cal,baseline_data[0],'observation_id'),(blank,baseline_data[1],'blank_id')]:
                        if set(table[identity])!=set(base[identity]):
                            raise InputError('V7 variants must use identical independent tubes')
            variant_rules = dict(rules,candidates=[candidate])
            score, cv, tuning, _ = compare_candidates(cal,blank,variant_rules)
            row = score.iloc[0].to_dict()
            cv['stage'] = variant['stage']
            predictions.append(cv)
            write_json(directory/'fold_tuning.json',tuning)
        except (ValueError, OSError, KeyError) as exc:
            candidate = deepcopy(plan['baseline'])
            row = dict(candidate_id=variant['id'],metric=candidate['metric'],model=candidate['model'],
                       status='ineligible',cv_rmse=float('nan'),lod=float('nan'),error=str(exc))
        row.update(stage=variant['stage'],changes=json.dumps(variant['changes'],ensure_ascii=False))
        if variant['stage']=='baseline':
            baseline_score = row
        else:
            pair, winner = choose_candidate(pd.DataFrame([baseline_score,row]),rules)
            eligible = pair[pair.within_rmse_band].copy()
            if not eligible.empty:
                eligible['stage_rank'] = [plan['baseline_simplicity_rank'] if v==plan['baseline']['id']
                                          else variant['simplicity_rank'] for v in eligible.candidate_id]
                winner = eligible.sort_values(['stage_rank','lod','cv_rmse','candidate_id']).iloc[0].candidate_id
            row['paired_selected'] = winner or ''
            row['within_rmse_band'] = bool(pair.iloc[1].within_rmse_band)
        rows.append(row)
    scores = pd.DataFrame(rows)
    scores.to_csv(output/'stages.csv',index=False)
    (pd.concat(predictions,ignore_index=True) if predictions else pd.DataFrame(columns=['candidate_id','status'])).to_csv(output/'cv_predictions.csv',index=False)
    (output/'report.md').write_text('# V7 단계별 비교\n\n'+markdown_table(scores)+
        '\n\n각 대안은 고정 baseline에서 한 단계만 바꿉니다. 색 보정·ROI·대표값은 동일 원본을 재처리하고, '
        '지표·검량 모델만 바꿀 때는 baseline 대표값을 재사용합니다. 농도 fold·blank·독립 튜브를 공유합니다. '
            'RMSE 허용폭 안에서 사전에 선언한 단계 단순성 순위→LOD→RMSE로 결정합니다. '
            '미산출 대안도 사유를 보존하며 설정을 자동 변경하거나 Validation을 선택에 사용하지 않습니다.\n',encoding='utf-8')
    inputs = dict(session=session_path,layout=layout_path,concentration_map=mapping_path,concentrations=levels_path,
                  fixture=fixture.path,**{f'image_{i}':path for i,path in enumerate(session.images)})
    complete_run(output,record,inputs,stage='V7_ONE_STAGE_COMPARISON',access=gate)
    return scores
