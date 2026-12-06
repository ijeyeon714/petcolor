"""V7 paired comparison on Colorimetric-CC, nested concentration CV and frozen rules."""
import numpy as np
import pandas as pd

from .calibration import Trajectory, detection_limits, numeric
from .calibration_models import FourPL, GaussianProcess, PLS
from .config import InputError
from .reporting import begin_run, complete_run, markdown_table, read_table, require_columns, write_json

FAMILIES = ('uv', 'Lab', 'deltaA', 'multichannel')
MODELS = ('trajectory_pchip', 'four_pl', 'pls', 'gp')


def selection_rules(config):
    selection = config['selection']
    order = selection.get('simplicity_order', list(FAMILIES))
    tolerance = selection.get('rmse_tolerance_fraction', .10)
    candidates = selection.get('candidates', [])
    if sorted(order) != sorted(FAMILIES) or len(order) != len(FAMILIES):
        raise InputError('simplicity_order must list uv, Lab, deltaA, multichannel once each')
    if type(tolerance) not in (int, float) or not np.isfinite(tolerance) or not 0 <= tolerance <= 1:
        raise InputError('Invalid rmse_tolerance_fraction')
    if not candidates or len({c['id'] for c in candidates}) != len(candidates):
        raise InputError('Specify unique selection.candidates')
    for candidate in candidates:
        if not isinstance(candidate['id'],str) or not candidate['id'].strip():
            raise InputError('Candidate ID must be a nonempty string')
        if candidate['metric'] not in FAMILIES or candidate['model'] not in MODELS:
            raise InputError('Unknown candidate metric/model')
        columns = candidate['columns']
        if not isinstance(columns,list) or not columns or any(not isinstance(key,str) or not key.strip() for key in columns) or len(set(columns)) != len(columns):
            raise InputError('Candidate requires unique feature columns')
        if candidate['model'] == 'four_pl' and (len(columns) != 1 or not columns[0].startswith('deltaA_')):
            raise InputError('4PL baseline requires one deltaA channel')
        if candidate['metric'] == 'uv' and columns != ['u','v']:
            raise InputError('uv candidate requires u/v')
        if candidate['metric'] == 'Lab' and columns != ['L_star','a_star','b_star']:
            raise InputError('Lab candidate requires L_star/a_star/b_star')
    basis = config['calibration']['x_basis']
    unit = config['calibration']['concentration_unit']
    if basis not in ('nominal','hplc') or not unit or unit == 'TBD':
        raise InputError('Explicit calibration x_basis and concentration_unit required')
    return dict(candidates=candidates, simplicity_order=order, rmse_tolerance_fraction=float(tolerance),
                x_basis=basis, concentration_unit=unit, cv='leave one concentration out',
                endpoint_policy='report censored endpoints; score identical interior levels for every candidate',
                failure_policy='any missing interior prediction makes candidate ineligible; no finite-only scoring',
                weighting='equal weight per concentration', pls_tuning='nested interior concentration CV',
                decision='within RMSE band: metric simplicity, LOD, RMSE, model order, candidate ID',
                model_order=list(MODELS), lod='feature spline directional blank sigma; common to models using identical columns',
                scope='V7 candidate comparison on the same CC observations and concentration partitions')


def choose_candidate(scores, rules):
    result = scores.copy()
    result['within_rmse_band'] = False
    result['selected'] = False
    eligible = result.status.eq('available') & np.isfinite(result.cv_rmse) & np.isfinite(result.lod)
    if not eligible.any():
        return result, None
    best = result.loc[eligible,'cv_rmse'].min()
    within = eligible & (result.cv_rmse <= best*(1+rules['rmse_tolerance_fraction']) + max(best,1)*1e-12)
    result.loc[within,'within_rmse_band'] = True
    choices = result.loc[within].copy()
    choices['simplicity'] = choices.metric.map({key:i for i,key in enumerate(rules['simplicity_order'])})
    choices['model_rank'] = choices.model.map({key:i for i,key in enumerate(MODELS)})
    winner = choices.sort_values(['simplicity','lod','cv_rmse','model_rank','candidate_id']).iloc[0].candidate_id
    result.loc[result.candidate_id.eq(winner),'selected'] = True
    return result, str(winner)


def nested_pls(c, x, maximum):
    levels = np.unique(c)
    if len(levels) < 5:
        raise InputError('Nested PLS requires at least five training concentrations')
    scores = {}
    for k in range(1, min(maximum, x.shape[1], 3)+1):
        errors = []
        try:
            for level in levels[1:-1]:
                held = c == level
                model = PLS(c[~held],x[~held],k)
                predicted = model.predict(x[held])
                if np.any((predicted < c[~held].min()) | (predicted > c[~held].max())):
                    raise InputError('PLS inner CV outside training range')
                errors.append(np.mean((predicted-c[held])**2))
            scores[k] = float(np.sqrt(np.mean(errors)))
        except InputError:
            continue
    if not scores:
        raise InputError('PLS_INNER_CV_FAILED')
    selected = min(scores,key=lambda k:(scores[k],k))
    return PLS(c,x,selected), dict(components=selected, inner_cv_rmse=scores)


def fit_candidate(candidate, c, x):
    kind = candidate['model']
    if kind == 'trajectory_pchip':
        return Trajectory(c,x,smoothing=candidate.get('smoothing',1.)), {}
    if kind == 'four_pl':
        return FourPL(c,x[:,0]), {}
    if kind == 'pls':
        maximum = candidate.get('max_components',3)
        if type(maximum) is not int or not 1 <= maximum <= 3:
            raise InputError('PLS max_components must be 1..3')
        return nested_pls(c,x,maximum)
    return GaussianProcess(c,x), {}


def predict_candidate(candidate, model, x, lower, upper):
    kind = candidate['model']
    if kind == 'trajectory_pchip':
        values, projection = model.predict(x)
        valid = projection.boundary == 0
    elif kind == 'four_pl':
        values, boundary = model.predict(x[:,0])
        valid = boundary == 0
    elif kind == 'pls':
        values = model.predict(x)
        valid = np.ones(len(x),bool)
    else:
        values,valid = model.predict(x)
    valid &= np.isfinite(values) & (values >= lower) & (values <= upper)
    values[~valid] = np.nan
    return values, valid


def compare_candidates(cal, blank, rules):
    c = numeric(cal.concentration,1)
    levels = np.unique(c)
    if len(levels) < 6 or levels[0] != 0 or np.any(c < 0):
        raise InputError('V7 requires a zero anchor and at least six concentrations for nested CV')
    if cal.groupby('concentration').size().min() < 2:
        raise InputError('At least two independent replicates per concentration required')
    predictions, summaries, tuning = [], [], []
    for candidate in rules['candidates']:
        name, columns = candidate['id'],candidate['columns']
        x = numeric(cal[columns],2)
        b = numeric(blank[columns],2)
        fold_errors, errors = [], []
        for level in levels:
            held = c == level
            interior = bool(levels[0] < level < levels[-1])
            lower,upper = float(c[~held].min()),float(c[~held].max())
            predicted = np.full(held.sum(),np.nan)
            status, error = 'endpoint_censored', ''
            if interior:
                try:
                    model,details = fit_candidate(candidate,c[~held],x[~held])
                    predicted,valid = predict_candidate(candidate,model,x[held],lower,upper)
                    status = 'available' if valid.all() else 'prediction_unavailable'
                    tuning.append(dict(candidate_id=name,held_out_concentration=float(level),**details))
                    if valid.all():
                        fold_errors.append(float(np.mean((predicted-c[held])**2)))
                    else:
                        errors.append(f'level {level}: prediction unavailable')
                except (ValueError,np.linalg.LinAlgError) as exc:
                    status,error = 'fit_failed',str(exc)
                    errors.append(f'level {level}: {error}')
            for index,value in zip(np.flatnonzero(held),predicted):
                predictions.append(dict(candidate_id=name,observation_id=str(cal.observation_id.iloc[index]),
                                         concentration_id=str(cal.concentration_id.iloc[index]),
                                         truth=float(level), prediction=value, residual=value-level,
                                         scored=interior,status=status,error=error,
                                         training_min=lower,training_max=upper,
                                         report=('< LOQ' if level==levels[0] else '> 상한') if not interior else '',
                                         training_observation_ids=';'.join(cal.loc[~held,'observation_id'].astype(str))))
        lod, warnings = np.nan, []
        try:
            # The same physical feature trajectory defines noise across model alternatives.
            geometry = Trajectory(c,x,smoothing=candidate.get('lod_smoothing',1.))
            limits,_ = detection_limits(geometry,b,blank.frame_id,blank.session_id)
            lod,warnings = limits['lod'],limits['warnings']
        except (ValueError,np.linalg.LinAlgError) as exc:
            errors.append('LOD: '+str(exc))
        complete = len(fold_errors) == len(levels)-2
        summaries.append(dict(candidate_id=name,metric=candidate['metric'],model=candidate['model'],
                              cv_rmse=float(np.sqrt(np.mean(fold_errors))) if complete else np.nan,
                              diagnostic_partial_rmse=float(np.sqrt(np.mean(fold_errors))) if fold_errors else np.nan,
                              lod=lod,status='available' if complete and np.isfinite(lod) else 'ineligible',
                              scored_levels=len(fold_errors),required_levels=len(levels)-2,
                              endpoint_levels=2,error='; '.join(errors),warnings=';'.join(warnings)))
    scores,winner = choose_candidate(pd.DataFrame(summaries),rules)
    return scores,pd.DataFrame(predictions),tuning,winner


def run_v7(settings,calibration_path,concentration_path,blank_path,output,access=None):
    config = settings.values
    if str(config['input']['dataset']).lower() != 'colorimetric-cc':
        raise InputError('MODEL_SELECTION_REQUIRES_COLORIMETRIC_CC; Validation is never selection input')
    rules = selection_rules(config)
    record = begin_run(output,rules,settings)  # Must precede reading any outcome data.
    cal,blank,levels = map(read_table,(calibration_path,blank_path,concentration_path))
    features = list(dict.fromkeys(k for candidate in rules['candidates'] for k in candidate['columns']))
    require_columns(cal,['observation_id','concentration_id','matrix_id','dataset','synthetic',*features])
    require_columns(blank,['blank_id','frame_id','session_id','matrix_id','dataset','synthetic',*features])
    require_columns(levels,['concentration_id',rules['x_basis']])
    if cal.observation_id.duplicated().any() or blank.blank_id.duplicated().any() or levels.concentration_id.duplicated().any():
        raise InputError('Duplicate observation/blank/concentration identity')
    if cal.matrix_id.nunique()!=1 or set(cal.matrix_id)!=set(blank.matrix_id):
        raise InputError('V7 comparison requires one matched, already prepared matrix for calibration and blank')
    for table in (cal,blank):
        if not table.dataset.str.lower().eq('colorimetric-cc').all():
            raise InputError('V7 only reads Colorimetric-CC rows; no Validation leakage')
        if not table.synthetic.astype(str).str.lower().eq(str(config['input']['synthetic']).lower()).all():
            raise InputError('Synthetic/real mismatch')
        if 'true_concentration' in table:
            raise InputError('Blind truth must be kept in a separate correspondence file')
        if 'qc_status' in table and table.qc_status.isin(['reject','rejected','fail']).any():
            raise InputError('Rejected observations require reacquisition; common folds cannot drop them')
    if set(cal.concentration_id) != set(levels.concentration_id):
        raise InputError('Concentration CSV and CC concentration IDs must match')
    levels['concentration'] = numeric(levels[rules['x_basis']],1)
    if levels.concentration.duplicated().any():
        raise InputError('Concentration values must be distinct')
    cal = cal.merge(levels[['concentration_id','concentration']],on='concentration_id',validate='many_to_one')
    scores,predictions,tuning,winner = compare_candidates(cal,blank,rules)
    for table in (scores,predictions):
        table['rule_hash'] = record['rule_hash']
        table['config_hash'] = settings.sha256
        table['code_commit'] = record['code_commit']
        table['concentration_unit'] = rules['concentration_unit']
        table['x_basis'] = rules['x_basis']
    scores.to_csv(output/'candidates.csv',index=False)
    predictions.to_csv(output/'cv_predictions.csv',index=False)
    write_json(output/'fold_tuning.json',tuning)
    selected = next((candidate for candidate in rules['candidates'] if candidate['id']==winner),None)
    write_json(output/'selection.json',dict(selected=selected,rule_hash=record['rule_hash'],
                                          status='selected' if winner else 'NO_ELIGIBLE_CANDIDATE'))
    report = '# V7 모델·지표 비교\n\n'
    report += f'선택: {winner or "선택 보류 — 적격 후보 없음"}. 농도 단위: {rules["concentration_unit"]}.\n\n'
    report += '동일 CC 관측·농도 분할을 모든 후보에 적용했습니다. 외삽 금지 때문에 양 끝 농도는 검열로 기록하고, 모든 후보의 동일한 내부 농도 fold로 RMSE를 계산했습니다. 내부 fold 누락/실패는 해당 후보를 탈락시킵니다.\n\n'
    report += f'최저 RMSE의 {rules["rmse_tolerance_fraction"]:.0%} 이내에서 지표 단순성 → LOD → RMSE → 모델 순서로 선택합니다. PLS 성분 수는 각 외부 fold의 학습 데이터 안에서만 선택합니다.\n\n'
    report += markdown_table(scores[['candidate_id','metric','model','cv_rmse','diagnostic_partial_rmse','lod','scored_levels',
                                      'status','within_rmse_band','selected','error','warnings']])+'\n\n'
    report += '수치는 선택용 CC 교차검증이며 독립 Validation 성능을 뜻하지 않습니다. 이 명령은 준비된 동일 특징의 지표·검량 모델을 비교합니다. 색 보정/ROI/대표값을 한 단계씩 재처리하는 SOP 10.1 비교는 v7-stages를 사용합니다. 최종 측정 설정은 자동으로 바꾸지 않습니다.\n\n'
    report += f'실행 전 선택 규칙 SHA256: `{record["rule_hash"]}`\n'
    (output/'report.md').write_text(report,encoding='utf-8')
    complete_run(output,record,dict(calibration=calibration_path,concentrations=concentration_path,blank=blank_path),
                 stage='MILESTONE_7_V7',selected=winner,synthetic=config['input']['synthetic'],access=access)
    return scores
