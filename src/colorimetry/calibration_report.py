"""CSV-based M6 workflow. Concentration values are never embedded in the implementation."""
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from .bootstrap import prediction_bootstrap
from .buffer import fit_buffer_correction
from .calibration import Trajectory, bounded_result, detection_limits
from .calibration_models import FourPL, GaussianProcess, Quantifier, select_pls
from .config import InputError, file_hash, source_provenance
from .matrix import matrix_catalog, matrix_difference
from .reporting import begin_run, complete_run


def read_csv(path, required):
    identifiers = ('observation_id', 'concentration_id', 'sample_id', 'blank_id', 'frame_id', 'session_id', 'matrix_id')
    table = pd.read_csv(path, keep_default_na=False, dtype={key:str for key in identifiers})
    if table.empty or not set(required).issubset(table.columns):
        raise InputError(f'{path}: nonempty CSV requires {", ".join(required)}')
    if table[list(required)].eq('').any().any():
        raise InputError(f'{path}: required CSV fields cannot be empty')
    return table


def numeric_columns(table, columns, label):
    try:
        values = table[columns].to_numpy(float)
    except (ValueError, TypeError) as exc:
        raise InputError(f'{label}: nonnumeric measurements') from exc
    if not np.isfinite(values).all():
        raise InputError(f'{label}: nonfinite measurements')
    table.loc[:, columns] = values
    return values


def observation_table(path, id_column, columns, catalog, synthetic, training=False):
    required = [id_column, 'frame_id', 'session_id', 'matrix_id', 'dataset', 'synthetic', *columns]
    table = read_csv(path, required)
    if table[id_column].duplicated().any():
        raise InputError(f'{id_column} must be unique: one independent observation per row')
    if not table.matrix_id.astype(str).isin(catalog).all():
        raise InputError('Unknown matrix_id')
    table['matrix_id'] = table.matrix_id.astype(str)
    if not table.synthetic.astype(str).str.lower().eq(str(synthetic).lower()).all():
        raise InputError('Synthetic/real observation mismatch')
    if training and not table.dataset.str.lower().isin(['calibration', 'colorimetric-cc']).all():
        raise InputError('Calibration/blank fitting cannot use Validation or evaluation samples')
    if 'true_concentration' in table:
        raise InputError('Blind truth must be kept in a separate correspondence file')
    if 'qc_status' in table and table.qc_status.isin(['reject', 'rejected', 'fail']).any():
        raise InputError('Rejected measurements cannot enter calibration or prediction')
    numeric_columns(table, columns, str(path))
    return table


def repositioning_covariance(samples, columns):
    required = ['reposition_n', 'reposition_sd_source', *[key+'_reposition_sd' for key in columns]]
    if not set(required).issubset(samples):
        raise InputError('Samples require independent repositioning SD, source, and n (not burst/pixel SE)')
    n = samples.reposition_n.to_numpy(float)
    if not np.isfinite(n).all() or np.any(n < 2) or np.any(n != np.floor(n)):
        raise InputError('reposition_n must be an integer >= 2')
    if not samples.reposition_sd_source.eq('independent_repositioning').all():
        raise InputError('Use reposition_sd_source=independent_repositioning')
    sd = numeric_columns(samples, [key+'_reposition_sd' for key in columns], 'Repositioning SD')
    if np.any(sd < 0):
        raise InputError('Repositioning SD cannot be negative')
    covariance = np.array([np.diag(row**2) for row in sd])
    pairs = [(i, j, f'reposition_cov__{a}__{b}') for i, a in enumerate(columns) for j, b in enumerate(columns) if i < j]
    supplied = [name in samples for _, _, name in pairs]
    if any(supplied) and not all(supplied):
        raise InputError('Supply all off-diagonal repositioning covariances or none')
    for i, j, name in pairs:
        if name in samples:
            covariance[:, i, j] = covariance[:, j, i] = numeric_columns(samples, [name], 'Covariance')[:, 0]
    return covariance, 'full measured covariance' if any(supplied) else 'diagonal covariance; channel independence assumed'


def primary_feature_columns(config):
    """Resolve a declared metric/model to measured columns, never silently ignore it."""
    options = config['calibration']
    kind = options.get('model','trajectory_pchip')
    if kind == 'four_pl':
        return [options['baseline_column']]
    if kind in ('pls','gp'):
        return options['alternative_columns']
    metric = str(config['metrics'].get('primary','uv')).lower()
    if metric == 'uv':
        return options.get('trajectory_columns',['u','v'])
    if metric == 'lab':
        return ['L_star','a_star','b_star']
    if metric in ('deltaa','da'):
        declared = options.get('trajectory_columns',[])
        return declared if declared and all(k.startswith('deltaA_') for k in declared) else options['alternative_columns']
    if metric in ('multichannel','multi'):
        return options['alternative_columns']
    raise InputError('Unknown metrics.primary; choose uv, Lab, deltaA or multichannel')


def run_calibration(settings, calibration_path, concentration_path, samples_path, blank_path,
                    output, gate, overlap_path=None):
    conf = settings.values
    options = conf.get('calibration', {})
    if options.get('x_basis') not in ('nominal', 'hplc'):
        raise InputError('calibration.x_basis must explicitly be nominal or hplc')
    unit = options.get('concentration_unit')
    if not isinstance(unit, str) or unit.upper() in ('', 'TBD'):
        raise InputError('Specify calibration.concentration_unit')
    kind = options.get('model', 'trajectory_pchip')
    if kind not in ('trajectory_pchip', 'four_pl', 'pls', 'gp'):
        raise InputError('calibration.model must be trajectory_pchip, four_pl, pls or gp')
    columns = options.get('trajectory_columns', ['u', 'v'])
    baseline = options.get('baseline_column', 'deltaA_rgb_R')
    alternatives_columns = options.get('alternative_columns', columns)
    if (not isinstance(columns, list) or not columns or len(set(columns)) != len(columns)
            or any(not isinstance(k, str) or not k for k in columns)):
        raise InputError('trajectory_columns must list unique measured features')
    if not isinstance(baseline, str) or not baseline.startswith('deltaA_'):
        raise InputError('Single-channel baseline must be a deltaA column')
    if not isinstance(alternatives_columns, list) or not alternatives_columns or len(set(alternatives_columns)) != len(alternatives_columns):
        raise InputError('Specify unique alternative_columns')
    columns = primary_feature_columns(conf)
    features = list(dict.fromkeys([*columns, baseline, *alternatives_columns]))
    synthetic = conf['input']['synthetic']
    catalog = matrix_catalog(conf['matrix'])
    matrix_id = str(options.get('standard_matrix_id', ''))
    if matrix_id not in catalog:
        raise InputError('calibration.standard_matrix_id must identify the standard matrix')
    basis = options['x_basis']
    output = Path(output)
    record = begin_run(output, dict(kind='bounded_calibration', model=kind, primary_columns=columns,
        options=options, gate=gate, resampling='concentration with all replicates; refit configured model',
        alternatives='always report 4PL/PLS/GP; model-specific PI requires measured feature SD and blank',
        failure_policy='record every fit attempt; PI conditional on identifiable refits',
        blinding='never read correspondence file'), settings)
    levels = read_csv(concentration_path, ['concentration_id', basis])
    levels['concentration_id'] = levels.concentration_id.astype(str)
    if levels.concentration_id.duplicated().any():
        raise InputError('Concentration CSV identifiers must be unique')
    values = numeric_columns(levels, [basis], 'Concentration CSV')[:, 0]
    if np.any(values < 0) or len(np.unique(values)) != len(values):
        raise InputError('Concentration CSV must contain distinct nonnegative levels')
    cal = observation_table(calibration_path, 'observation_id', features, catalog, synthetic, training=True)
    if 'concentration_id' not in cal:
        raise InputError('Calibration CSV requires concentration_id')
    cal['concentration_id'] = cal.concentration_id.astype(str)
    if set(cal.concentration_id) != set(levels.concentration_id):
        raise InputError('Concentration list and calibration observations must match exactly')
    if cal.groupby('concentration_id').size().min() < 2:
        raise InputError('Each concentration requires at least two independent replicate observations')
    cal = cal.merge(levels[['concentration_id', basis]].rename(columns={basis:'concentration'}),
                    on='concentration_id', validate='many_to_one')
    samples = observation_table(samples_path, 'sample_id', features, catalog, synthetic)
    if not samples.dataset.str.lower().eq(str(conf['input']['dataset']).lower()).all():
        raise InputError('Sample dataset must match input.dataset and its access gate')
    blank = observation_table(blank_path, 'blank_id', columns, catalog, synthetic, training=True)
    for matrix in blank.matrix_id.unique():
        if matrix_difference(catalog[matrix_id], catalog[matrix])['matrix_mismatch']:
            raise InputError('LOD blank matrix must match the standard matrix')
    correction = None
    enabled = options.get('buffer_correction', {}).get('enabled', False)
    if type(enabled) is not bool:
        raise InputError('buffer_correction.enabled must be boolean')
    if enabled != (overlap_path is not None):
        raise InputError('Enabled buffer correction and --buffer-overlap must be supplied together')
    for matrix in cal.matrix_id.unique():
        comparison = matrix_difference(catalog[matrix_id], catalog[matrix])
        changes = set(filter(None, comparison['matrix_mismatch_fields'].split(';')))
        if changes - ({'reaction_buffer_type', 'reaction_buffer_pH'} if enabled else set()):
            raise InputError('Calibration matrices differ outside the explicit buffer correction')
    if enabled:
        if not {'buffer_type', 'pH'}.issubset(cal):
            raise InputError('Buffer correction needs calibration buffer_type and pH columns')
        overlap = pd.read_csv(overlap_path, keep_default_na=False)
        correction = fit_buffer_correction(overlap, features, options['buffer_correction']['constant_tolerance'])
        for row in cal.itertuples():
            if row.buffer_type != catalog[row.matrix_id]['reaction_buffer_type']:
                raise InputError('Calibration buffer_type disagrees with matrix descriptor')
        allow_ph = options['buffer_correction'].get('allow_ph_extrapolation',False)
        if type(allow_ph) is not bool:
            raise InputError('allow_ph_extrapolation must be boolean')
        cal = correction.apply(cal,allow_ph)  # Only phosphate CALIBRATION points are modified.
    else:
        cal['buffer_correction_applied'] = False
    c = cal.concentration.to_numpy(float)
    x = cal[columns].to_numpy(float)
    smoothing = options.get('smoothing', 1.)
    quantifier = Quantifier(c, x, kind, smoothing, options.get('pls_max_components', 3))
    trajectory = quantifier.geometry
    limits, blank_projection = detection_limits(trajectory, blank[columns].to_numpy(float),
                                               blank.frame_id, blank.session_id)
    limits.update(x_basis=basis, concentration_unit=unit)
    if {'u','v'}.issubset(blank):
        uv_blank = numeric_columns(blank,['u','v'],'Legacy UV blank diagnostic')
        uv_variance = float(np.var(uv_blank,axis=0,ddof=1).sum())
        limits.update(legacy_uv_variance_trace=uv_variance, legacy_uv_three_variance=3*uv_variance,
                      legacy_uv_unit='chromaticity squared; diagnostic only, never concentration LOD')
    loq = limits['loq']
    covariance, noise_note = repositioning_covariance(samples, columns)
    sample_points = samples[columns].to_numpy(float)
    estimated, projected = quantifier.predict(sample_points)
    rows = []
    for i, sample in enumerate(samples.to_dict('records')):
        value, report, status = bounded_result(estimated[i], trajectory.minimum, trajectory.maximum, loq, projected.boundary[i])
        matrix_check = matrix_difference(catalog[matrix_id], catalog[sample['matrix_id']])
        flags = ['trajectory_distance'] if projected.d[i] > trajectory.distance_limit else []
        if matrix_check['matrix_mismatch']:
            flags.append('matrix_mismatch')
        rows.append(dict(sample_id=str(sample['sample_id']), concentration=value, report=report, status=status,
                         s=projected.s[i], d=projected.d[i], d_limit=trajectory.distance_limit,
                         distance_flag=bool(projected.d[i] > trajectory.distance_limit), flags=';'.join(flags),
                         x_basis=basis, concentration_unit=unit, lod=limits['lod'], loq=loq,
                         calibration_min=trajectory.minimum, calibration_max=trajectory.maximum,
                         negative_control_receives_storage_buffer=True, calibration_model=kind, **matrix_check))
    result = pd.DataFrame(rows)
    intervals, distribution, audit = prediction_bootstrap(
        c, x, sample_points, covariance, n_resamples=options.get('bootstrap_resamples', 1000),
        seed=options.get('bootstrap_seed', 0), confidence=options.get('confidence', .95),
        smoothing=smoothing, loq=loq, sample_ids=result.sample_id, model_kind=kind,
        max_components=options.get('pls_max_components', 3),
        max_attempt_multiplier=options.get('bootstrap_max_attempt_multiplier',50))
    result = result.merge(intervals, on='sample_id', validate='one_to_one')
    for table in (distribution, intervals):
        table['x_basis'], table['concentration_unit'] = basis, unit
    alternatives, model_metadata, alternative_draws, alternative_audits = [], {}, [], []
    alternate_x, alternate_samples = cal[alternatives_columns].to_numpy(float), samples[alternatives_columns].to_numpy(float)
    for name in ('deltaA_4pl', 'pls', 'gaussian_process'):
        try:
            boundaries = projected.boundary.copy()
            if name == 'deltaA_4pl':
                alt_kind, alt_columns = 'four_pl', [baseline]
                model = FourPL(c, cal[baseline].to_numpy(float))
                prediction, channel_boundary = model.predict(samples[baseline].to_numpy(float))
                boundaries = np.where(boundaries != 0, boundaries, channel_boundary)
                model_metadata[name] = dict(status='available', column=baseline, parameters=model.parameters.tolist(),
                                            rmse=model.rmse, direction=model.sign)
            elif name == 'pls':
                alt_kind, alt_columns = 'pls', alternatives_columns
                model, scores = select_pls(c, alternate_x, options.get('pls_max_components', 3))
                prediction = model.predict(alternate_samples)
                model_metadata[name] = dict(status='available', components=model.components,
                                            cv='leave one concentration out', cv_rmse=scores)
            else:
                alt_kind, alt_columns = 'gp', alternatives_columns
                model = GaussianProcess(c, alternate_x)
                prediction, within = model.predict(alternate_samples)
                model_metadata[name] = dict(status='available', log_hyperparameters=model.hyperparameters.tolist(),
                                            optimizer=model.optimizer,
                                            domain='training feature convex hull; affine span checked')
            # Each alternative uses its own feature domain, blank and repositioning noise.
            alt_geometry = Trajectory(c, cal[alt_columns].to_numpy(float), smoothing=smoothing)
            alt_projection = alt_geometry.project(samples[alt_columns].to_numpy(float))
            boundaries = np.where(projected.boundary != 0, projected.boundary, alt_projection.boundary)
            if name == 'deltaA_4pl':
                boundaries = np.where(boundaries != 0, boundaries, channel_boundary)
            alt_loq, pi_table, pi_error = 0., None, ''
            try:
                if not set(alt_columns).issubset(blank):
                    raise InputError('Alternative blank features unavailable')
                alt_limits, _ = detection_limits(alt_geometry, blank[alt_columns].to_numpy(float), blank.frame_id, blank.session_id)
                alt_loq = alt_limits['loq']
                alt_cov, alt_noise = repositioning_covariance(samples, alt_columns)
                pi_table, alt_distribution, alt_audit = prediction_bootstrap(c, cal[alt_columns].to_numpy(float),
                    samples[alt_columns].to_numpy(float), alt_cov, n_resamples=options.get('bootstrap_resamples',1000),
                    seed=options.get('bootstrap_seed',0), confidence=options.get('confidence',.95), smoothing=smoothing,
                    loq=alt_loq, sample_ids=result.sample_id, model_kind=alt_kind,
                    max_components=options.get('pls_max_components',3),
                    max_attempt_multiplier=options.get('bootstrap_max_attempt_multiplier',50))
                alt_distribution['model'], alt_audit['model'] = name, name
                alt_distribution['x_basis'], alt_distribution['concentration_unit'] = basis, unit
                alternative_draws.append(alt_distribution)
                alternative_audits.append(alt_audit)
                model_metadata[name]['prediction_interval'] = dict(status='available', noise=alt_noise,
                    successful_refits=int(alt_audit.status.eq('available').sum()), detection_limits=alt_limits)
            except (ValueError, np.linalg.LinAlgError) as exc:
                pi_error = str(exc)
                model_metadata[name]['prediction_interval'] = dict(status='unavailable', error=pi_error)
            for i, value in enumerate(prediction):
                concentration, report, status = bounded_result(value, trajectory.minimum, trajectory.maximum, alt_loq, boundaries[i])
                if name == 'gaussian_process' and not within[i] and boundaries[i] == 0:
                    concentration, report, status = np.nan, '미산출', 'unavailable'
                alternatives.append(dict(sample_id=result.sample_id.iloc[i], model=name,
                    concentration=concentration, report=report, status=status, error='',
                    pi_status='available' if pi_table is not None else 'unavailable', pi_error=pi_error,
                    **(pi_table.set_index('sample_id').loc[result.sample_id.iloc[i]].to_dict() if pi_table is not None else {})))
        except (ValueError, np.linalg.LinAlgError) as exc:
            model_metadata[name] = dict(status='FIT_FAILED', error=str(exc))
            alternatives.extend(dict(sample_id=sample_id, model=name, concentration=np.nan,
                                     report='미산출', status='FIT_FAILED', error=str(exc),
                                     pi_status='unavailable',pi_error=str(exc)) for sample_id in result.sample_id)
    alternatives = pd.DataFrame(alternatives).merge(
        result[['sample_id', 'matrix_mismatch', 'matrix_mismatch_fields', 'flags', 'x_basis', 'concentration_unit']],
        on='sample_id', validate='many_to_one')
    cal_projection = trajectory.calibration_projection
    cal['s'], cal['d'] = cal_projection.s, cal_projection.d
    cal['distance_flag'] = cal.d > trajectory.distance_limit
    blank['s'], blank['d'], blank['directional_s'] = blank_projection.s, blank_projection.d, blank_projection.directional_s
    curve = pd.DataFrame(trajectory.grid_x, columns=columns)
    curve['t'], curve['s'] = trajectory.grid_t, trajectory.arc(trajectory.grid_t)
    curve['concentration'] = trajectory.inverse(curve.s)
    inputs = dict(calibration=calibration_path, concentration_list=concentration_path, samples=samples_path, blank=blank_path)
    if overlap_path:
        inputs['buffer_overlap'] = overlap_path
    warnings = list(limits['warnings'])
    if 'buffer_shift_ph_extrapolated' in cal and cal.buffer_shift_ph_extrapolated.any():
        warnings.append('BUFFER_SHIFT_OUTSIDE_MEASURED_PH_OVERLAP')
    if audit.status.eq('fit_failed').any():
        warnings.append('BOOTSTRAP_REFIT_FAILURES_RECORDED')
    if len(np.unique(c)) != 10 or not cal.groupby('concentration_id').size().eq(3).all():
        warnings.append('CALIBRATION_DESIGN_NOT_10X3')
    if np.any(np.diagonal(covariance, axis1=1, axis2=2) == 0):
        warnings.append('ZERO_REPOSITION_SD')
    provenance = dict(stage='MILESTONE_6_CALIBRATION', synthetic=synthetic, gate=gate,
                      config_hash=settings.sha256, code_commit=record['code_commit'], **source_provenance(),
                      inputs={key:dict(path=str(Path(path).resolve()), sha256=file_hash(path)) for key, path in inputs.items()},
                      calibration=options, matrix=conf['matrix'], detection_limits=limits, warnings=warnings,
                      trajectory=dict(type='cubic smoothing splines', inverse='monotone PCHIP',
                                      columns=columns, total_length=trajectory.total_length,
                                      sigma_perpendicular=trajectory.sigma_perpendicular,
                                      distance_limit=trajectory.distance_limit),
                      buffer_correction=correction.metadata() if correction else None,
                      alternative_models=model_metadata, alternative_columns=alternatives_columns,
                      primary_columns=columns, primary_model=kind,
                      prediction_interval=dict(model=kind, resampling_unit='concentration with all replicates',
                                               successful_refits=int(audit.status.eq('available').sum()), attempts=len(audit),
                                               noise=noise_note, noise_distribution='multivariate Gaussian; measured repositioning SD',
                                               loq='fixed from original blank set',
                                               censoring='all draws retained with bounds; no finite-only percentiles',
                                               conditional_on='preprocessing, buffer correction, smoothing choice, blank LOQ'))
    for table in [result, alternatives, cal, blank, curve, distribution, audit, *alternative_draws, *alternative_audits]:
        table['config_hash'], table['code_commit'] = settings.sha256, record['code_commit']
    for name, tables in [('alternative_bootstrap_distribution.csv', alternative_draws),
                         ('alternative_bootstrap_resamples.csv', alternative_audits)]:
        (pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=['model','draw','status'])).to_csv(output/name,index=False)
    for filename, table in [('concentrations.csv', result), ('alternative_predictions.csv', alternatives),
                            ('calibration_projection.csv', cal), ('blank_projection.csv', blank),
                            ('trajectory.csv', curve), ('bootstrap_distribution.csv', distribution),
                            ('bootstrap_resamples.csv', audit)]:
        table.to_csv(output/filename, index=False)
    for name, path in inputs.items():
        shutil.copyfile(path, output/(name+'.used.csv'))
    shutil.copyfile(settings.path, output/'photometry.used.yaml')
    (output/'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    (output/'detection_limits.json').write_text(json.dumps(limits, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    report = ('# 검량·농도 — 마일스톤 6\n\n'
              + ('합성 검증 결과입니다. 실물 정량 성능을 입증하지 않습니다.\n\n' if synthetic else '')
              + f'x축: {basis}; 단위: {unit}. 농도 목록은 입력 CSV에서 읽었습니다.\n\n'
              + f'스플라인 궤적 + 단조 PCHIP, 농도 단위 재표본 {len(audit)}회 시도 / {len(audit[audit.status.eq("available")])}회 적합 성공.\n\n'
              + f'LOD={limits["lod"]:.8g}, LOQ={loq:.8g}; 궤적 방향 σ_s={limits["sigma_s"]:.8g}.\n\n'
              + f'주 검량 모델: {kind}; 특징: {columns}. 대안 4PL·PLS·GP도 각 모델의 blank와 재배치 SD가 있으면 농도 단위 재표본 PI를 계산합니다. 없으면 PI 미산출 사유를 명시합니다.\n\n'
              + 'bootstrap_distribution.csv는 범위 미만/초과 표본도 상태와 경계값으로 보존합니다. '
                '후속 Monte Carlo에서 미산출/검열 표본을 버리거나 경계값으로 대체하지 마세요.\n\n'
              + f'재배치 잡음: {noise_note}. 버퍼 보정·전처리·blank LOQ 추정의 불확도는 이번 구간에 포함하지 않았습니다.\n\n'
              + '음성군은 효소 대신 같은 보관 버퍼 10 μL를 받는 설정입니다. 매트릭스 불일치 필드는 결과 행에 기록했습니다.\n\n'
              + '경고: ' + (', '.join(warnings + gate.get('warnings', [])) or '없음') + '\n')
    (output/'report.md').write_text(report, encoding='utf-8')
    complete_run(output, record, inputs, **{key:value for key,value in provenance.items() if key != 'inputs'})
    return result
