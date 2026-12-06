"""Conditional Monte Carlo TPA-equivalent release, reusing M6 joint draws and M8 QC."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import InputError, file_hash
from .reporting import (begin_run, complete_run, markdown_table, read_table, require_columns,
                        verified_completion)
from .uncertainty import CalibrationDistribution, concentration_intervals, finite_numbers


PARAMETERS = ('reaction_volume_ml', 'additional_dilution_factor', 'initial_tpa_equivalent_umol')
DRAW_COLUMNS = ['sample_id', 'reference_sample_id', 'mc_draw', 'calibration_draw', 'calibration_attempt',
                'source_status', 'reference_status', 'source_concentration', 'reference_concentration',
                *PARAMETERS, 'concentration_lower_bound', 'concentration_upper_bound',
                'degradation_pct', 'lower_bound_pct', 'upper_bound_pct', 'draw_status']


def validate_options(options):
    if not isinstance(options, dict):
        raise InputError('A degradation configuration block is required')
    draws = options.get('n_draws')
    if type(draws) is not int or draws < 1000:
        raise InputError('degradation.n_draws must be an integer >= 1000')
    seed = options.get('seed')
    if type(seed) is not int or seed < 0:
        raise InputError('degradation.seed must be a nonnegative integer')
    confidence = options.get('confidence')
    if type(confidence) not in (int, float) or not np.isfinite(confidence) or not 0 < confidence < 1:
        raise InputError('degradation.confidence must be between zero and one')
    factor = options.get('concentration_to_umol_per_l')
    if type(factor) not in (int, float) or not np.isfinite(factor) or factor <= 0:
        raise InputError('Specify degradation.concentration_to_umol_per_l; source units must not be guessed')
    if options.get('concentration_quantity') != 'tpa_equivalent':
        raise InputError('Degradation requires an explicitly declared tpa_equivalent concentration')
    if options.get('positive_inputs_distribution') != 'lognormal':
        raise InputError('Positive input uncertainty must explicitly use lognormal mean/SD')


def validated_plan(table):
    require_columns(table, ['sample_id', *PARAMETERS, *[name + '_sd' for name in PARAMETERS]], 'Degradation inputs')
    if 'true_concentration' in table:
        raise InputError('Blind truth must remain in a separate correspondence file')
    table = table.copy()
    table['sample_id'] = table.sample_id.astype(str)
    if table.sample_id.duplicated().any():
        raise InputError('Use one degradation conversion per sample ID')
    if 'reference_sample_id' not in table:
        table['reference_sample_id'] = ''
    if table.reference_sample_id.isna().any():
        raise InputError('Use an empty reference_sample_id for no additional subtraction')
    table['reference_sample_id'] = table.reference_sample_id.astype(str)
    if table.reference_sample_id.eq(table.sample_id).any():
        raise InputError('A sample cannot be its own subtraction reference')
    for name in PARAMETERS:
        mean = finite_numbers(table[name], name)
        sd = finite_numbers(table[name + '_sd'], name + ' SD')
        if np.any(mean <= 0) or np.any(sd < 0):
            raise InputError('Positive input means must be > 0 and SDs >= 0')
        table[name], table[name + '_sd'] = mean, sd
        group = name + '_group'
        if group not in table:
            table[group] = ''
        if table[group].isna().any():
            raise InputError('Shared uncertainty groups must be explicit strings or empty')
        table[group] = table[group].astype(str)
        for _, shared in table[table[group].ne('')].groupby(group):
            if len(shared[[name, name + '_sd']].drop_duplicates()) != 1:
                raise InputError('Shared uncertainty group has inconsistent mean/SD: ' + group)
    return table


def positive_draws(plan, rng, n_draws):
    """Moment-matched lognormal inputs; zero SD is deterministic, with no clipping."""
    result = {}
    for name in PARAMETERS:
        cache = {}
        # Stable under CSV row reordering. Separate parameter kinds have independent RNG draws.
        for row in plan.sort_values('sample_id').to_dict('records'):
            group = ('shared', row[name + '_group']) if row[name + '_group'] else ('sample', row['sample_id'])
            if group not in cache:
                mean, sd = row[name], row[name + '_sd']
                if sd == 0:
                    values = np.full(n_draws, mean)
                else:
                    variance = np.logaddexp(0., 2*(np.log(sd)-np.log(mean)))
                    if not np.isfinite(variance):
                        raise InputError('Input mean/SD cannot be represented as finite lognormal moments')
                    with np.errstate(over='ignore', under='ignore'):
                        values = rng.lognormal(np.log(mean) - variance/2, np.sqrt(variance), n_draws)
                if not np.isfinite(values).all() or np.any(values <= 0):
                    raise InputError('Nonfinite/zero physical input draws; no draws were discarded')
                cache[group] = values
            result[(row['sample_id'], name)] = cache[group]
    return result


def summarize_intervals(lower, upper, confidence):
    """Quantiles of every interval endpoint; never condition on finite draws."""
    if len(lower) == 0 or np.isnan(lower).any() or np.isnan(upper).any() or np.any(lower > upper):
        raise InputError('Invalid Monte Carlo intervals')
    tail = (1-confidence)/2
    quantile = lambda values, q: float(np.quantile(values, q, method='inverted_cdf'))
    median_lower, median_upper = quantile(lower, .5), quantile(upper, .5)
    low, high = quantile(lower, tail), quantile(upper, 1-tail)
    identified = np.isfinite(median_lower) and median_lower == median_upper
    if identified:
        status, report = 'quantified', f'{median_lower:.8g}%'
    elif np.isneginf(median_lower) and np.isposinf(median_upper):
        status, report = 'unavailable', '미산출 (검열)'
    elif np.isneginf(median_lower):
        status, report = 'upper_bounded', f'< {median_upper:.8g}%'
    elif np.isposinf(median_upper):
        status, report = 'lower_bounded', f'> {median_lower:.8g}%'
    else:
        status, report = 'interval_censored', f'[{median_lower:.8g}, {median_upper:.8g}]% (검열)'
    exact = np.isfinite(lower) & (lower == upper)
    all_exact = bool(exact.all())
    return dict(status=status, report=report, median_pct=median_lower if identified else np.nan,
        median_lower_bound_pct=median_lower, median_upper_bound_pct=median_upper,
        ci_lower_pct=low if np.isfinite(low) else np.nan, ci_upper_pct=high if np.isfinite(high) else np.nan,
        ci_lower_report=f'{low:.8g}%' if np.isfinite(low) else '하한 미확정 (검열)',
        ci_upper_report=f'{high:.8g}%' if np.isfinite(high) else '상한 미확정 (검열)',
        ci_lower_censored=not np.isfinite(low), ci_upper_censored=not np.isfinite(high),
        confidence=confidence, mc_draws=len(lower), exact_draws=int(exact.sum()),
        censored_fraction=float(1-exact.mean()),
        mean_pct=float(lower.mean()) if all_exact else np.nan,
        sd_pct=float(lower.std(ddof=1)) if all_exact else np.nan,
        negative_probability_min=float(np.mean(upper < 0)), negative_probability_max=float(np.mean(lower < 0)),
        above_100_probability_min=float(np.mean(lower > 100)), above_100_probability_max=float(np.mean(upper > 100)))


def monte_carlo(store, plan, qc, options):
    """Reuse a common bootstrap draw across samples and explicit paired references."""
    validate_options(options)
    plan = validated_plan(plan)
    require_columns(qc, ['sample_id', 'role', 'rejected', 'qc_status', 'status'], 'Completed tube QC')
    if qc.sample_id.duplicated().any() or not set(plan.sample_id).issubset(qc.sample_id):
        raise InputError('Degradation plan must identify unique reported tubes')
    if 'true_concentration' in qc:
        raise InputError('Blind truth must remain in a separate correspondence file')
    qc = qc.copy().set_index('sample_id', drop=False)
    rejected = qc.rejected.astype(str).str.lower()
    if not rejected.isin(['true', 'false']).all() or not qc.qc_status.isin(['pass', 'flag', 'reject']).all():
        raise InputError('Invalid rejection/QC status in tube report')
    qc['is_rejected'] = rejected.eq('true') | qc.qc_status.eq('reject') | qc.status.eq('rejected')
    if not qc.loc[plan.sample_id, 'role'].eq('sample').all():
        raise InputError('Degradation targets must have the sample role')
    references = set(plan.reference_sample_id) - {''}
    if not references.issubset(qc.index):
        raise InputError('Subtraction reference is missing from the completed tube report')
    n_draws = options['n_draws']
    rng = np.random.default_rng(options['seed'])
    # One shared index vector preserves common calibration error AND existing sample jitter.
    selected = rng.choice(store.draw_ids, size=n_draws, replace=True)
    physical = positive_draws(plan, rng, n_draws)
    summaries, draws, exported = [], [], {}
    for row in plan.to_dict('records'):
        sample, reference = row['sample_id'], row['reference_sample_id']
        source_qc = qc.loc[sample]
        flags = {flag for sid in (sample, reference) if sid for flag in str(qc.loc[sid].get('flags', '')).split(';') if flag}
        base = dict(sample_id=sample, reference_sample_id=reference, source_status=source_qc.status,
                    interpretation='TPA-equivalent release estimate', unit='%', **{name: row[name] for name in PARAMETERS})
        if source_qc.is_rejected or (reference and qc.loc[reference].is_rejected):
            summaries.append(dict(base, status='rejected', report='기각', median_pct=np.nan, ci_lower_pct=np.nan,
                ci_upper_pct=np.nan, ci_lower_report='기각', ci_upper_report='기각', mc_draws=0, exact_draws=0,
                qc_status='reject', reason='SOURCE_REJECTED' if source_qc.is_rejected else 'REFERENCE_REJECTED',
                flags=';'.join(sorted(flags))))
            continue
        for sid in (sample, reference):
            if not sid:
                continue
            if sid not in set(store.results.sample_id):
                raise InputError('Accepted tube has no calibration distribution: ' + sid)
            predicted = store.results[store.results.sample_id.eq(sid)].iloc[0]
            reported = qc.loc[sid]
            if (reported.status != predicted.status or str(reported.get('x_basis')) != store.basis or
                    str(reported.get('concentration_unit')) != store.unit):
                raise InputError('Report and calibration result status/axis/unit disagree: ' + sid)
            if predicted.status == 'quantified' and not np.isclose(float(reported.concentration), float(predicted.concentration), rtol=1e-10, atol=1e-12):
                raise InputError('Report and calibration concentration disagree: ' + sid)
            exported.setdefault(sid, store.export_distribution(sid))
        source = exported[sample].set_index('draw').loc[selected].reset_index()
        lower, upper = concentration_intervals(source)
        if reference:
            reference_rows = exported[reference].set_index('draw').loc[selected].reset_index()
            ref_lower, ref_upper = concentration_intervals(reference_rows)
            lower, upper = lower-ref_upper, upper-ref_lower
            reference_status = reference_rows.status.to_numpy()
            reference_concentration = pd.to_numeric(reference_rows.concentration, errors='coerce').to_numpy()
        else:
            reference_status, reference_concentration = np.full(n_draws, 'not_subtracted'), np.full(n_draws, np.nan)
        inputs = {name: physical[(sample, name)] for name in PARAMETERS}
        # µM = µmol/L; mL / 1000 = L; fraction * 100 = percent.
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            factor = (options['concentration_to_umol_per_l'] * inputs['additional_dilution_factor'] *
                      (inputs['reaction_volume_ml']/1000) / inputs['initial_tpa_equivalent_umol'] * 100)
        if not np.isfinite(factor).all() or np.any(factor <= 0):
            raise InputError('Physical conversion factor overflow/underflow; no draws were discarded')
        rate_lower, rate_upper = lower*factor, upper*factor
        statistics = summarize_intervals(rate_lower, rate_upper, options['confidence'])
        if statistics['negative_probability_max'] > 0:
            flags.add('NEGATIVE_RELEASE_POSSIBLE')
        if statistics['above_100_probability_max'] > 0:
            flags.add('ABOVE_100_PERCENT_POSSIBLE')
        if statistics['censored_fraction'] > 0:
            flags.add('CENSORED_DRAWS_PROPAGATED')
        flags.add('TPA_EQUIVALENT_RELEASE_PROXY')
        summaries.append(dict(base, **statistics, qc_status='flag', reason=';'.join(sorted(flags)), flags=';'.join(sorted(flags))))
        exact = np.isfinite(rate_lower) & (rate_lower == rate_upper)
        draws.append(pd.DataFrame(dict(sample_id=sample, reference_sample_id=reference,
            mc_draw=np.arange(1, n_draws+1), calibration_draw=selected, calibration_attempt=source.attempt.to_numpy(),
            source_status=source.status.to_numpy(), reference_status=reference_status,
            source_concentration=pd.to_numeric(source.concentration, errors='coerce').to_numpy(),
            reference_concentration=reference_concentration, **inputs,
            concentration_lower_bound=lower, concentration_upper_bound=upper,
            degradation_pct=np.where(exact, rate_lower, np.nan), lower_bound_pct=rate_lower, upper_bound_pct=rate_upper,
            draw_status=np.where(exact, 'quantified', np.where(np.isneginf(rate_lower) & np.isposinf(rate_upper), 'unavailable', 'interval_censored')))))
    return (pd.DataFrame(summaries), pd.concat(draws, ignore_index=True) if draws else pd.DataFrame(columns=DRAW_COLUMNS),
            pd.concat(exported.values(), ignore_index=True) if exported else store.distribution.iloc[:0].copy())


def run_degradation(settings, calibration_dir, report_dir, plan_path, output, access=None):
    options = settings.values.get('degradation')
    validate_options(options)
    rules = dict(kind='degradation_monte_carlo', options=options,
        formula='100 * (C_sample - optional C_reference) * concentration_to_umol_per_l * additional_dilution_factor * reaction_volume_ml / 1000 / initial_tpa_equivalent_umol',
        interpretation='TPA-equivalent release proxy; not a validated PET mass-loss fraction',
        calibration='existing empirical joint draws only; no fitting or additional repositioning noise',
        physical_inputs='moment-matched lognormal mean/SD; independent except same named group within a parameter',
        censoring='all selected draws retained as intervals; no finite-only moments/quantiles or substitution at censor bounds',
        range='negative and >100% rates retained and flagged; no clipping',
        scope='requested Monte Carlo extension; PROMPT milestone 9 agreement statistics remain separate')
    output, report_dir = Path(output), Path(report_dir)
    record = begin_run(output, rules, settings)
    verified_completion(report_dir, required=('qc_log.csv', 'session_qc.csv', 'treatment_qc.csv', 'photometry.used.yaml'))
    report_provenance = json.loads((report_dir/'provenance.json').read_text(encoding='utf-8'))
    report_settings = yaml.safe_load((report_dir/'photometry.used.yaml').read_text(encoding='utf-8'))
    if (report_settings['input']['synthetic'] != settings.values['input']['synthetic'] or
            str(report_settings['input']['dataset']).lower() != str(settings.values['input']['dataset']).lower()):
        raise InputError('Completed report dataset/synthetic status does not match the current access gate')
    store = CalibrationDistribution(calibration_dir)
    if store.provenance.get('synthetic') is not settings.values['input']['synthetic']:
        raise InputError('Calibration synthetic status disagrees with current settings')
    expected = settings.values['calibration']
    if store.unit != expected['concentration_unit'] or store.basis != expected['x_basis']:
        raise InputError('Calibration unit/axis differs from current settings')
    sample_metadata = store.samples
    if (not sample_metadata.dataset.str.lower().eq(str(settings.values['input']['dataset']).lower()).all() or
            not sample_metadata.synthetic.astype(str).str.lower().eq(str(settings.values['input']['synthetic']).lower()).all()):
        raise InputError('Calibration sample dataset/synthetic status disagrees with current access gate')
    warnings = list(store.provenance.get('warnings', []))
    for name in ('concentrations.csv', 'samples.used.csv', 'provenance.json', 'bootstrap_distribution.csv', 'bootstrap_resamples.csv'):
        entry = report_provenance.get('inputs', {}).get('calibration_' + name)
        if entry is None and name.startswith('bootstrap_'):
            warnings.append('LEGACY_REPORT_BOOTSTRAP_HASH_NOT_BOUND:' + name)
        elif entry is None or entry.get('sha256') != file_hash(store.paths[name]):
            raise InputError('Calibration file differs from the source bound to the completed report: ' + name)
    summary, distribution, source = monte_carlo(store, read_table(plan_path), read_table(report_dir/'results.csv'), options)
    for table in (summary, distribution, source):
        table['config_hash'], table['code_commit'] = settings.sha256, record['code_commit']
        table['x_basis'], table['source_concentration_unit'] = store.basis, store.unit
    summary['source_warnings'] = ';'.join(warnings)
    summary.to_csv(output/'degradation.csv', index=False)
    distribution.to_csv(output/'degradation_distribution.csv', index=False)
    source.to_csv(output/'source_distribution.csv', index=False)
    summary[['sample_id', 'status', 'qc_status', 'reason', 'flags', 'source_warnings']].to_csv(output/'qc_log.csv', index=False)
    text = '# 분해율 Monte Carlo — TPA 등가 방출률 추정\n\n'
    text += markdown_table(summary[['sample_id', 'status', 'report', 'ci_lower_report', 'ci_upper_report', 'mc_draws', 'flags']]) + '\n\n'
    text += '입력 농도 × 추가 희석배율 × 반응 부피(L) ÷ 초기 TPA 등가량(µmol) × 100입니다. 선택한 reference가 있을 때만 같은 검량 draw의 농도를 추가 차감합니다. 이미 차분·희석 보정된 입력에 보정을 중복 적용하지 않도록 입력값을 지정해야 합니다.\n\n'
    text += 'Monte Carlo 구간은 기존 검량·재배치 분포와 입력 부피/추가 희석/초기 등가량에 조건부입니다. 분포의 검열 표본을 버리거나 경계값으로 대체하지 않았고, 0–100%로 자르지 않았습니다. draw의 ±inf는 미확정 경계이며 점추정이 아닙니다.\n\n'
    text += 'TPA/MHET/BHET 조성·반응 완결도·PET 질량 손실을 직접 검증한 분해율이 아닙니다. 사용자가 제공한 초기 TPA 등가량과 방출량의 비율입니다. 물리 입력 간 상관은 같은 종류의 명시적 공유 그룹만 반영합니다. 검량 전처리/버퍼 보정/blank LOQ 추정 불확도는 기존 분포의 제한을 그대로 갖습니다.\n\n'
    text += '기각 시료/기각 reference는 행을 보존하고 MC를 계산하지 않습니다. 맹검 대응표는 읽지 않았습니다.\n\n'
    text += '원본 경고: ' + (';'.join(warnings) or '없음') + '\n'
    (output/'report.md').write_text(text, encoding='utf-8')
    inputs = {**{'calibration_' + name: path for name, path in store.paths.items()}, 'plan': plan_path,
              'report_completion': report_dir/'completion.json', 'report_results': report_dir/'results.csv',
              'report_provenance': report_dir/'provenance.json'}
    complete_run(output, record, inputs, stage='MILESTONE_9_REQUESTED_DEGRADATION_EXTENSION',
                 degradation_complete=True, access=access, warnings=warnings)
    return summary
