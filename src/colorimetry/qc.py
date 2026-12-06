"""M8 tube QC: explicit evidence, missing-data flags, and retained rejection counts."""
from dataclasses import asdict, dataclass
from itertools import combinations
import json

import numpy as np
import pandas as pd

from .colormodel import de00
from .calibration import bounded_result
from .config import InputError
from .reporting import require_columns


@dataclass(frozen=True)
class Decision:
    status: str
    reason: str
    value: float | None = None
    limit: float | None = None
    unit: str = ''
    evidence: str = ''


def finite(value):
    try:
        number = float(value)
        return number if np.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def limit_rule(value, limit, *, unit='', failure='reject', evidence=''):
    """Equality passes. Missing values/thresholds never become zero or a pass."""
    value, limit = finite(value), finite(limit)
    if value is None:
        return Decision('flag', 'EVIDENCE_UNAVAILABLE', value, limit, unit, evidence)
    if limit is None:
        return Decision('flag', 'THRESHOLD_UNRESOLVED', value, limit, unit, evidence)
    if value < 0 or limit < 0:
        raise InputError('QC magnitudes and thresholds must be nonnegative')
    return Decision(failure if value > limit else 'pass', 'LIMIT_EXCEEDED' if value > limit else 'WITHIN_LIMIT',
                    value, limit, unit, evidence)


def aggregate_limit(table, column, limit, *, unit='', failure='reject'):
    values = pd.to_numeric(table[column], errors='coerce').to_numpy(float) if column in table else np.array([])
    valid = values[np.isfinite(values)]
    decision = limit_rule(float(valid.max()) if len(valid) else None, limit, unit=unit, failure=failure,
                          evidence=json.dumps(dict(column=column, n_expected=len(table), n_finite=len(valid))))
    if decision.status == 'pass' and len(valid) != len(table):
        return Decision('flag', 'INCOMPLETE_EVIDENCE', decision.value, decision.limit, unit, decision.evidence)
    return decision


def range_rule(row):
    """Recheck numeric bounds even when an imported prediction says 'quantified'."""
    if row.status != 'quantified':
        return Decision('flag', str(row.status).upper()), None
    value = finite(row.get('concentration'))
    if value is None:
        return Decision('reject', 'QUANTIFIED_VALUE_UNAVAILABLE'), None
    lower, upper, loq = [finite(row.get(key)) for key in ('calibration_min', 'calibration_max', 'loq')]
    if lower is not None and upper is not None and lower > upper:
        raise InputError('Calibration minimum exceeds maximum')
    bounds = (lower if lower is not None else -np.inf,
              upper if upper is not None else np.inf, loq if loq is not None else -np.inf)
    normalized = bounded_result(value, *bounds)
    evidence = json.dumps(dict(minimum=lower, maximum=upper, loq=loq, imported_status=row.status))
    if normalized[2] != 'quantified':
        threshold = upper if normalized[2] == 'above_range' else max(bounds[0], bounds[2])
        return Decision('flag', normalized[2].upper(), value, threshold,
                        str(row.get('concentration_unit', '')), evidence), (normalized, bounds)
    complete = all(value is not None for value in (lower, upper, loq))
    return Decision('pass' if complete else 'flag', 'WITHIN_RANGE' if complete else 'RANGE_LIMITS_UNAVAILABLE',
                    value, upper, str(row.get('concentration_unit', '')), evidence), (normalized, bounds)


def validate_options(options):
    if not isinstance(options, dict):
        raise InputError('qc must be a mapping')
    for key in ('mask_fraction_max', 'chart_mean_de00_max', 'chart_neutral_de00_max',
                'frame_saturation_max', 'session_model_de00_max', 'control_de00_max',
                'burst_sd_max', 'timing_tolerance_s', 'horizontal_asymmetry_max',
                'rotation_de00_max', 'reference_sigma_multiplier'):
        value = options.get(key, 'TBD')
        if value != 'TBD' and (isinstance(value, bool) or not isinstance(value, (int, float)) or
                               finite(value) is None or float(value) < 0):
            raise InputError('Invalid qc.' + key)
    for key in ('mask_fraction_max', 'frame_saturation_max'):
        value = finite(options.get(key))
        if value is not None and value > 1:
            raise InputError('QC fractions must be <= 1')
    if not isinstance(options.get('thresholds_validated', False), bool):
        raise InputError('qc.thresholds_validated must be boolean')
    columns = options.get('burst_columns', ['u', 'v'])
    if not isinstance(columns, list) or not columns or len(set(columns)) != len(columns) or any(
            column not in ('R', 'G', 'B', 'X', 'Y', 'Z', 'u', 'v', 'L_star', 'a_star', 'b_star') for column in columns):
        raise InputError('qc.burst_columns must be unique measured numeric columns')
    if not isinstance(options.get('reference_metric', 'TBD'), str):
        raise InputError('qc.reference_metric must name an explicit scalar metric')


def reference_decisions(data, options, session_ids):
    """Independent blank replicate SD in the SAME scalar metric as the reference.

    One input row is one independently prepared blank, or one reference burst
    mean. Repeated frames must be aggregated before this CSV is supplied.
    """
    missing = Decision('flag', 'REFERENCE_EVIDENCE_UNAVAILABLE')
    result = {session: dict(reference_previous=missing, reference_end=missing) for session in session_ids}
    if data is None:
        return result
    required = ['session_id', 'source_session_id', 'reference_id', 'phase', 'replicate_id',
                'metric', 'value', 'captured_at']
    require_columns(data, required, 'QC reference evidence')
    if not data.phase.isin(['previous', 'start', 'end', 'blank']).all():
        raise InputError('Reference phase must be previous/start/end/blank')
    if not set(data.session_id).issubset(session_ids):
        raise InputError('Reference evidence names an unmeasured session')
    if data.duplicated(['session_id', 'reference_id', 'phase', 'replicate_id']).any():
        raise InputError('Reference/blank replicate IDs must be unique within phase')
    data = data.copy()
    try:
        from datetime import datetime
        timestamps = [datetime.fromisoformat(str(value).replace('Z', '+00:00')) for value in data.captured_at]
        if any(value.utcoffset() is None for value in timestamps):
            raise ValueError('timezone missing')
        data['time'] = pd.to_datetime(timestamps, utc=True)
    except (TypeError, ValueError) as exc:
        raise InputError('Reference timestamps require an explicit timezone') from exc
    data['value'] = pd.to_numeric(data.value, errors='coerce')
    if not np.isfinite(data.value).all():
        raise InputError('Reference values must be finite')
    metric = options.get('reference_metric', 'TBD')
    if metric == 'TBD':
        return {session: {key: Decision('flag', 'REFERENCE_METRIC_UNRESOLVED') for key in values}
                for session, values in result.items()}
    if not data.metric.eq(metric).all():
        raise InputError('Reference and blank must use qc.reference_metric in identical units')
    for session, session_data in data.groupby('session_id'):
        decisions = {'reference_previous': [], 'reference_end': []}
        for reference_id, group in session_data.groupby('reference_id'):
            phases = {phase: group[group.phase.eq(phase)] for phase in ('previous', 'start', 'end', 'blank')}
            for phase, rows in phases.items():
                if not rows.empty and ((phase != 'previous' and not rows.source_session_id.eq(session).all()) or
                                       (phase == 'previous' and (rows.source_session_id.eq(session).any() or rows.source_session_id.nunique() != 1))):
                    raise InputError('Reference source session does not match declared phase')
            blank = phases['blank']
            sigma = finite(blank.value.std(ddof=1)) if len(blank) >= 2 else None
            multiplier = finite(options.get('reference_sigma_multiplier'))
            threshold = sigma * multiplier if sigma is not None and sigma > 0 and multiplier is not None else None
            for key, phase in (('reference_previous', 'previous'), ('reference_end', 'end')):
                start, other = phases['start'], phases[phase]
                difference = None
                if not start.empty and not other.empty:
                    if ((phase == 'previous' and other.time.max() >= start.time.min()) or
                            (phase == 'end' and other.time.min() <= start.time.max())):
                        raise InputError('Reference phase timestamps are out of order')
                    difference = abs(float(other.value.mean() - start.value.mean()))
                evidence = json.dumps(dict(reference_id=reference_id, metric=metric, blank_n=len(blank),
                    blank_sd=sigma, means={p: float(rows.value.mean()) if len(rows) else None for p, rows in phases.items()}))
                decisions[key].append(limit_rule(difference, threshold, unit=metric, evidence=evidence,
                                                failure='flag' if key == 'reference_end' else 'reject'))
        for key, values in decisions.items():
            worst = max(values, key=lambda value: ({'pass': 0, 'flag': 1, 'reject': 2}[value.status], value.value or 0))
            result[session][key] = Decision(worst.status, worst.reason, worst.value, worst.limit, worst.unit,
                                           json.dumps([asdict(value) for value in values]))
    return result


def _burst(group, config):
    columns = config['qc'].get('burst_columns', ['u', 'v'])
    values, decisions = [], []
    group = group.copy()
    if 'burst_id' not in group:
        group['burst_id'] = '0'
    for _, burst in group.groupby(['direction', 'burst_id'], dropna=False):
        evidence = dict(direction=str(burst.direction.iloc[0]), burst_id=str(burst.burst_id.iloc[0]), n=len(burst))
        if len(burst) != config['burst_n'] or len(burst) < 2:
            decision = Decision('reject', 'INCOMPLETE_BURST', float(len(burst)), float(config['burst_n']), 'frames')
        elif burst.qc_status.eq('reject').any():
            decision = Decision('reject', 'REJECTED_BURST')
        elif not set(columns).issubset(burst):
            decision = Decision('flag', 'BURST_VALUES_UNAVAILABLE')
        else:
            array = burst[columns].apply(pd.to_numeric, errors='coerce').to_numpy(float)
            if not np.isfinite(array).all():
                decision = Decision('flag', 'BURST_VALUES_UNAVAILABLE')
            else:
                sd = array.std(axis=0, ddof=1)
                evidence.update(sd=dict(zip(columns, sd.tolist())), norm_sd=float(np.linalg.norm(sd)))
                decision = limit_rule(evidence['norm_sd'], config['qc'].get('burst_sd_max'), unit='L2 SD of ' + ','.join(columns))
        values.append(dict(**evidence, status=decision.status, reason=decision.reason))
        decisions.append(decision)
    worst = max(decisions, key=lambda value: ({'pass': 0, 'flag': 1, 'reject': 2}[value.status], value.value or 0))
    return Decision(worst.status, worst.reason, worst.value, worst.limit, worst.unit, json.dumps(values))


def _rotation(group, config):
    if not config['tubes']['rotation_enabled']:
        return Decision('flag', 'ROTATION_NOT_ACQUIRED')
    if group.direction.nunique() != 3:
        return Decision('reject', 'ROTATION_REQUIRES_THREE_DIRECTIONS', float(group.direction.nunique()), 3, 'directions')
    if group.qc_status.eq('reject').any():
        return Decision('flag', 'ROTATION_VALUES_UNAVAILABLE')
    values = group[['X', 'Y', 'Z']].apply(pd.to_numeric, errors='coerce')
    if not np.isfinite(values.to_numpy()).all():
        return Decision('flag', 'ROTATION_VALUES_UNAVAILABLE')
    means = values.groupby(group.direction).mean()
    distances = [dict(a=str(a), b=str(b), de00=float(de00(means.loc[a].to_numpy(), means.loc[b].to_numpy())))
                 for a, b in combinations(means.index, 2)]
    return limit_rule(max(value['de00'] for value in distances), config['qc'].get('rotation_de00_max'),
                      unit='deltaE00', failure='flag', evidence=json.dumps(distances))


def apply_qc(table, observations, log, pairs, frames, config, references=None):
    """Return tube results and a long-form audit log; never remove rejected rows."""
    options = config['qc']
    validate_options(options)
    result = table.copy()
    for column in ('report', 'pi_lower_report', 'pi_upper_report', 'pi_lower_censored', 'pi_upper_censored'):
        result[column] = result[column].astype(object)
    merged = observations.drop(columns=[key for key in ('session_id', 'treatment_group') if key in observations]).merge(
        log[['image', 'slot', 'session_id']], on=['image', 'slot'], validate='one_to_one')
    reference = reference_decisions(references, options, set(log.session_id))
    events = []
    for index, row in result.iterrows():
        group = merged[merged.container_id.eq(row.container_id)]
        captures = log[log.container_id.eq(row.container_id)]
        session = str(captures.session_id.iloc[0])
        result.loc[index, 'session_id'] = session
        result.loc[index, 'treatment_group'] = str(captures.treatment_group.iloc[0]) if 'treatment_group' in captures else ''
        frame_group = frames[frames.image.isin(group.image)]
        status = 'reject' if row.rejected else 'flag' if row.qc_status == 'flag' else 'pass'
        decisions = dict(upstream=Decision(status, row.qc_reason or ('UPSTREAM_FLAGS' if status == 'flag' else 'ACCEPTED')),
                         **reference[session])
        for key, column, limit, unit in (
                ('frame_saturation', 'patch_saturation_fraction', 'frame_saturation_max', 'fraction'),
                ('chart_mean', 'chart_mean_de00', 'chart_mean_de00_max', 'deltaE00'),
                ('chart_neutral', 'chart_neutral_de00', 'chart_neutral_de00_max', 'deltaE00'),
                ('model_drift', 'session_start_de00_max', 'session_model_de00_max', 'deltaE00')):
            decisions[key] = aggregate_limit(frame_group, column, options.get(limit), unit=unit,
                                             failure='flag' if key == 'model_drift' else 'reject')
        roi_saturation = aggregate_limit(merged[merged.image.isin(group.image)], 'saturation_fraction',
                                         options.get('frame_saturation_max'), unit='fraction')
        patch_saturation = decisions['frame_saturation']
        if roi_saturation.status == 'reject' or patch_saturation.status != 'reject':
            candidates = [patch_saturation, roi_saturation]
            rank = {'pass':0, 'flag':1, 'reject':2}
            worst = max(candidates, key=lambda item:rank[item.status])
            decisions['frame_saturation'] = Decision(worst.status, worst.reason,
                max((d.value for d in candidates if d.value is not None),default=None), worst.limit,
                'fraction', json.dumps(dict(scope='sampled chart patches and all detected ROIs in frame',
                    patch=asdict(patch_saturation), roi=asdict(roi_saturation))))
        frame_observations = merged[merged.image.isin(group.image)]
        upstream_reasons = [*frame_group.get('qc_reason',[]),*frame_observations.get('qc_reason',[])]
        if any(any(code in str(reason) for code in ('CHART_SATURATION','ROI_SATURATION')) for reason in upstream_reasons):
            decisions['frame_saturation'] = Decision('reject','SATURATION_DETECTED_UPSTREAM',
                decisions['frame_saturation'].value, finite(options.get('frame_saturation_max')), 'fraction',
                json.dumps(dict(reasons=list(map(str,upstream_reasons)),scope='patches and ROIs')))
        decisions['masking'] = aggregate_limit(group, 'mask_fraction', options.get('mask_fraction_max'), unit='fraction')
        decisions['asymmetry'] = aggregate_limit(group, 'horizontal_asymmetry_rgb', options.get('horizontal_asymmetry_max'),
                                                unit='linear RGB distance', failure='flag')
        decisions['burst'] = _burst(group, config)
        decisions['rotation'] = _rotation(group, config)
        elapsed = (pd.to_datetime(captures.captured_at, utc=True) - pd.to_datetime(captures.indicator_added_at, utc=True)).dt.total_seconds()
        target = finite(config['acquisition'].get('N_sec'))
        decisions['timing'] = (limit_rule(float(abs(elapsed-target).max()), options.get('timing_tolerance_s'), unit='s',
            evidence=json.dumps(dict(N_sec=target, elapsed_s=elapsed.tolist()))) if target is not None else
            Decision('flag', 'CAPTURE_N_UNRESOLVED', evidence=json.dumps(dict(elapsed_s=elapsed.tolist()))))
        # Reuse M5's per-frame heat-vs-negative pairs, never average active pairs to infer controls.
        control_pairs = pairs[pairs.image.isin(group.image)]
        if {'active_role', 'control_role'}.issubset(control_pairs):
            control_pairs = control_pairs[control_pairs.active_role.eq('control_heat') & control_pairs.control_role.eq('control_neg')]
        else:
            control_pairs = control_pairs.iloc[:0]
        complete = (set(control_pairs.image) == set(group.image) and not control_pairs.qc_status.eq('reject').any())
        decisions['controls'] = aggregate_limit(control_pairs[~control_pairs.qc_status.eq('reject')], 'de00',
                                               options.get('control_de00_max'), unit='deltaE00')
        if not complete and decisions['controls'].status != 'reject':
            decisions['controls'] = Decision('flag', 'EVIDENCE_UNAVAILABLE')
        quantitative = row.role == 'sample' or row.status != 'not_calibrated'
        decisions['trajectory'] = (limit_rule(row.get('d'), row.get('d_limit'), failure='flag', unit='trajectory feature distance')
                                   if quantitative else Decision('pass', 'NOT_APPLICABLE'))
        decisions['range'], normalization = range_rule(row) if quantitative else (Decision('pass', 'NOT_APPLICABLE'), None)
        if normalization is not None:
            normalized, bounds = normalization
            result.loc[index, 'concentration'], result.loc[index, 'report'], result.loc[index, 'status'] = normalized
            for endpoint in ('lower', 'upper'):
                value = finite(row.get('pi_' + endpoint))
                if value is not None:
                    number, text, state = bounded_result(value, *bounds)
                    result.loc[index, 'pi_' + endpoint] = number
                    result.loc[index, 'pi_' + endpoint + '_report'] = text
                    result.loc[index, 'pi_' + endpoint + '_censored'] = state != 'quantified'
        mismatch = str(row.get('matrix_mismatch', '')).lower()
        decisions['matrix'] = (Decision('flag', 'MATRIX_MISMATCH') if mismatch == 'true' else
                               Decision('pass', 'MATRIX_MATCH') if mismatch == 'false' else
                               Decision('flag', 'MATRIX_UNVERIFIED') if quantitative else Decision('pass', 'NOT_APPLICABLE'))
        decisions['threshold_validation'] = Decision('pass', 'VALIDATED') if options.get('thresholds_validated') is True else Decision('flag', 'QC_THRESHOLDS_UNVALIDATED')
        for name, decision in decisions.items():
            events.append(dict(container_id=row.container_id, sample_id=row.sample_id, session_id=session,
                               rule=name, **asdict(decision)))
    audit = pd.DataFrame(events)
    rejected = set(audit.loc[audit.status.eq('reject'), 'container_id'])
    flagged = set(audit.loc[audit.status.eq('flag'), 'container_id'])
    for row in result.itertuples():
        control = getattr(row, 'control_container_id', None)
        if row.role == 'sample':
            decision = (Decision('reject', 'PRIMARY_CONTROL_REJECTED') if control in rejected else
                        Decision('flag','PRIMARY_CONTROL_FLAGGED') if control in flagged else
                        Decision('pass', 'UPSTREAM_PAIR_CHECK_RETAINED'))
            events.append(dict(container_id=row.container_id, sample_id=row.sample_id, session_id=row.session_id,
                               rule='primary_control', **asdict(decision)))
    audit = pd.DataFrame(events)
    wide = []
    for index, row in result.iterrows():
        rows = audit[audit.container_id.eq(row.container_id)]
        values = {}
        for event in rows.to_dict('records'):
            for key in ('status', 'reason', 'value', 'limit'):
                values[f"qc_{event['rule']}_{key}"] = event[key]
        wide.append(values)
        reasons = [f"QC_{event.rule.upper()}:{event.reason}" for event in rows.itertuples() if event.status != 'pass']
        flags = set(filter(None, str(row['flags']).split(';'))) | set(reasons)
        is_rejected = row.rejected or rows.status.eq('reject').any()
        result.loc[index, 'rejected'] = bool(is_rejected)
        result.loc[index, 'qc_status'] = 'reject' if is_rejected else 'flag' if flags else 'pass'
        result.loc[index, 'flags'] = ';'.join(sorted(flags))
        result.loc[index, 'qc_reason'] = ';'.join(filter(None, [row.qc_reason, *reasons]))
        if is_rejected:
            # Preserve measurements and original prediction JSON for audit, but never present
            # a rejected tube/control as a usable concentration or interval.
            for key in ('concentration', 'pi_lower', 'pi_upper'):
                result.loc[index, key] = np.nan
            for key in ('report', 'pi_lower_report', 'pi_upper_report'):
                result.loc[index, key] = '기각'
            if row.role == 'sample' or row.status != 'not_calibrated':
                result.loc[index, 'status'] = 'rejected'
    return pd.concat([result, pd.DataFrame(wide, index=result.index)], axis=1), audit


def rejection_summary(table):
    """Tube-level denominators; treatment labels must come from the capture log."""
    sessions, treatments = [], []
    for session, group in table.groupby('session_id', sort=False):
        samples = group[group.role.eq('sample')]
        missing = samples.treatment_group.isna() | samples.treatment_group.astype(str).str.strip().eq('')
        warnings = ['TREATMENT_GROUP_UNAVAILABLE'] if missing.any() else []
        for treatment, subset in samples[~missing].groupby('treatment_group', sort=False):
            other = samples[~missing & samples.treatment_group.ne(treatment)]
            rate = float(subset.rejected.mean())
            other_rate = float(other.rejected.mean()) if len(other) else None
            bias = bool(other_rate is not None and rate > other_rate and subset.rejected.any())
            if bias:
                warnings.append('REJECTION_IMBALANCE:' + str(treatment))
            treatments.append(dict(session_id=session, treatment_group=treatment, n_tubes=len(subset),
                n_rejected=int(subset.rejected.sum()), rejection_rate=rate, other_n_tubes=len(other),
                other_rejection_rate=other_rate, warning='REJECTION_IMBALANCE' if bias else ''))
        sessions.append(dict(session_id=session, n_tubes=len(group), n_rejected=int(group.rejected.sum()),
            rejection_rate=float(group.rejected.mean()), n_samples=len(samples),
            n_samples_rejected=int(samples.rejected.sum()), warning=';'.join(warnings)))
    return pd.DataFrame(sessions), pd.DataFrame(treatments, columns=['session_id', 'treatment_group', 'n_tubes',
        'n_rejected', 'rejection_rate', 'other_n_tubes', 'other_rejection_rate', 'warning'])
