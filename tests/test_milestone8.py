"""Operational QC boundaries, control propagation, audit output and CLI composition."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from colorimetry.cli import app
from colorimetry.config import InputError, load_settings
from colorimetry.metrics import frame_differences, representative_metrics
from colorimetry.qc import apply_qc, limit_rule, reference_decisions, rejection_summary, validate_options
from colorimetry.reporting import read_table
from colorimetry.result_report import run_result_report, tube_table, unblind_report, validated_capture_log
from test_milestone7 import report_case, report_inputs, saved_settings

ROOT = Path(__file__).resolve().parents[1]


def qc_case(tmp_path, config):
    observations, log, _, frames = report_inputs(tmp_path)
    # Distinct known linear representatives, stable within each five-frame burst.
    for role, rgb in [('sample', [.3, .4, .5]), ('control_neg', [.6, .7, .8])]:
        for key, value in representative_metrics(np.array(rgb), np.array(rgb)*.9).items():
            observations.loc[observations.role.eq(role), key] = value
    heat = observations[observations.role.eq('control_neg')].copy()
    heat['slot'], heat['sample_id'], heat['container_id'], heat['role'] = '3', 'HEAT', 'T03', 'control_heat'
    heat_log = log[log.role.eq('control_neg')].copy()
    heat_log['slot'], heat_log['sample_id'], heat_log['container_id'], heat_log['role'] = '3', 'HEAT', 'T03', 'control_heat'
    observations = pd.concat([observations, heat], ignore_index=True)
    log = pd.concat([log, heat_log], ignore_index=True)
    log['treatment_group'] = np.where(log.role.eq('sample'), 'group_A', '')
    observations['horizontal_asymmetry_rgb'] = .01
    observations['saturation_fraction'] = 0.
    frames['saturation_fraction'] = 0.
    frames['patch_saturation_fraction'] = 0.
    frames['chart_neutral_de00'] = .3
    frames['session_start_de00_max'] = .2
    config = deepcopy(config)
    config['acquisition'] = dict(N_sec=3.)
    config['qc'].update(thresholds_validated=True, reference_metric='u', control_de00_max=1.,
                        burst_sd_max=.01, horizontal_asymmetry_max=.02, rotation_de00_max=1.)
    pairs = frame_differences(observations, dict(frame_control='neg'))
    table = tube_table(observations, log, pairs, frames, {}, 'hash', 'commit')
    table = table.astype({key: object for key in ('status', 'report', 'matrix_mismatch')})
    sample = table.role.eq('sample')
    table.loc[sample, ['status', 'report', 'concentration', 'pi_lower', 'pi_upper', 'd', 'd_limit', 'matrix_mismatch']] = [
        'quantified', 'known', 30., 20., 40., .001, .002, False]
    return table, observations, log, pairs, frames, config


def reference_case():
    rows = []
    for phase, values, session, time in [('previous', [.99], 'S00', '09:00:00'), ('start', [1.], 'S01', '10:00:00'),
                                         ('end', [1.02], 'S01', '11:00:00'), ('blank', [-.01, 0., .01], 'S01', '10:30:00')]:
        for i, value in enumerate(values):
            rows.append(dict(session_id='S01', source_session_id=session, reference_id='REFERENCE_A', phase=phase,
                             replicate_id=f'{phase}_{i}', metric='u', value=value,
                             captured_at=f'2026-10-16T{time}+09:00'))
    return pd.DataFrame(rows)


def evaluate(case, references=None):
    return apply_qc(*case, references)


@pytest.mark.parametrize('value,threshold,status,reason', [
    (0., 0., 'pass', 'WITHIN_LIMIT'), (.2, .2, 'pass', 'WITHIN_LIMIT'),
    (.200001, .2, 'reject', 'LIMIT_EXCEEDED'), (np.nan, .2, 'flag', 'EVIDENCE_UNAVAILABLE'),
    (.1, 'TBD', 'flag', 'THRESHOLD_UNRESOLVED')])
def test_qc_comparator_boundaries(value, threshold, status, reason):
    result = limit_rule(value, threshold)
    assert (result.status, result.reason) == (status, reason)


@pytest.mark.parametrize('column,rule,limit', [('patch_saturation_fraction', 'frame_saturation', 0.),
    ('chart_mean_de00', 'chart_mean', 2.), ('chart_neutral_de00', 'chart_neutral', 1.5),
    ('session_start_de00_max', 'model_drift', 1.)])
def test_frame_qc_exact_boundary_and_whole_frame_rejection(tmp_path, config, column, rule, limit):
    case = qc_case(tmp_path, config)
    case[4][column] = limit
    good, audit = evaluate(case, reference_case())
    assert good['qc_' + rule + '_status'].eq('pass').all()
    case[4].loc[0, column] = limit + .00001
    bad, audit = evaluate(case, reference_case())
    expected = 'flag' if rule=='model_drift' else 'reject'
    assert bad['qc_' + rule + '_status'].eq(expected).all()
    assert bad.rejected.eq(expected=='reject').all()
    if expected=='reject':
        assert bad.loc[bad.role.eq('sample'), 'concentration'].isna().all()
    assert audit[audit.rule.eq(rule)].value.eq(limit + .00001).all()


def test_partial_evidence_does_not_hide_known_qc_failure(tmp_path, config):
    case = qc_case(tmp_path, config)
    case[4].loc[0, 'patch_saturation_fraction'] = np.nan
    result, _ = evaluate(case)
    assert result.qc_frame_saturation_reason.eq('INCOMPLETE_EVIDENCE').all()
    case[4].loc[1, 'patch_saturation_fraction'] = .01
    result, _ = evaluate(case)
    assert result.qc_frame_saturation_status.eq('reject').all()


@pytest.mark.parametrize('column,rule,limit', [('mask_fraction', 'masking', .2),
                                           ('horizontal_asymmetry_rgb', 'asymmetry', .02)])
def test_tube_local_qc_and_primary_control_propagation(tmp_path, config, column, rule, limit):
    case = qc_case(tmp_path, config)
    observation = case[1]
    observation[column] = limit
    good, _ = evaluate(case)
    assert good['qc_' + rule + '_status'].eq('pass').all()
    observation.loc[observation.role.eq('control_neg'), column] = limit + .001
    bad, _ = evaluate(case)
    if rule=='asymmetry':
        assert bad.loc[bad.role.eq('control_neg'), 'qc_asymmetry_status'].iloc[0] == 'flag'
        assert not bad.rejected.any()
    else:
        assert bad.loc[bad.role.eq('sample'), 'qc_primary_control_status'].iloc[0] == 'reject'
        assert bad.loc[bad.role.eq('sample'), 'pi_lower'].isna().all()
    assert not bad.loc[bad.role.eq('control_heat'), 'rejected'].any()


def test_timing_five_second_boundary_and_burst_sample_sd(tmp_path, config):
    case = qc_case(tmp_path, config)
    case[5]['acquisition']['N_sec'] = 6  # first frame at 1 s: exact N-5.
    table, audit = evaluate(case)
    assert table.qc_timing_status.eq('pass').all()
    case[5]['acquisition']['N_sec'] = 6.001
    assert evaluate(case)[0].qc_timing_status.eq('reject').all()
    case[5]['acquisition']['N_sec'] = 3
    mask = case[1].role.eq('sample')
    case[1].loc[mask, 'u'] = [.1, .2, .3, .4, .5]
    table, audit = evaluate(case)
    row = table[table.role.eq('sample')].iloc[0]
    assert row.qc_burst_value == pytest.approx(np.std([.1, .2, .3, .4, .5], ddof=1))
    assert row.qc_burst_status == 'reject'
    burst = audit[(audit.rule == 'burst') & (audit.container_id == 'T01')].iloc[0]
    assert json.loads(burst.evidence)[0]['n'] == 5


def test_missing_or_rejected_burst_is_never_averaged(tmp_path, config):
    case = list(qc_case(tmp_path, config))
    case[1] = case[1].drop(case[1][case[1].role.eq('sample')].index[0])
    table, _ = evaluate(case)
    assert table.loc[table.role.eq('sample'), 'qc_burst_reason'].iloc[0] == 'INCOMPLETE_BURST'
    assert table.loc[table.role.eq('sample'), 'concentration'].isna().all()


def test_bad_burst_not_hidden_by_another_burst_with_missing_values(tmp_path, config):
    from colorimetry.qc import _burst
    case = qc_case(tmp_path, config)
    observed = case[1][case[1].role.eq('sample')].copy()
    observed['burst_id'] = '0'
    observed['u'] = [.1, .2, .3, .4, .5]
    missing = observed.copy()
    missing['burst_id'], missing['u'] = '1', np.nan
    decision = _burst(pd.concat([observed, missing]), case[5])
    assert decision.status == 'reject'
    evidence = json.loads(decision.evidence)
    assert len(evidence) == 2 and {record['status'] for record in evidence} == {'reject', 'flag'}


def test_control_difference_uses_heat_negative_pairs(tmp_path, config):
    case = qc_case(tmp_path, config)
    assert evaluate(case)[0].qc_controls_value.eq(0).all()
    case[3].loc[case[3].pair.eq('heat-neg'), 'de00'] = 1.01
    assert evaluate(case)[0].qc_controls_status.eq('reject').all()
    case[3].loc[case[3].pair.eq('heat-neg'), 'qc_status'] = 'reject'
    assert evaluate(case)[0].qc_controls_reason.eq('EVIDENCE_UNAVAILABLE').all()


def test_rotation_uses_three_direction_linear_means(tmp_path, config):
    case = list(qc_case(tmp_path, config))
    case[5]['tubes']['rotation_enabled'] = True
    assert evaluate(case)[0].qc_rotation_reason.eq('ROTATION_REQUIRES_THREE_DIRECTIONS').all()
    observations, logs, frames = [], [], []
    for direction in ['0', '120', '240']:
        obs, log, frame = case[1].copy(), case[2].copy(), case[4].copy()
        for data in (obs, log, frame):
            data['image'] = data.image + direction
        obs['direction'] = log['direction'] = direction
        # These engine inputs are already validated by the report boundary.
        if direction == '240':
            obs['X'] += .2
        observations.append(obs)
        logs.append(log)
        frames.append(frame)
    case[1], case[2], case[4] = [pd.concat(values, ignore_index=True) for values in (observations, logs, frames)]
    table, audit = evaluate(case)
    assert table.qc_rotation_status.eq('flag').all()
    assert not table.rejected.any()
    evidence = json.loads(audit[audit.rule.eq('rotation')].iloc[0].evidence)
    assert len(evidence) == 3 and max(row['de00'] for row in evidence) > 1


def test_reference_sd_previous_and_end_drift(tmp_path, config):
    case = qc_case(tmp_path, config)
    data = reference_case()
    decision = reference_decisions(data, case[5]['qc'], {'S01'})['S01']
    assert decision['reference_end'].limit == pytest.approx(.03)
    assert decision['reference_previous'].value == pytest.approx(.01)
    assert decision['reference_end'].status == 'pass'
    data.loc[data.phase.eq('end'), 'value'] = 1.04
    table, _ = evaluate(case, data)
    assert not table.rejected.any() and table.qc_reference_end_status.eq('flag').all()
    data.loc[data.phase.eq('blank'), 'value'] = 0.
    assert reference_decisions(data, case[5]['qc'], {'S01'})['S01']['reference_end'].status == 'flag'


@pytest.mark.parametrize('issue', ['metric', 'repeat', 'order', 'session', 'timezone'])
def test_reference_evidence_validation(config, issue):
    data = reference_case()
    config['qc']['reference_metric'] = 'u'
    if issue == 'metric':
        data.loc[0, 'metric'] = 'concentration'
    elif issue == 'repeat':
        data = pd.concat([data, data.iloc[:1]])
    elif issue == 'order':
        data.loc[data.phase.eq('end'), 'captured_at'] = '2026-10-16T08:00:00+09:00'
    elif issue == 'session':
        data.loc[data.phase.eq('previous'), 'source_session_id'] = 'S01'
    else:
        data.loc[0, 'captured_at'] = '2026-10-16T09:00:00'
    with pytest.raises(InputError):
        reference_decisions(data, config['qc'], {'S01'})


def test_distance_range_matrix_flags_preserve_censoring(tmp_path, config):
    case = qc_case(tmp_path, config)
    sample = case[0].role.eq('sample')
    case[0].loc[sample, ['status', 'report', 'concentration', 'd', 'matrix_mismatch']] = ['above_range', '> 상한', np.nan, .003, True]
    table, _ = evaluate(case)
    row = table[table.role.eq('sample')].iloc[0]
    assert not row.rejected and row.qc_trajectory_status == row.qc_range_status == row.qc_matrix_status == 'flag'
    assert row.report == '> 상한' and pd.isna(row.concentration)
    case[0].loc[sample, ['status', 'report']] = ['below_loq', '< LOQ']
    assert evaluate(case)[0].loc[sample, 'report'].iloc[0] == '< LOQ'


@pytest.mark.parametrize('value,status', [(101., 'above_range'), (2., 'below_loq'), (3., 'quantified'), (100., 'quantified')])
def test_numeric_range_rechecked_even_if_import_says_quantified(tmp_path, config, value, status):
    case = qc_case(tmp_path, config)
    mask = case[0].role.eq('sample')
    case[0].loc[mask, ['concentration', 'calibration_min', 'calibration_max', 'loq', 'pi_lower', 'pi_upper']] = [value, 0., 100., 3., value-1, value+1]
    table, audit = evaluate(case)
    row = table[table.role.eq('sample')].iloc[0]
    assert row.status == status
    if status != 'quantified':
        assert pd.isna(row.concentration) and row.report in ('< LOQ', '> 상한')
        assert row.qc_range_status == 'flag'
    else:
        assert row.qc_range_status == 'pass' and row.concentration == value
        endpoint = 'lower' if value == 3 else 'upper'
        assert pd.isna(row['pi_' + endpoint]) and row['pi_' + endpoint + '_censored']


def test_rejection_rates_count_tubes_and_warn_group_imbalance():
    table = pd.DataFrame(dict(session_id=['S01']*5+['S02'], role=['sample']*4+['control_neg', 'sample'],
                              treatment_group=['A', 'A', 'B', 'B', '', ''], rejected=[True, True, False, False, False, False]))
    sessions, treatments = rejection_summary(table)
    assert sessions.iloc[0].rejection_rate == pytest.approx(2/5)
    assert sessions.iloc[0].n_samples_rejected == 2
    assert treatments.iloc[0].rejection_rate == 1 and treatments.iloc[0].other_rejection_rate == 0
    assert treatments.iloc[0].warning == 'REJECTION_IMBALANCE'
    assert sessions.iloc[1].warning == 'TREATMENT_GROUP_UNAVAILABLE'


def test_report_and_run_cli_reuse_outputs_and_separate_unblind(tmp_path, config):
    settings, measurement, calibration, mapping = report_case(tmp_path, config)
    reference = reference_case()
    settings.values['qc']['reference_metric'] = 'u'
    settings = saved_settings(tmp_path, settings.values)
    reference_path = tmp_path/'references.csv'
    reference.to_csv(reference_path, index=False)
    output = tmp_path/'run'
    args = ['run', '--measurement-dir', str(measurement), '--calibration-dir', str(calibration),
            '--reference-data', str(reference_path), '--config', str(settings.path), '--fixture', str(ROOT/'config/fixture.yaml'),
            '--output', str(output)]
    response = CliRunner().invoke(app, args)
    assert response.exit_code == 0, response.output + str(response.exception)
    for name in ('results.csv', 'qc_log.csv', 'session_qc.csv', 'treatment_qc.csv', 'rules.json', 'completion.json'):
        assert (output/'report'/name).is_file()
    result = read_table(output/'report/results.csv')
    assert not result.container_id.duplicated().any() and 'true_concentration' not in result
    assert result.qc_reference_end_status.eq('pass').all()
    assert set(read_table(output/'report/qc_log.csv').status) <= {'pass', 'flag', 'reject'}
    manifest = json.loads((output/'report/completion.json').read_text())
    assert {'qc_log.csv', 'session_qc.csv', 'treatment_qc.csv'}.issubset(manifest['files'])
    unblinded = unblind_report(output/'report', mapping, tmp_path/'unblind')
    assert unblinded.loc[unblinded.role.eq('sample'), 'error'].iloc[0] == 0
    assert CliRunner().invoke(app, args).exit_code == 2
    with (output/'report/qc_log.csv').open('a') as stream:
        stream.write('\n')
    with pytest.raises(InputError, match='modified'):
        unblind_report(output/'report', tmp_path/'missing_secret.csv', tmp_path/'unblind2')


def test_report_reject_exit_retains_qc_and_prevents_quantitative_unblind_error(tmp_path, config):
    settings, measurement, calibration, mapping = report_case(tmp_path, config)
    observations = read_table(measurement/'tubes.csv')
    observations.loc[observations.role.eq('control_neg'), 'mask_fraction'] = .21
    observations.to_csv(measurement/'tubes.csv', index=False)
    output = tmp_path/'report'
    response = CliRunner().invoke(app, ['report', '--measurement-dir', str(measurement), '--calibration-dir', str(calibration),
        '--config', str(settings.path), '--fixture', str(ROOT/'config/fixture.yaml'), '--output', str(output)])
    assert response.exit_code == 1, response.output + str(response.exception)
    table = unblind_report(output, mapping, tmp_path/'unblind')
    sample = table[table.role.eq('sample')].iloc[0]
    assert sample.status == 'rejected' and sample.concentration == '' and pd.isna(sample.error)


def test_log_treatment_identity_and_qc_config_validation(tmp_path, config):
    _, log, _, _ = report_inputs(tmp_path)
    log['treatment_group'] = 'A'
    log.loc[0, 'treatment_group'] = 'B'
    with pytest.raises(InputError, match='AMBIGUOUS_TUBE_EVENT'):
        validated_capture_log(log)
    for key, value in [('frame_saturation_max', 1.1), ('timing_tolerance_s', -1), ('burst_columns', ['absent']),
                        ('thresholds_validated', 'true')]:
        with pytest.raises(InputError):
            validate_options({**config['qc'], key: value})


def test_blind_truth_in_capture_log_is_refused(tmp_path):
    _, log, _, _ = report_inputs(tmp_path)
    log['true_concentration'] = 123.
    with pytest.raises(InputError, match='separate correspondence'):
        validated_capture_log(log)


def test_capture_frame_timestamp_and_date_consistency(tmp_path):
    _, log, _, _ = report_inputs(tmp_path)
    log.loc[0, 'captured_at'] = '2026-10-16T10:00:02+09:00'
    with pytest.raises(InputError, match='one capture timestamp'):
        validated_capture_log(log)


def test_rejected_sample_needs_no_fabricated_calibration_prediction(tmp_path, config):
    settings, measurement, calibration, mapping = report_case(tmp_path, config)
    observations = read_table(measurement/'tubes.csv')
    log = read_table(measurement/'capture_log.csv')
    obs_extra, log_extra = [data[data.role.eq('sample')].copy() for data in (observations, log)]
    for data in (obs_extra, log_extra):
        data['sample_id'], data['container_id'], data['slot'] = 'BLIND_B', 'T04', '4'
    obs_extra['mask_fraction'] = .21
    observations = pd.concat([observations, obs_extra], ignore_index=True)
    log = pd.concat([log, log_extra], ignore_index=True)
    observations.to_csv(measurement/'tubes.csv', index=False)
    log.to_csv(measurement/'capture_log.csv', index=False)
    frame_differences(observations, dict(frame_control='neg')).to_csv(measurement/'pair_differences.csv', index=False)
    result = run_result_report(settings, measurement, tmp_path/'complete', calibration)
    assert result.loc[result.sample_id.eq('BLIND_B'), 'status'].iloc[0] == 'rejected'
    assert result.loc[result.sample_id.eq('BLIND_A'), 'status'].iloc[0] == 'quantified'
    truth = read_table(mapping)
    extra = truth.copy()
    extra['blind_label'] = 'BLIND_B'
    pd.concat([truth, extra]).to_csv(mapping, index=False)
    unblinded = unblind_report(tmp_path/'complete', mapping, tmp_path/'unblind')
    assert unblinded.loc[unblinded.sample_id.eq('BLIND_B'), 'error'].isna().all()
    observations['mask_fraction'] = .01
    observations.to_csv(measurement/'tubes.csv', index=False)
    with pytest.raises(InputError, match='incomplete'):
        run_result_report(settings, measurement, tmp_path/'missing', calibration)


def test_reference_ids_keep_leading_zeroes(tmp_path):
    data = reference_case()
    data['reference_id'] = '001'
    data['replicate_id'] = ['01', '02', '03', '04', '05', '06']
    path = tmp_path/'reference.csv'
    data.to_csv(path, index=False)
    restored = read_table(path)
    assert restored.reference_id.eq('001').all() and restored.replicate_id.iloc[0] == '01'


def test_run_requires_single_source_and_keeps_access_guards(tmp_path, config):
    settings, measurement, _, _ = report_case(tmp_path, config)
    base = ['run', '--config', str(settings.path), '--fixture', str(ROOT/'config/fixture.yaml'),
            '--output', str(tmp_path/'run')]
    assert CliRunner().invoke(app, base).exit_code == 2
    assert CliRunner().invoke(app, base+['--measurement-dir', str(measurement), '--session', 'absent.yaml']).exit_code == 2
    settings.values['input']['dataset'] = 'Validation'
    settings = saved_settings(tmp_path, settings.values)
    response = CliRunner().invoke(app, base+['--measurement-dir', str(measurement), '--exploratory'])
    assert response.exit_code == 2 and not (tmp_path/'run').exists()


def test_new_synthetic_images_to_integrated_cli(tmp_path):
    # Real JPEG decoding, linearization, tube extraction, log validation and QC.
    input_dir = tmp_path/'input'
    generated = CliRunner().invoke(app, ['synth-session', '--report-ready', '--output', str(input_dir),
        '--config', str(ROOT/'config/photometry.yaml'), '--fixture', str(ROOT/'config/fixture.yaml'),
        '--samples', str(ROOT/'config/synthetic_tubes.csv')])
    assert generated.exit_code == 0, generated.output + str(generated.exception)
    output = tmp_path/'run'
    response = CliRunner().invoke(app, ['run', '--session', str(input_dir/'session.yaml'),
        '--layout', str(input_dir/'tube_layout.csv'), '--config', str(input_dir/'photometry.yaml'),
        '--fixture', str(input_dir/'fixture.yaml'), '--output', str(output)])
    # SOP 9: saturated marker pixels are outside sampled chart patches/tube ROIs.
    assert response.exit_code == 0, response.output + str(response.exception)
    frames = read_table(output/'measurement/preprocess/frames.csv')
    assert len(frames) == 5 and {'chart_mean_de00', 'chart_neutral_de00'}.issubset(frames)
    result = read_table(output/'report/results.csv')
    assert len(result) == 4 and result.container_id.nunique() == 4
    assert frames.saturation_fraction.gt(0).all()
    assert result.qc_frame_saturation_status.eq('pass').all()
    assert result.negative_control_receives_storage_buffer.eq(True).all()
    assert read_table(output/'report/session_qc.csv').iloc[0].rejection_rate == 0
    assert (output/'measurement/000_tube_overlay.png').is_file()
    assert not json.loads((output/'report/completion.json').read_text())['concentrations_complete']
    with pytest.raises(InputError, match='not complete'):
        unblind_report(output/'report', tmp_path/'missing_secret.csv', tmp_path/'unblind')
