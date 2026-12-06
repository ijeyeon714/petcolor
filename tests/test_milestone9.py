"""Joint-draw reuse, analytic propagation, censoring and completed-QC integration."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner
from colorimetry import bootstrap  # Import before no-refit monkeypatches bind module globals.

from colorimetry.cli import app
from colorimetry.config import InputError, file_hash, load_settings
from colorimetry.degradation import (monte_carlo, positive_draws, run_degradation, summarize_intervals,
                                    validated_plan, validate_options)
from colorimetry.reporting import read_table, write_json
from colorimetry.result_report import run_result_report, unblind_report
from colorimetry.uncertainty import CalibrationDistribution
from test_milestone7 import report_case, saved_settings, report_inputs

ROOT = Path(__file__).resolve().parents[1]


def options(n=10000):
    return dict(n_draws=n, seed=918, confidence=.95, concentration_to_umol_per_l=1.,
                concentration_quantity='tpa_equivalent', positive_inputs_distribution='lognormal')


def plan(ids=('A',)):
    return pd.DataFrame([dict(sample_id=sample, reference_sample_id='', reaction_volume_ml=2., reaction_volume_ml_sd=0.,
        additional_dilution_factor=2., additional_dilution_factor_sd=0., initial_tpa_equivalent_umol=1.,
        initial_tpa_equivalent_umol_sd=0.) for sample in ids])


def memory_store(values=None):
    ids = np.arange(1, 1001)
    if values is None:
        values = {'A': np.full(len(ids), 35.)}
    records, prediction = [], []
    for sample, concentration in values.items():
        records.append(pd.DataFrame(dict(sample_id=sample, draw=ids, attempt=ids+4, concentration=concentration,
            status='quantified', censor_bound=np.nan, calibration_min=0., calibration_max=200.,
            x_basis='nominal', concentration_unit='uM TPA equivalent')))
        prediction.append(dict(sample_id=sample, concentration=float(np.mean(concentration)), status='quantified'))
    distribution = pd.concat(records, ignore_index=True)
    store = SimpleNamespace(distribution=distribution, draw_ids=ids, results=pd.DataFrame(prediction),
                            unit='uM TPA equivalent', basis='nominal')
    store.export_distribution = lambda sample: distribution[distribution.sample_id.eq(sample)].sort_values('draw').copy()
    qc = store.results.copy()
    qc['role'], qc['rejected'], qc['qc_status'], qc['flags'] = 'sample', False, 'pass', ''
    qc['x_basis'], qc['concentration_unit'] = store.basis, store.unit
    return store, qc


def file_case(tmp_path, config):
    settings, measurement, calibration, mapping = report_case(tmp_path, config)
    prediction = read_table(calibration/'concentrations.csv')
    prediction['calibration_min'], prediction['calibration_max'] = 0., 100.
    prediction.to_csv(calibration/'concentrations.csv', index=False)
    sample = read_table(calibration/'samples.used.csv')
    sample['dataset'], sample['synthetic'] = 'synthetic', True
    sample.to_csv(calibration/'samples.used.csv', index=False)
    draw = pd.DataFrame(dict(draw=np.arange(1, 1001), attempt=np.arange(1, 1001), sample_id='BLIND_A',
        concentration=prediction.concentration.iloc[0], status='quantified', censor_bound=np.nan,
        calibration_min=0., calibration_max=100., x_basis='nominal', concentration_unit=prediction.concentration_unit.iloc[0]))
    draw.to_csv(calibration/'bootstrap_distribution.csv', index=False)
    pd.DataFrame(dict(draw=np.arange(1, 1001), attempt=np.arange(1, 1001), status='available')).to_csv(
        calibration/'bootstrap_resamples.csv', index=False)
    metadata = json.loads((calibration/'provenance.json').read_text())
    metadata.update(synthetic=True, prediction_interval=dict(successful_refits=1000), warnings=[])
    write_json(calibration/'provenance.json', metadata)
    settings.values['calibration'].update(concentration_unit=prediction.concentration_unit.iloc[0], x_basis='nominal')
    settings.values['degradation'] = options()
    settings = saved_settings(tmp_path, settings.values)
    report = tmp_path/'tube_report'
    run_result_report(settings, measurement, report, calibration)
    input_path = tmp_path/'degradation.csv'
    plan(('BLIND_A',)).to_csv(input_path, index=False)
    return settings, calibration, report, input_path, mapping


def test_exact_known_release_and_no_refit_or_double_noise():
    store, qc = memory_store()
    summary, draws, source = monte_carlo(store, plan(), qc, options())
    row = summary.iloc[0]
    assert row.median_pct == pytest.approx(14.)
    assert row.mean_pct == pytest.approx(14.) and row.sd_pct < 1e-12
    assert row.ci_lower_pct == row.ci_upper_pct == pytest.approx(14.)
    assert len(draws) == 10000 and len(source) == 1000
    assert draws.calibration_attempt.eq(draws.calibration_draw+4).all()
    assert draws.degradation_pct.eq(14.).all()


def test_joint_calibration_error_cancels_in_paired_reference():
    common = np.linspace(-5, 5, 1000)
    store, qc = memory_store({'A': 35+common, 'B': 10+common})
    inputs = plan(('A', 'B'))
    inputs.loc[inputs.sample_id.eq('A'), 'reference_sample_id'] = 'B'
    summary, draws, _ = monte_carlo(store, inputs, qc, options())
    row = summary[summary.sample_id.eq('A')].iloc[0]
    assert row.median_pct == pytest.approx(10.) and row.sd_pct < 1e-12
    paired = draws[draws.sample_id.eq('A')]
    np.testing.assert_allclose(paired.source_concentration-paired.reference_concentration, 25.)
    np.testing.assert_array_equal(paired.calibration_draw, draws[draws.sample_id.eq('B')].calibration_draw)


@pytest.mark.parametrize('column,sd,mean,expected_sd', [('reaction_volume_ml_sd', .2, 14., 1.4),
    ('additional_dilution_factor_sd', .2, 14., 1.4), ('initial_tpa_equivalent_umol_sd', .1, 14.14, 1.414)])
def test_lognormal_physical_uncertainty_matches_analytic_moments(column, sd, mean, expected_sd):
    store, qc = memory_store()
    inputs = plan()
    inputs[column] = sd
    summary, _, _ = monte_carlo(store, inputs, qc, options(60000))
    # Exact product/inverse lognormal moments, including denominator Jensen bias.
    row = summary.iloc[0]
    assert row.mean_pct == pytest.approx(mean, abs=.02)
    assert row.sd_pct == pytest.approx(expected_sd, abs=.02)
    assert row.ci_lower_pct < 14 < row.ci_upper_pct


def test_shared_physical_groups_reproducible_and_row_order_independent():
    store, qc = memory_store({'A': np.full(1000, 35.), 'B': np.full(1000, 35.)})
    inputs = plan(('A', 'B'))
    inputs['reaction_volume_ml_sd'], inputs['reaction_volume_ml_group'] = .2, 'same-pipette'
    summary, draws, _ = monte_carlo(store, inputs, qc, options())
    repeated, draws2, _ = monte_carlo(store, inputs.iloc[::-1], qc, options())
    for sample in ('A', 'B'):
        pd.testing.assert_frame_equal(draws[draws.sample_id.eq(sample)].reset_index(drop=True),
                                      draws2[draws2.sample_id.eq(sample)].reset_index(drop=True))
    np.testing.assert_array_equal(draws[draws.sample_id.eq('A')].degradation_pct,
                                  draws[draws.sample_id.eq('B')].degradation_pct)
    inputs.loc[1, 'reaction_volume_ml'] = 3
    with pytest.raises(InputError, match='inconsistent mean/SD'):
        validated_plan(inputs)


@pytest.mark.parametrize('state,expected', [('below_loq', 'upper_bounded'), ('above_range', 'lower_bounded'),
                                          ('unavailable', 'unavailable')])
def test_all_censored_draws_retained_as_intervals(state, expected):
    store, qc = memory_store()
    store.distribution['status'] = state
    store.distribution['concentration'] = np.nan
    store.distribution['censor_bound'] = 5. if state == 'below_loq' else 100.
    summary, draws, exported = monte_carlo(store, plan(), qc, options())
    row = summary.iloc[0]
    assert row.status == expected and row.mc_draws == 10000 and row.exact_draws == 0
    assert pd.isna(row.mean_pct) and pd.isna(row.sd_pct) and pd.isna(row.median_pct)
    assert draws.degradation_pct.isna().all() and len(exported) == 1000
    if state == 'below_loq':
        assert row.median_upper_bound_pct == pytest.approx(2.)
        assert np.isneginf(draws.lower_bound_pct).all()
    elif state == 'above_range':
        assert row.median_lower_bound_pct == pytest.approx(40.)
        assert np.isposinf(draws.upper_bound_pct).all()


def test_partial_censoring_never_becomes_finite_only_quantiles():
    store, qc = memory_store()
    distribution = store.distribution
    for indices, state, bound in [(range(100), 'below_loq', 3.), (range(900, 1000), 'above_range', 100.)]:
        distribution.loc[indices, ['status', 'concentration', 'censor_bound']] = [state, np.nan, bound]
    summary, draws, _ = monte_carlo(store, plan(), qc, options())
    row = summary.iloc[0]
    assert row.ci_lower_censored and row.ci_upper_censored
    assert pd.isna(row.ci_lower_pct) and pd.isna(row.ci_upper_pct)
    assert pd.isna(row.mean_pct) and .15 < row.censored_fraction < .25
    assert draws.source_status.ne('quantified').sum() > 1500
    assert len(draws) == 10000


def test_negative_and_over_hundred_are_not_clipped():
    store, qc = memory_store({'A': np.full(1000, 35.), 'B': np.full(1000, 50.)})
    inputs = plan(('A', 'B'))
    inputs.loc[0, 'reference_sample_id'] = 'B'
    inputs.loc[1, 'initial_tpa_equivalent_umol'] = .1
    summary, draws, _ = monte_carlo(store, inputs, qc, options())
    a, b = summary.iloc[0], summary.iloc[1]
    assert a.median_pct == pytest.approx(-6.) and a.negative_probability_min == a.negative_probability_max == 1
    assert b.median_pct == pytest.approx(200.) and b.above_100_probability_min == b.above_100_probability_max == 1
    assert 'NEGATIVE_RELEASE_POSSIBLE' in a['flags'] and 'ABOVE_100_PERCENT_POSSIBLE' in b['flags']


def test_rejected_sources_and_reference_remain_rows_with_no_mc():
    store, qc = memory_store({'A': np.full(1000, 35.), 'B': np.full(1000, 50.)})
    qc.loc[qc.sample_id.eq('B'), ['rejected', 'qc_status']] = [True, 'reject']
    inputs = plan(('A', 'B'))
    inputs.loc[0, 'reference_sample_id'] = 'B'
    summary, draws, _ = monte_carlo(store, inputs, qc, options())
    assert len(summary) == 2 and summary.status.eq('rejected').all() and summary.mc_draws.eq(0).all()
    assert draws.empty and list(draws)  # Valid empty CSV schema, not dropped sample rows.


@pytest.mark.parametrize('key,value', [('n_draws', 999), ('seed', -1), ('confidence', 1.),
    ('concentration_to_umol_per_l', 'TBD'), ('positive_inputs_distribution', 'normal'),
    ('concentration_quantity', 'hplus')])
def test_monte_carlo_options_require_explicit_units_and_model(key, value):
    with pytest.raises(InputError):
        validate_options({**options(), key: value})


@pytest.mark.parametrize('issue', ['negative_mean', 'negative_sd', 'missing_sd', 'self_reference', 'duplicate', 'truth'])
def test_plan_physics_and_blindness_guards(issue):
    inputs = plan()
    if issue == 'negative_mean':
        inputs['initial_tpa_equivalent_umol'] = 0.
    elif issue == 'negative_sd':
        inputs['reaction_volume_ml_sd'] = -.1
    elif issue == 'missing_sd':
        inputs = inputs.drop(columns='reaction_volume_ml_sd')
    elif issue == 'self_reference':
        inputs['reference_sample_id'] = 'A'
    elif issue == 'duplicate':
        inputs = pd.concat([inputs, inputs])
    else:
        inputs['true_concentration'] = 35.
    with pytest.raises(InputError):
        validated_plan(inputs)


def test_distribution_interface_and_cli_exports_existing_sources(tmp_path, config, monkeypatch):
    settings, calibration, report, inputs, _ = file_case(tmp_path, config)
    store = CalibrationDistribution(calibration)
    exported = store.export_distribution('BLIND_A')
    assert len(exported) == 1000 and exported.draw.tolist() == list(range(1, 1001))
    exported.loc[0, 'concentration'] = -999
    assert store.export_distribution('BLIND_A').concentration.min() > 0
    before = {name: file_hash(path) for name, path in store.paths.items()}
    def no_fit(*args, **kwargs):
        raise AssertionError('Monte Carlo must not refit/rebootstrap concentration')
    monkeypatch.setattr('colorimetry.calibration.Trajectory', no_fit)
    monkeypatch.setattr('colorimetry.bootstrap.prediction_bootstrap', no_fit)
    output = tmp_path/'mc'
    response = CliRunner().invoke(app, ['degradation', '--calibration-dir', str(calibration), '--report-dir', str(report),
        '--inputs', str(inputs), '--config', str(settings.path), '--fixture', str(ROOT/'config/fixture.yaml'), '--output', str(output)])
    assert response.exit_code == 0, response.output + str(response.exception)
    result = read_table(output/'degradation.csv').iloc[0]
    assert result.median_pct == pytest.approx(14.)
    assert len(read_table(output/'degradation_distribution.csv')) == 10000
    assert len(read_table(output/'source_distribution.csv')) == 1000
    assert {name: file_hash(path) for name, path in store.paths.items()} == before
    rules = json.loads((output/'rules.json').read_text())
    assert rules['rules']['options']['seed'] == 918
    complete = json.loads((output/'completion.json').read_text())
    assert complete['completed'] and not complete['concentrations_complete']
    assert 'degradation_distribution.csv' in complete['files']
    with pytest.raises(InputError, match='not complete'):
        unblind_report(output, tmp_path/'missing_private_map.csv', tmp_path/'unblind')


@pytest.mark.parametrize('issue', ['missing_draw', 'duplicate_draw', 'audit', 'units', 'censor_value', 'bad_bound', 'too_few'])
def test_distribution_contract_guards(tmp_path, config, issue):
    _, calibration, _, _, _ = file_case(tmp_path, config)
    path = calibration/'bootstrap_distribution.csv'
    data = read_table(path)
    if issue == 'missing_draw':
        data = data.iloc[:-1]
    elif issue == 'duplicate_draw':
        data = pd.concat([data, data.iloc[:1]])
    elif issue == 'audit':
        data.loc[0, 'attempt'] = 2000
    elif issue == 'units':
        data.loc[0, 'concentration_unit'] = 'mM'
    elif issue == 'censor_value':
        data.loc[0, ['status', 'censor_bound']] = ['below_loq', 3.]
    elif issue == 'bad_bound':
        data.loc[0, ['status', 'censor_bound', 'concentration']] = ['above_range', 200., np.nan]
    else:
        audit = read_table(calibration/'bootstrap_resamples.csv').iloc[:-1]
        audit.to_csv(calibration/'bootstrap_resamples.csv', index=False)
        data = data.iloc[:-1]
    data.to_csv(path, index=False)
    with pytest.raises(InputError):
        CalibrationDistribution(calibration)


def test_changed_bootstrap_or_qc_is_rejected_before_plan_read(tmp_path, config):
    settings, calibration, report, inputs, _ = file_case(tmp_path, config)
    path = calibration/'bootstrap_distribution.csv'
    data = read_table(path)
    data['concentration'] += .01
    data.to_csv(path, index=False)
    with pytest.raises(InputError, match='differs from the source'):
        run_degradation(settings, calibration, report, inputs, tmp_path/'changed_source')
    with (report/'qc_log.csv').open('a') as stream:
        stream.write('\n')
    with pytest.raises(InputError, match='modified'):
        run_degradation(settings, calibration, report, tmp_path/'missing_inputs.csv', tmp_path/'changed_qc')


def test_validation_cli_gate_and_unavailable_exit(tmp_path, config):
    settings, calibration, report, inputs, _ = file_case(tmp_path, config)
    settings.values['input']['dataset'] = 'Validation'
    settings = saved_settings(tmp_path, settings.values)
    response = CliRunner().invoke(app, ['degradation', '--calibration-dir', str(calibration), '--report-dir', str(report),
        '--inputs', str(inputs), '--config', str(settings.path), '--fixture', str(ROOT/'config/fixture.yaml'),
        '--exploratory', '--output', str(tmp_path/'denied')])
    assert response.exit_code == 2 and not (tmp_path/'denied').exists()


def test_legacy_report_explicitly_flags_missing_bootstrap_hash_binding(tmp_path, config):
    settings, calibration, report, inputs, _ = file_case(tmp_path, config)
    path = report/'provenance.json'
    metadata = json.loads(path.read_text())
    for name in ('bootstrap_distribution.csv', 'bootstrap_resamples.csv'):
        metadata['inputs'].pop('calibration_' + name)
    write_json(path, metadata)
    manifest_path = report/'completion.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['files']['provenance.json'] = file_hash(path)
    write_json(manifest_path, manifest)
    result = run_degradation(settings, calibration, report, inputs, tmp_path/'legacy')
    assert 'LEGACY_REPORT_BOOTSTRAP_HASH_NOT_BOUND' in result.source_warnings.iloc[0]


def test_rejected_cli_output_keeps_row_and_returns_one(tmp_path, config):
    settings, calibration, report, inputs, _ = file_case(tmp_path, config)
    measurement = tmp_path/'measurement'
    observations = read_table(measurement/'tubes.csv')
    observations.loc[observations.role.eq('sample'), 'mask_fraction'] = .21
    observations.to_csv(measurement/'tubes.csv', index=False)
    report = tmp_path/'rejected_report'
    run_result_report(settings, measurement, report, calibration)
    output = tmp_path/'rejected_mc'
    response = CliRunner().invoke(app, ['degradation', '--calibration-dir', str(calibration), '--report-dir', str(report),
        '--inputs', str(inputs), '--config', str(settings.path), '--fixture', str(ROOT/'config/fixture.yaml'), '--output', str(output)])
    assert response.exit_code == 1, response.output + str(response.exception)
    result = read_table(output/'degradation.csv')
    assert len(result) == 1 and result.status.eq('rejected').all()
    assert read_table(output/'degradation_distribution.csv').empty


def test_actual_m6_distribution_to_degradation_without_refitting(tmp_path, config, monkeypatch):
    from test_milestone6 import csv_case
    from colorimetry.calibration_report import run_calibration
    from colorimetry.metrics import frame_differences, representative_metrics
    config['degradation'] = options()
    input_dir = tmp_path/'m6_input'
    input_dir.mkdir()
    config_path, paths, known = csv_case(input_dir, config)
    sample = read_table(paths[2])
    sample['sample_id'] = 'BLIND_A'
    sample.to_csv(paths[2], index=False)
    row = sample.iloc[0]
    observations, log, _, frames = report_inputs(tmp_path)
    rgb = np.array([.6, .7, .8])*10**(-np.array([row.deltaA_rgb_R, row.deltaA_rgb_G, row.deltaA_rgb_B]))
    y = .2
    xyz = np.array([9*row.u*y/(4*row.v), y, y*(12-3*row.u-20*row.v)/(4*row.v)])
    for key, value in representative_metrics(rgb, xyz).items():
        observations.loc[observations.role.eq('sample'), key] = value
    pairs = frame_differences(observations, dict(frame_control='neg'))
    measurement = tmp_path/'measurement'
    (measurement/'preprocess').mkdir(parents=True)
    for name, data in [('tubes.csv', observations), ('capture_log.csv', log), ('pair_differences.csv', pairs), ('preprocess/frames.csv', frames)]:
        data.to_csv(measurement/name, index=False)
    settings = load_settings(config_path)
    run_calibration(settings, *paths, tmp_path/'m6', dict(warnings=[]))
    run_result_report(settings, measurement, tmp_path/'qc', tmp_path/'m6')
    inputs = tmp_path/'inputs.csv'
    plan(('BLIND_A',)).to_csv(inputs, index=False)
    fingerprint = file_hash(tmp_path/'m6/bootstrap_distribution.csv')
    def no_refit(*args, **kwargs):
        raise AssertionError('Existing M6 draws must be reused')
    monkeypatch.setattr('colorimetry.calibration.Trajectory', no_refit)
    summary = run_degradation(settings, tmp_path/'m6', tmp_path/'qc', inputs, tmp_path/'mc')
    result = summary.iloc[0]
    assert result.ci_lower_pct <= known*.4 <= result.ci_upper_pct
    assert abs(result.median_lower_bound_pct-known*.4) < .4
    assert abs(result.median_upper_bound_pct-known*.4) < .4
    if pd.isna(result.median_pct):
        assert result.status == 'interval_censored'
    assert result.censored_fraction > 0
    assert 'matrix_mismatch' in result['flags']
    assert file_hash(tmp_path/'m6/bootstrap_distribution.csv') == fingerprint
