"""M6 independent nonlinear truth, empirical PI coverage, boundaries and CSV contracts."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner
import yaml

from colorimetry.bootstrap import cluster_indices, prediction_bootstrap
from colorimetry.buffer import fit_buffer_correction
from colorimetry.calibration import Trajectory, bounded_result, detection_limits
from colorimetry.calibration_models import FourPL, GaussianProcess, PLS, select_pls
from colorimetry.calibration_report import run_calibration, repositioning_covariance
from colorimetry.cli import app
from colorimetry.config import InputError, load_settings
from colorimetry.matrix import MATRIX_FIELDS, matrix_catalog, matrix_difference

ROOT = Path(__file__).resolve().parents[1]
LEVELS_PATH = ROOT/'tests/data/m6_concentrations.csv'


def levels():
    return pd.read_csv(LEVELS_PATH).nominal.to_numpy(float)


def truth(c, dimension=2):
    q = np.asarray(c) / levels().max()
    points = [.2 + .12*q/(.3+q), .3 + .07*q*q + .015*q]
    if dimension == 3:
        points.append(.1 + .04*np.sin(q))
    return np.stack(points, axis=-1)


def signal(c):
    q = np.asarray(c) / levels().max()
    return .02 + .6*q**1.3/(.45**1.3+q**1.3)


def matrix(**changes):
    return dict(storage_buffer_frac_pct=.5, dmso_pct=0., ethanol_pct=1., indicator_composition='synthetic indicator',
                indicator_volume_uL=10., dilution_factor=2., reaction_buffer_type='TAPS',
                reaction_buffer_pH=7.6, filtered=False, **changes)


def training(seed=61, dimension=2, noise=.00008):
    c = np.repeat(levels(), 3)
    rng = np.random.default_rng(seed)
    return c, truth(c, dimension) + rng.normal(0, noise, (len(c), dimension))


@pytest.mark.parametrize('dimension', [2, 3])
def test_curved_spline_arc_projection_and_nonlinear_inverse(dimension):
    c, x = training(dimension=dimension, noise=0)
    model = Trajectory(c, x, smoothing=0)
    known = np.linspace(levels()[2], levels()[-2], 57)
    predicted, projection = model.predict(truth(known, dimension))
    np.testing.assert_allclose(predicted, known, atol=.35)
    assert np.all(np.diff(projection.s) > 0)
    assert np.max(projection.d) < .0001
    assert model.total_length > np.linalg.norm(model.grid_x[-1]-model.grid_x[0]) * 1.03
    # Linear s-to-c is observably wrong for this independent nonlinear response.
    linear = projection.s/model.total_length*levels().max()
    assert np.max(np.abs(linear-known)) > levels().max()*.1
    grid_c = model.inverse(np.linspace(0, model.total_length, 400))
    assert np.all(np.diff(grid_c) > 0)
    assert np.isnan(model.inverse(model.total_length*1.01))


def test_normal_distance_and_censored_endpoint_not_clipped():
    c, x = training()
    model = Trajectory(c, x)
    t = .5
    tangent = model.evaluate(t, 1)
    normal = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
    query = model.evaluate(t) + normal*.02
    value, projection = model.predict(query[None])
    assert projection.d[0] > model.distance_limit
    assert np.isfinite(value[0])
    assert projection.d[0] == pytest.approx(.02, abs=1e-8)
    start, end = model.evaluate(0), model.evaluate(1)
    outside = np.array([start-model.evaluate(0,1)*.1, end+model.evaluate(1,1)*.1])
    value, projection = model.predict(outside)
    assert np.isnan(value).all()
    assert list(projection.boundary) == [-1, 1]
    assert bounded_result(value[0], model.minimum, model.maximum, 1, -1)[1] == '< LOQ'
    assert bounded_result(value[1], model.minimum, model.maximum, 1, 1)[1] == '> 상한'


def test_lod_only_directional_noise_and_signed_blank_endpoint():
    c = np.repeat(levels(), 3)
    q = c/c.max()
    model = Trajectory(c, np.c_[q, np.zeros(len(q))], smoothing=0)
    along = np.linspace(-.001, .001, 20)
    perpendicular = np.linspace(-.03, .03, 20)
    points = np.c_[along, perpendicular]
    limits, projection = detection_limits(model, points, ['one']*20, ['one']*20)
    assert limits['sigma_s'] == pytest.approx(np.std(along, ddof=1), rel=1e-8)
    assert np.any(projection.directional_s < 0)
    assert limits['lod'] == pytest.approx(3*np.std(along, ddof=1)*c.max())
    assert limits['loq'] == pytest.approx(10*np.std(along, ddof=1)*c.max())
    assert limits['warnings'] == ['BLANK_SINGLE_FRAME', 'BLANK_SINGLE_SESSION']
    alternate, _ = detection_limits(model, np.c_[along, perpendicular*20], list(map(str, range(20))), ['a','b']*10)
    assert alternate['sigma_s'] == pytest.approx(limits['sigma_s'])
    assert alternate['warnings'] == []
    with pytest.raises(InputError, match='20'):
        detection_limits(model, points[:-1], ['one']*19, ['one']*19)


@pytest.mark.parametrize('direction', [1, -1])
def test_four_parameter_baseline_recovers_truth_and_refuses_extrapolation(direction):
    c = np.repeat(levels(), 3)
    model = FourPL(c, direction*signal(c))
    known = np.linspace(levels()[1], levels()[-2], 30)
    predicted, boundaries = model.predict(direction*signal(known))
    np.testing.assert_allclose(predicted, known, atol=1e-4)
    assert not boundaries.any()
    predicted, boundaries = model.predict(direction*np.array([signal(0)-.1, signal(c.max())+.1]))
    assert np.isnan(predicted).all()
    assert list(boundaries) == [-1, 1]


def test_pls_concentration_group_cv_and_gaussian_process_domain():
    c, x = training(noise=.0002)
    selected, scores = select_pls(c, x)
    assert 1 <= selected.components <= 2
    assert selected.components == min(scores, key=scores.get)
    assert np.isfinite(selected.predict(x)).all()
    # On exactly linear independent features PLS recovers known coefficients.
    rng = np.random.default_rng(612)
    linear = rng.normal(size=(30, 3))
    target = linear @ np.array([2., -4., 3.]) + 20
    fitted = PLS(target, linear, 3)
    np.testing.assert_allclose(fitted.predict(linear), target, atol=1e-10)
    gp = GaussianProcess(c, x)
    prediction, within = gp.predict(np.r_[x[:3], [[9., 9.]]])
    assert within[:3].all() and not within[-1]
    assert np.isfinite(prediction[:3]).all() and np.isnan(prediction[-1])
    assert np.max(np.abs(prediction[:3] - c[:3])) < c.max()*.03


def test_cluster_resampling_keeps_replicates_and_can_omit_endpoints():
    c = np.repeat(levels(), 3)
    rng = np.random.default_rng(615)
    omitted = False
    for _ in range(30):
        indices, selected = cluster_indices(c, rng)
        for value in levels():
            assert np.sum(c[indices] == value) == 3*np.sum(selected == value)
        omitted |= c.min() not in selected or c.max() not in selected
    assert omitted


@pytest.fixture(scope='module')
def bootstrap_case():
    c, x = training(noise=.00012)
    rng = np.random.default_rng(616)
    known = rng.uniform(levels()[4], levels()[-3], size=120)
    sd = .0005
    observations = truth(known) + rng.normal(0, sd, (len(known), 2))
    covariance = np.tile(np.eye(2)*sd**2, (len(known), 1, 1))
    intervals, draws, audit = prediction_bootstrap(c, x, observations, covariance, seed=617)
    return known, intervals, draws, audit


def test_known_concentrations_and_empirical_bootstrap_coverage(bootstrap_case):
    known, intervals, draws, audit = bootstrap_case
    low = intervals.pi_lower.to_numpy(float)
    high = intervals.pi_upper.to_numpy(float)
    low[intervals.pi_lower_censored] = -np.inf
    high[intervals.pi_upper_censored] = np.inf
    coverage = np.mean((known >= low) & (known <= high))
    print(f'\nM6 empirical conditional coverage: {coverage:.4f} ({len(known)} independently noisy samples, '
          f'1000 refits); median PI width={np.median(high-low):.6f}')
    assert coverage >= .90
    assert np.median(high-low) < levels().max()*.1  # Reject vacuous intervals.
    assert audit.status.eq('available').sum() == 1000
    assert len(draws) == len(known)*1000
    assert intervals.finite_draws.min() > 900


def test_bootstrap_censoring_export_and_determinism():
    c, x = training()
    model = Trajectory(c, x)
    samples = np.array([model.evaluate(0)-.1*model.evaluate(0,1),
                        model.evaluate(1)+.1*model.evaluate(1,1)])
    covariance = np.zeros((2, 2, 2))
    summary, distribution, audit = prediction_bootstrap(c, x, samples, covariance, seed=618)
    assert summary.iloc[0].pi_lower_censored
    assert summary.iloc[1].pi_upper_censored
    assert distribution.concentration.isna().all()
    assert distribution.censor_bound.notna().all()
    assert len(distribution) == 2000
    again = prediction_bootstrap(c, x, samples, covariance, seed=618)
    pd.testing.assert_frame_equal(distribution, again[1])
    pd.testing.assert_frame_equal(audit, again[2])
    with pytest.raises(InputError, match='1000'):
        prediction_bootstrap(c, x, samples, covariance, n_resamples=999)


def overlap_table(linear=False):
    rows = []
    for ph in (7.4, 7.6, 7.8):
        offset = .01 + (.02*(ph-7.6) if linear else 0)
        for buffer in ('phosphate', 'TAPS'):
            for rep in range(3):
                rows.append(dict(pH=ph, buffer_type=buffer, replicate_id=rep,
                                 u=.3+(offset if buffer == 'TAPS' else 0), v=.4))
    return pd.DataFrame(rows)


@pytest.mark.parametrize('linear', [False, True])
def test_buffer_model_and_phosphate_only_correction(linear):
    overlap = overlap_table(linear)
    fitted = fit_buffer_correction(overlap, ['u','v'], .0001)
    assert fitted.model == ('linear' if linear else 'constant')
    corrected = fitted.apply(overlap)
    np.testing.assert_allclose(corrected.loc[overlap.buffer_type.eq('TAPS'), ['u','v']],
                               overlap.loc[overlap.buffer_type.eq('TAPS'), ['u','v']])
    for ph in overlap.pH.unique():
        part = corrected[corrected.pH.eq(ph)]
        np.testing.assert_allclose(part[part.buffer_type.eq('TAPS')][['u','v']].to_numpy(),
                                   part[part.buffer_type.eq('phosphate')][['u','v']].to_numpy())
    bad = overlap.copy()
    bad.loc[0,'pH'] = 8
    with pytest.raises(InputError, match='extrapolation'):
        fitted.apply(bad)
    with pytest.raises(InputError, match='18 rows'):
        fit_buffer_correction(overlap.iloc[:-1], ['u','v'], .001)


@pytest.mark.parametrize('field', MATRIX_FIELDS)
def test_matrix_mismatch_for_each_descriptor(field):
    standard, sample = matrix(), matrix()
    sample[field] = (not sample[field] if field == 'filtered' else
                     sample[field]+' changed' if isinstance(sample[field], str) else sample[field]+.1)
    comparison = matrix_difference(standard, sample)
    assert comparison == dict(matrix_mismatch=True, matrix_mismatch_fields=field)
    assert not matrix_difference(standard, standard)['matrix_mismatch']


def test_negative_control_and_repositioning_contract():
    with pytest.raises(InputError, match='must be true'):
        matrix_catalog(dict(negative_control_receives_storage_buffer=False, descriptors={'a':matrix()}))
    samples = pd.DataFrame([dict(reposition_n=3, reposition_sd_source='burst', u_reposition_sd=.1, v_reposition_sd=.2)])
    with pytest.raises(InputError, match='independent_repositioning'):
        repositioning_covariance(samples, ['u','v'])
    samples['reposition_sd_source'] = 'independent_repositioning'
    samples['reposition_cov__u__v'] = .01
    covariance, note = repositioning_covariance(samples, ['u','v'])
    np.testing.assert_allclose(covariance, [[[.01,.01],[.01,.04]]])
    assert note == 'full measured covariance'


def csv_case(tmp_path, config):
    rng = np.random.default_rng(619)
    config = deepcopy(config)
    config['input'].update(synthetic=True, dataset='synthetic')
    config['matrix']['descriptors'] = {'std':matrix(), 'different':{**matrix(), 'dmso_pct':2.}}
    config['calibration'].update(concentration_unit='uM TPA equivalent', standard_matrix_id='std')
    table = pd.read_csv(LEVELS_PATH)
    c = np.repeat(table.nominal, 3).to_numpy()
    x = truth(c) + rng.normal(0, .00006, (len(c), 2))
    common = dict(frame_id='frame',session_id='session',matrix_id='std',dataset='calibration',synthetic=True)
    cal = pd.DataFrame([dict(common, observation_id=f'cal{i}', concentration_id=np.repeat(table.concentration_id,3).iloc[i],
                             u=x[i,0],v=x[i,1],deltaA_rgb_R=signal(c[i]),
                             deltaA_rgb_G=c[i]/c.max(),deltaA_rgb_B=(c[i]/c.max())**2) for i in range(len(c))])
    sample_c = table.nominal.iloc[5]
    sample_x = truth(sample_c)
    sample = pd.DataFrame([dict(common, dataset='synthetic',sample_id='unknown',matrix_id='different',
                                u=sample_x[0],v=sample_x[1],deltaA_rgb_R=signal(sample_c),
                                deltaA_rgb_G=sample_c/c.max(),deltaA_rgb_B=(sample_c/c.max())**2,
                                reposition_n=5,reposition_sd_source='independent_repositioning',
                                u_reposition_sd=.0004,v_reposition_sd=.0004)])
    blank_x = truth(np.zeros(20)) + rng.normal(0,.00003,(20,2))
    blank = pd.DataFrame([dict(common,blank_id=f'blank{i}',u=p[0],v=p[1]) for i,p in enumerate(blank_x)])
    config_path = tmp_path/'photometry.yaml'
    config_path.write_text(yaml.safe_dump(config,allow_unicode=True),encoding='utf-8')
    paths = []
    for name, data in [('cal',cal),('levels',table),('samples',sample),('blank',blank)]:
        path = tmp_path/(name+'.csv')
        data.to_csv(path,index=False)
        paths.append(path)
    return config_path, paths, sample_c


def test_csv_cli_full_export_and_hplc_basis(tmp_path, config):
    config_path, paths, known = csv_case(tmp_path, config)
    run = CliRunner().invoke(app,['calibrate','--calibration-data',str(paths[0]),'--concentrations',str(paths[1]),
                                 '--samples',str(paths[2]),'--blank',str(paths[3]),'--config',str(config_path),
                                 '--fixture',str(ROOT/'config/fixture.yaml'),'--output',str(tmp_path/'result')])
    assert run.exit_code == 0, run.output + str(run.exception)
    result = pd.read_csv(tmp_path/'result/concentrations.csv')
    assert result.iloc[0].pi_lower <= known <= result.iloc[0].pi_upper
    assert result.iloc[0].matrix_mismatch
    assert result.iloc[0].matrix_mismatch_fields == 'dmso_pct'
    assert result.iloc[0].negative_control_receives_storage_buffer
    provenance = json.loads((tmp_path/'result/provenance.json').read_text(encoding='utf-8'))
    assert provenance['prediction_interval']['successful_refits'] == 1000
    assert provenance['calibration']['x_basis'] == 'nominal'
    assert provenance['alternative_models']['deltaA_4pl']['status'] == 'available'
    assert provenance['alternative_models']['pls']['status'] == 'available'
    assert provenance['alternative_models']['gaussian_process']['status'] == 'available'
    assert len(pd.read_csv(tmp_path/'result/alternative_predictions.csv')) == 3
    assert len(pd.read_csv(tmp_path/'result/bootstrap_distribution.csv')) == 1000
    assert 'BLANK_SINGLE_FRAME' in provenance['warnings']
    assert (tmp_path/'result/calibration.used.csv').read_bytes() == paths[0].read_bytes()
    used = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    used['calibration']['x_basis'] = 'hplc'
    config_path.write_text(yaml.safe_dump(used),encoding='utf-8')
    hplc = run_calibration(load_settings(config_path),*paths,tmp_path/'hplc',dict(warnings=[]))
    assert hplc.iloc[0].concentration == pytest.approx(result.iloc[0].concentration*1.05,rel=1e-6)
    assert hplc.iloc[0].x_basis == 'hplc'


@pytest.mark.parametrize('issue', ['validation_training', 'blank_matrix', 'missing_level', 'rejected', 'dataset'])
def test_csv_input_guards(tmp_path, config, issue):
    config_path, paths, _ = csv_case(tmp_path, config)
    index = 3 if issue == 'blank_matrix' else 2 if issue == 'dataset' else 0
    data = pd.read_csv(paths[index])
    if issue == 'validation_training':
        data['dataset'] = 'Validation'
    elif issue == 'blank_matrix':
        data['matrix_id'] = 'different'
    elif issue == 'missing_level':
        data = data.iloc[3:]
    elif issue == 'rejected':
        data['qc_status'] = 'reject'
    elif issue == 'dataset':
        data['dataset'] = 'Validation'
    data.to_csv(paths[index],index=False)
    with pytest.raises(InputError):
        run_calibration(load_settings(config_path),*paths,tmp_path/'result',dict(warnings=[]))


def test_csv_buffer_correction_bounds_and_distance_flags(tmp_path, config):
    config_path, paths, _ = csv_case(tmp_path, config)
    settings = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    settings['matrix']['descriptors']['phosphate'] = {**matrix(), 'reaction_buffer_type':'phosphate'}
    settings['calibration']['buffer_correction'] = dict(enabled=True, constant_tolerance=.0001)
    config_path.write_text(yaml.safe_dump(settings),encoding='utf-8')
    cal = pd.read_csv(paths[0])
    columns = ['u','v','deltaA_rgb_R','deltaA_rgb_G','deltaA_rgb_B']
    original = cal[columns].to_numpy().copy()
    offset = np.array([.01,.02,.015,.018,.002])
    phosphate = np.arange(len(cal)) < len(cal)//2
    cal['buffer_type'] = np.where(phosphate, 'phosphate', 'TAPS')
    cal['matrix_id'] = np.where(phosphate, 'phosphate', 'std')
    cal['pH'] = 7.6
    cal.loc[phosphate,columns] = cal.loc[phosphate,columns].to_numpy() - offset
    cal.to_csv(paths[0],index=False)
    overlap = []
    for ph in (7.4,7.6,7.8):
        for kind in ('phosphate','TAPS'):
            for rep in range(3):
                coords = np.ones(len(columns))*.2 + (offset if kind == 'TAPS' else 0)
                overlap.append(dict(pH=ph,buffer_type=kind,replicate_id=rep,**dict(zip(columns,coords))))
    overlap_path = tmp_path/'overlap.csv'
    pd.DataFrame(overlap).to_csv(overlap_path,index=False)
    model = Trajectory(np.repeat(levels(),3),original[:,:2])
    query = [model.evaluate(0)-model.evaluate(0,1)*.1, model.evaluate(1)+model.evaluate(1,1)*.1]
    tangent = model.evaluate(.5,1)
    normal = np.array([-tangent[1],tangent[0]])/np.linalg.norm(tangent)
    query.append(model.evaluate(.5)+normal*.02)
    # An in-range point below LOQ must also be censored.
    query.append(model.evaluate(.000001))
    sample = pd.read_csv(paths[2])
    sample = pd.concat([sample]*len(query),ignore_index=True)
    sample['sample_id'] = ['low','high','off_path','sub_loq']
    sample[['u','v']] = np.array(query)
    sample.to_csv(paths[2],index=False)
    output = tmp_path/'result'
    run_calibration(load_settings(config_path),*paths,output,dict(warnings=[]),overlap_path)
    result = pd.read_csv(output/'concentrations.csv').set_index('sample_id')
    assert result.loc['low','report'] == '< LOQ'
    assert result.loc['high','report'] == '> 상한'
    assert result.loc['sub_loq','report'] == '< LOQ'
    assert result.loc[['low','high','sub_loq'],'concentration'].isna().all()
    assert result.loc['off_path','distance_flag']
    assert np.isfinite(result.loc['off_path','concentration'])
    alternatives = pd.read_csv(output/'alternative_predictions.csv')
    assert alternatives[alternatives.sample_id.isin(['low','high'])].concentration.isna().all()
    corrected = pd.read_csv(output/'calibration_projection.csv')
    np.testing.assert_allclose(corrected[columns],original,atol=1e-14)
    np.testing.assert_array_equal(corrected.buffer_correction_applied,phosphate)
    assert (output/'samples.used.csv').read_bytes() == paths[2].read_bytes()
    assert json.loads((output/'provenance.json').read_text(encoding='utf-8'))['buffer_correction']['model'] == 'constant'


def test_cli_validation_gate_and_invalid_noise(tmp_path, config):
    config_path, paths, _ = csv_case(tmp_path,config)
    values = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    values['input']['dataset'] = 'Validation'
    config_path.write_text(yaml.safe_dump(values),encoding='utf-8')
    run = CliRunner().invoke(app,['calibrate','--calibration-data',str(paths[0]),'--concentrations',str(paths[1]),
                                 '--samples',str(paths[2]),'--blank',str(paths[3]),'--config',str(config_path),
                                 '--fixture',str(ROOT/'config/fixture.yaml'),'--output',str(tmp_path/'forbidden'),
                                 '--exploratory'])
    assert run.exit_code == 2
    assert 'Validation' in run.output
    assert not (tmp_path/'forbidden').exists()
    c,x = training()
    with pytest.raises(InputError,match='positive semidefinite'):
        prediction_bootstrap(c,x,x[:1],np.array([[[.01,.1],[.1,.01]]]))


def test_gp_rank_one_span_and_zero_blank_noise_failures():
    c = np.repeat(levels(),3)
    x = np.c_[c/c.max(),2*c/c.max()]
    model = GaussianProcess(c,x)
    values,within = model.predict(np.array([x[5],[x[5,0],x[5,1]+.01]]))
    assert within.tolist() == [True,False]
    assert np.isfinite(values[0]) and np.isnan(values[1])
    trajectory = Trajectory(c,x)
    with pytest.raises(InputError,match='ZERO_BLANK_NOISE'):
        detection_limits(trajectory,np.zeros((20,2)),['a']*20,['a']*20)
    with pytest.raises(InputError,match='zero-concentration'):
        shifted = Trajectory(c+levels()[1],x)
        detection_limits(shifted,np.zeros((20,2)),['a']*20,['a']*20)


def test_empirical_coverage_across_independent_calibrations():
    rng = np.random.default_rng(620)
    covered, widths = [], []
    for repetition in range(4):
        c,x = training(seed=621+repetition,noise=.00012)
        # Shared concentration-preparation errors plus replicate noise, all independently regenerated.
        x += np.repeat(rng.normal(0,.00010,(len(levels()),2)),3,axis=0)
        known = rng.uniform(levels()[4],levels()[-3],25)
        points = truth(known)+rng.normal(0,.0005,(len(known),2))
        covariance = np.tile(np.eye(2)*.0005**2,(len(known),1,1))
        intervals,_,_ = prediction_bootstrap(c,x,points,covariance,seed=631+repetition)
        low,high = intervals.pi_lower.to_numpy(),intervals.pi_upper.to_numpy()
        low[intervals.pi_lower_censored] = -np.inf
        high[intervals.pi_upper_censored] = np.inf
        covered.extend((known>=low)&(known<=high))
        widths.extend(high-low)
    print(f'\nM6 repeated-calibration coverage: {np.mean(covered):.4f} '
          f'({sum(covered)}/{len(covered)}, four independent calibrations, 1000 refits each); '
          f'median PI width={np.median(widths):.6f}')
    assert np.mean(covered) >= .90
    assert np.median(widths) < levels().max()*.1
