"""Known analytical answers and independent numerical oracles for PROMPT 5.19."""
from copy import deepcopy
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from typer.testing import CliRunner

from colorimetry.agreement import (bland_altman, compare_methods, deming, hplus_equivalent,
                                  icc_2_1, passing_bablok, repeatability, tpa_equivalent)
from colorimetry.agreement_report import options, run_agreement, run_equivalents
from colorimetry.cli import app
from colorimetry.config import InputError, load_settings
from colorimetry.reporting import read_table
from test_milestone7 import saved_settings

ROOT = Path(__file__).resolve().parents[1]


def test_bland_altman_known_arithmetic_and_all_confidence_limits():
    # Differences 0,1,2,3,4: mean=2, sample variance=5/2.
    result = bland_altman([1, 2, 4, 7, 11], [1, 3, 6, 10, 15])
    expected = dict(bias=2., sd_difference=np.sqrt(2.5), loa_low=-1.0989751615228078,
        loa_high=5.098975161522808, bias_ci_low=.036756838522442825,
        bias_ci_high=3.963243161477557, loa_low_ci_low=-4.719502035776786,
        loa_low_ci_high=2.521551712731171, loa_high_ci_low=1.478448287268829,
        loa_high_ci_high=8.719502035776786)
    # Benchmarks from t(4)=2.7764451052, z=1.95996398454 and delta-method SE.
    for name, answer in expected.items():
        assert result[name] == pytest.approx(answer, abs=1e-10)
    assert result['proportional_slope'] == pytest.approx(60/187)
    assert result['proportional_slope_ci_low'] == pytest.approx(.20459760924936862)
    assert result['proportional_slope_ci_high'] == pytest.approx(.4371136206971554)
    assert result['proportional_p'] == pytest.approx(.0031090131086883507)


def test_bland_altman_ci_is_not_loa_and_constant_difference_is_defined():
    x = np.arange(12.)
    result = bland_altman(x, x+3.)
    for name in ('bias', 'loa_low', 'loa_high', 'bias_ci_low', 'loa_low_ci_high'):
        assert result[name] == 3.
    assert result['proportional_p'] == 1
    assert result['proportional_slope_ci_low'] == result['proportional_slope_ci_high'] == 0
    varying = bland_altman(x, x+np.sin(x))
    narrower = bland_altman(x, x+np.sin(x), confidence=.8)
    assert varying['loa_low'] == narrower['loa_low']
    assert varying['bias_ci_low'] < narrower['bias_ci_low']
    assert bland_altman([1,2,3], [3,2,1])['proportional_status'].startswith('unavailable')


def tls_oracle(x, y, variance_ratio):
    # Independent SVD of whitened points, not the quadratic used by Deming.
    points = np.column_stack([x, y/np.sqrt(variance_ratio)])
    _, _, vt = np.linalg.svd(points-points.mean(axis=0), full_matrices=False)
    slope = vt[0, 1]/vt[0, 0]*np.sqrt(variance_ratio)
    return y.mean()-slope*x.mean(), slope


@pytest.mark.parametrize('ratio', [.04, 1., 25.])
def test_deming_weighted_tls_oracle_and_reverse_methods(ratio):
    x = np.array([1.,2.,3.,5.,8.,9.,11.])
    y = np.array([2.,5.,5.,11.,14.,20.,19.])
    fit = deming(x, y, ratio)
    intercept, slope = tls_oracle(x, y, ratio)
    assert fit['slope'] == pytest.approx(slope)
    assert fit['intercept'] == pytest.approx(intercept)
    reverse = deming(y, x, 1/ratio)
    assert reverse['slope'] == pytest.approx(1/slope)
    assert reverse['intercept'] == pytest.approx(-intercept/slope)


def test_deming_simple_radical_and_negative_slope():
    # x-centered=(-1,0,1), y-centered=(-1,0,2)-1/3; xx=2, yy=14/3, xy=3.
    expected = (4+np.sqrt(97))/9
    fit = deming([-1,0,1], [-1,0,2])
    assert fit['slope'] == pytest.approx(expected)
    assert fit['intercept'] == pytest.approx(1/3)
    assert deming([-1,0,1], [1,0,-2])['slope'] == pytest.approx(-expected)


def test_passing_bablok_shift_is_not_theil_sen():
    # Eligible sorted slopes: -3, 1/3, 1/2, 1, 5/4, 2, 2, 4, 5.
    # The -1 pair is excluded. K=1, N=9: rank 5+1 -> slope=2, intercept=0.
    fit = passing_bablok([0,1,2,3,4], [0,4,1,6,5])
    assert fit['eligible_pair_slopes'] == 9
    assert fit['rank_shift'] == 1
    assert fit['slope'] == 2
    assert fit['intercept'] == 0
    assert stats.theilslopes([0,4,1,6,5], [0,1,2,3,4]).slope != fit['slope']


def test_passing_bablok_tangent_median_and_axis_ties():
    fit = passing_bablok(np.arange(5), [1,4,2,8,9])
    assert fit['slope'] == pytest.approx(Fraction(13,6))
    assert fit['intercept'] == 1
    assert fit['rank_shift'] == 1
    tied = passing_bablok([0,0,1,2,3], [1,1,3,5,7])
    assert tied['slope'] == 2
    vertical = passing_bablok([0,0,1,2,3], [1,2,3,5,7])
    assert np.isfinite(vertical['slope'])


def test_icc_published_shrout_fleiss_six_by_four_and_f_ci():
    # Original S&F table, also psych::ICC help example. Exact rational ANOVA:
    # MSR=1349/120, MSC=2339/72, MSE=367/360 -> ICC2=184/635.
    # CI reference independently solved F CDF via beta-integral root finding,
    # two-sided .975 quantiles, McGraw-Wong v=4.785143862212763.
    ratings = [[9,2,5,8],[6,1,3,2],[8,4,6,8],[7,1,2,6],[10,5,6,9],[6,2,4,7]]
    result = icc_2_1(ratings)
    for name, value in dict(ms_subject=1349/120, ms_rater=2339/72, ms_error=367/360,
        icc=184/635, ci_df=4.785143862212763, ci_low=.018786513374712002,
        ci_high=.7610843696489534).items():
        assert result[name] == pytest.approx(value, abs=1e-12)
    permuted = np.array(ratings)[::-1, ::-1]*100+23
    assert icc_2_1(permuted)['icc'] == pytest.approx(result['icc'])
    assert icc_2_1(permuted)['ci_low'] == pytest.approx(result['ci_low'])


def test_icc_absolute_not_consistency_and_negative_estimates_retained():
    # Both perfectly correlated but rater offset: MSR=7, MSC=12, MSE=0 -> ICC=7/11.
    fit = icc_2_1(np.column_stack([np.arange(6.), np.arange(6.)+2]))
    assert fit['icc'] == pytest.approx(7/11)
    assert fit['ci_low'] < fit['icc'] < fit['ci_high']
    identity = icc_2_1(np.column_stack([np.arange(6.), np.arange(6.)]))
    assert identity['icc'] == identity['ci_low'] == identity['ci_high'] == 1
    negative = icc_2_1([[1,5],[2,4],[3,3],[4,2],[5,1]])
    assert negative['icc'] < 0
    with pytest.raises(InputError, match='undefined'):
        icc_2_1(np.ones((4,2)))


def test_regression_confidence_intervals_exact_affine_known_answer():
    x = np.arange(12.)
    result, draws = compare_methods(x, 2*x+3, n_bootstrap=1000, seed=19)
    assert len(draws) == 1000
    for method in ('deming', 'passing_bablok'):
        row = result[method]
        assert row['failed_draws'] == 0
        for suffix in ('', '_ci_low', '_ci_high'):
            assert row['slope'+suffix] == pytest.approx(2)
            assert row['intercept'+suffix] == pytest.approx(3)
    assert result['icc_2_1']['icc'] < 1  # Absolute ICC penalizes slope and offset.


def test_bootstrap_nontrivial_ci_with_independent_svd_and_rational_pb_oracles():
    x = np.arange(8.)
    y = np.array([1.,4.,2.,8.,9.,9.,14.,17.])
    result, draws = compare_methods(x, y, n_bootstrap=1000, seed=68, variance_ratio=4)
    reference_deming, reference_pb, intercepts_deming, intercepts_pb = [], [], [], []
    for ids in draws['indices']:
        ix = list(map(int, ids.split()))
        a, b = x[ix], y[ix]
        intercept, slope = tls_oracle(a, b, 4)
        reference_deming.append(slope)
        intercepts_deming.append(intercept)
        # Independent exact-rational enumeration for PB (no vertical x in this fixture).
        slopes = []
        for i in range(len(ix)):
            for j in range(i):
                if a[i] != a[j]:
                    value = Fraction(int(b[i]-b[j]), int(a[i]-a[j]))
                    if value != -1:
                        slopes.append(value)
        slopes.sort()
        shift = sum(s < -1 for s in slopes)
        low, high = (len(slopes)-1)//2+shift, len(slopes)//2+shift
        slope = (slopes[low]+slopes[high])/2
        reference_pb.append(float(slope))
        residuals = sorted(Fraction(int(bv))-slope*Fraction(int(av)) for av, bv in zip(a, b))
        intercepts_pb.append(float((residuals[3]+residuals[4])/2))
    # floor(.025*999)=24; ceil(.975*999)=975. Known order-statistic definition.
    for method, slopes in [('deming', reference_deming), ('passing_bablok', reference_pb)]:
        assert result[method]['slope_ci_low'] == pytest.approx(sorted(slopes)[24])
        assert result[method]['slope_ci_high'] == pytest.approx(sorted(slopes)[975])
    for method, values in [('deming', intercepts_deming), ('passing_bablok', intercepts_pb)]:
        assert result[method]['intercept_ci_low'] == pytest.approx(sorted(values)[24])
        assert result[method]['intercept_ci_high'] == pytest.approx(sorted(values)[975])
    _, same = compare_methods(x, y, n_bootstrap=1000, seed=68, variance_ratio=4)
    pd.testing.assert_frame_equal(draws, same)


def test_degenerate_bootstraps_preserve_probability_and_unbounded_ci():
    result, draws = compare_methods([1,2,3], [3,5,7], n_bootstrap=1000, seed=7)
    assert len(draws) == 1000
    assert result['deming']['failed_draws'] > 25
    assert result['passing_bablok']['failed_draws'] > 25
    for name in ('deming', 'passing_bablok'):
        assert result[name]['slope_ci_low'] == -np.inf
        assert result[name]['slope_ci_high'] == np.inf
    negative, _ = compare_methods(np.arange(10.), -np.arange(10.), n_bootstrap=1000)
    assert negative['passing_bablok']['status'] == 'unavailable'
    assert negative['deming']['slope'] == -1


@pytest.mark.parametrize('call', [lambda: bland_altman([1,2], [1,2]),
    lambda: bland_altman([1,2,3], [1,2,np.nan]), lambda: bland_altman([1,2,3],[1,2,3], confidence=1),
    lambda: deming([1,2,3],[2,3,4], 0), lambda: deming([1,1,1],[1,2,3]),
    lambda: passing_bablok([1,2,3],[3,2,1]), lambda: passing_bablok([1,2,3],[1,2,3], 2),
    lambda: icc_2_1([[1,np.nan],[2,3]]),
    lambda: compare_methods([1,2,3],[1,2,3], n_bootstrap=999)])
def test_invalid_or_unidentified_statistics_fail_explicitly(call):
    with pytest.raises(InputError):
        call()


def replicates():
    # Session means 10,14; within MS=2, between MS=16, n0=2 -> component7.
    return pd.DataFrame(dict(method_id='assay', concentration_id='CSV-level', unit='uM',
        session_id=['A','A','B','B'], replicate_id=['01','02','01','02'], value=[9.,11.,13.,15.]))


def test_concentration_cv_components_known_answer_and_unbalanced_design():
    result = repeatability(replicates()).iloc[0]
    assert result.sd_r == pytest.approx(np.sqrt(2))
    assert result.session_variance == 7
    assert result.sd_R == 3
    assert result.cv_r_pct == pytest.approx(100*np.sqrt(2)/12)
    assert result.cv_R_pct == 25
    unbalanced = pd.concat([replicates(), pd.DataFrame([dict(replicates().iloc[0], replicate_id='03', value=10.)])])
    row = repeatability(unbalanced).iloc[0]
    assert row.effective_replicates == pytest.approx(2.4)
    assert row.ms_within == pytest.approx(4/3)
    assert row.ms_between == pytest.approx(19.2)


def test_cv_negative_component_zero_mean_and_invalid_repetition():
    table = replicates()
    table['value'] = [-1.,1.,-1.,1.]
    row = repeatability(table).iloc[0]
    assert row.session_variance_raw < 0 and row.session_variance == 0
    assert np.isnan(row.cv_r_pct)
    assert 'nonpositive_mean' in row['flags']
    with pytest.raises(InputError, match='two sessions'):
        repeatability(table.iloc[:2])
    with pytest.raises(InputError, match='duplicate'):
        repeatability(pd.concat([table, table.iloc[:1]]))


def test_hplus_and_tpa_equivalents_known_stoichiometry():
    assert hplus_equivalent(3, 4, 999) == 10
    assert tpa_equivalent(3, 4, 999) == 5
    assert tpa_equivalent(3, 4, 999, h_per_tpa=4) == 2.5
    np.testing.assert_array_equal(hplus_equivalent([0,3,6], [6,4,2], [99,99,99]), [6,10,14])
    assert hplus_equivalent(0,0,100) == 0


@pytest.mark.parametrize('args', [(1,-1,0), (1,2,np.nan), (1,np.inf,0), ([1,2],[1,2,3],0)])
def test_species_invalid_values_including_zero_weight_bhet_are_rejected(args):
    with pytest.raises(InputError):
        hplus_equivalent(*args)


def settings(tmp_path):
    values = deepcopy(load_settings(ROOT/'config/photometry.yaml').values)
    values['input'].update(dataset='synthetic', synthetic=True)
    values['agreement']['n_bootstrap'] = 1000
    return saved_settings(tmp_path, values)


def pairs_table():
    return pd.DataFrame(dict(comparison_id='01', sample_id=[f'{i:02}' for i in range(12)],
        method_x='reference', method_y='assay', unit_x='uM', unit_y='uM',
        x=np.arange(12.), y=3+2*np.arange(12.), status_x='quantified', status_y='quantified',
        qc_x='pass', qc_y='pass', operator_x='researcher', operator_y='lay', dataset='synthetic', synthetic=True))


def species_table():
    return pd.DataFrame(dict(sample_id=['01','01','02'], draw=[1,2,1], tpa=[3.,6.,''], mhet=[4.,2.,''],
        bhet=[999.,999.,''], unit_tpa='uM', unit_mhet='uM', unit_bhet='uM',
        status_tpa=['quantified','quantified','below_loq'], status_mhet='quantified', status_bhet='quantified',
        qc_status='pass', dataset='synthetic', synthetic=True))


def test_agreement_cli_reports_lay_researcher_counts_all_draws_and_cv(tmp_path):
    cfg = settings(tmp_path)
    pairs = pairs_table()
    pairs['y'] = pairs.y.astype(object)
    pairs.loc[11, ['status_y', 'y']] = ['above_range', '']
    pairs.loc[10, 'qc_y'] = 'fail'
    pairs.to_csv(tmp_path/'pairs.csv', index=False)
    rep = replicates().assign(status='quantified', qc_status='pass', dataset='synthetic', synthetic=True)
    rep.to_csv(tmp_path/'rep.csv', index=False)
    output = tmp_path/'out'
    result = CliRunner().invoke(app, ['agreement','--pairs',str(tmp_path/'pairs.csv'), '--repeatability',str(tmp_path/'rep.csv'),
        '--config',str(cfg.path), '--fixture',str(ROOT/'config/fixture.yaml'), '--output',str(output)])
    assert result.exit_code == 0, result.output
    summary = read_table(output/'agreement.csv')
    assert len(summary) == 4
    assert summary.n_included.eq(10).all() and summary.n_excluded.eq(2).all()
    assert summary.lay_vs_researcher.all() and summary.comparison_id.eq('01').all()
    assert len(read_table(output/'regression_bootstrap.csv')) == 1000
    audit = read_table(output/'pairs.csv')
    assert audit.sample_id.iloc[0] == '00'
    assert audit.loc[10,'exclusion_reason'] == 'y:qc_fail'
    assert audit.loc[11,'exclusion_reason'] == 'y:above_range'
    assert read_table(output/'repeatability.csv').cv_R_pct.iloc[0] == 25
    manifest = json.loads((output/'completion.json').read_text())
    assert manifest['completed'] and not manifest['concentrations_complete']
    assert {'pairs.csv','regression_bootstrap.csv','provenance.json','rules.json'}.issubset(manifest['files'])
    provenance = json.loads((output/'provenance.json').read_text())
    assert {'pairs','repeatability'} == set(provenance['inputs'])
    assert 'Var(error_y)/Var(error_x)' in (output/'rules.json').read_text()
    assert 'LoA' in (output/'report.md').read_text(encoding='utf-8')


@pytest.mark.parametrize('mutation,match', [
    (lambda t:t.assign(unit_y='mM'), 'same unit'),
    (lambda t:t.assign(dataset='validation'), 'access gate'),
    (lambda t:t.assign(synthetic=False), 'access gate'),
    (lambda t:t.assign(sample_id='duplicate'), 'Duplicate'),
    (lambda t:t.assign(operator_y='guessed'), 'operator'),
    (lambda t:t.assign(x='not numeric'), 'finite'),
    (lambda t:t.assign(method_y=['other']+['assay']*11), 'fixed methods')])
def test_pair_input_contract(tmp_path, mutation, match):
    path = tmp_path/'pairs.csv'
    mutation(pairs_table()).to_csv(path, index=False)
    with pytest.raises(InputError, match=match):
        run_agreement(settings(tmp_path), path, tmp_path/'out')


def test_fewer_than_three_pairs_reported_without_fabricating_statistics(tmp_path):
    path = tmp_path/'pairs.csv'
    pairs_table().iloc[:2].to_csv(path, index=False)
    summary, unavailable = run_agreement(settings(tmp_path), path, tmp_path/'out')
    assert unavailable and summary.status.eq('unavailable').all()
    assert len(read_table(tmp_path/'out/pairs.csv')) == 2


def test_equivalents_cli_joint_draws_preserved_and_censored_not_imputed(tmp_path):
    cfg = settings(tmp_path)
    path = tmp_path/'species.csv'
    species_table().to_csv(path, index=False)
    out = tmp_path/'out'
    result = CliRunner().invoke(app, ['hplus-equivalent','--species',str(path),'--config',str(cfg.path),
        '--fixture',str(ROOT/'config/fixture.yaml'),'--output',str(out)])
    assert result.exit_code == 1, result.output  # censored row is preserved as unavailable
    table = read_table(out/'equivalents.csv')
    assert table.draw.tolist() == [1,2,1]
    assert table.sample_id.tolist() == ['01','01','02']
    assert table.hplus_equivalent.iloc[:2].astype(float).tolist() == [10.,14.]
    assert table.tpa_equivalent.iloc[:2].astype(float).tolist() == [5.,7.]
    assert table.hplus_equivalent.iloc[2] == table.tpa_equivalent.iloc[2] == ''
    assert table.status.tolist() == ['quantified','quantified','unavailable']
    assert table.unit_tpa.eq('uM').all() and table.h_per_tpa.eq(2).all()


@pytest.mark.parametrize('mutation,match', [
    (lambda t:t.assign(unit_bhet='mM'), 'same declared molar'),
    (lambda t:t.assign(unit_tpa='mg/L',unit_mhet='mg/L',unit_bhet='mg/L'), 'molar'),
    (lambda t:t.drop(columns='bhet'), 'three species'),
    (lambda t:t.assign(draw=1), 'Duplicate'),
    (lambda t:t.assign(bhet=-1), 'nonnegative'),
    (lambda t:t.assign(qc_status='unknown'), 'qc_status')])
def test_equivalents_input_contract(tmp_path, mutation, match):
    path = tmp_path/'species.csv'
    mutation(species_table()).to_csv(path, index=False)
    with pytest.raises(InputError, match=match):
        run_equivalents(settings(tmp_path), path, tmp_path/'out')


@pytest.mark.parametrize('key,value', [('n_bootstrap',999), ('seed',-1), ('confidence',1), ('variance_ratio',0),
                                      ('h_per_tpa',0), ('max_pairwise_slopes',1), ('seed',True)])
def test_invalid_options(tmp_path, key, value):
    cfg = settings(tmp_path)
    cfg.values['agreement'][key] = value
    with pytest.raises(InputError):
        options(cfg)


def test_validation_gate_and_existing_output_protection(tmp_path):
    cfg = settings(tmp_path)
    cfg.values['input']['dataset'] = 'validation'
    cfg = saved_settings(tmp_path, cfg.values)
    result = CliRunner().invoke(app, ['agreement','--pairs',str(tmp_path/'nonexistent.csv'),
        '--config',str(cfg.path),'--fixture',str(ROOT/'config/fixture.yaml'),'--output',str(tmp_path/'blocked')])
    assert result.exit_code == 2 and 'Validation' in result.output
    assert not (tmp_path/'blocked').exists()
    cfg = settings(tmp_path)
    path = tmp_path/'species.csv'
    species_table().iloc[:2].to_csv(path, index=False)
    run_equivalents(cfg,path,tmp_path/'out')
    with pytest.raises(InputError, match='empty output'):
        run_equivalents(cfg,path,tmp_path/'out')


def test_multiple_comparisons_order_invariance_and_unbounded_report(tmp_path):
    cfg = settings(tmp_path)
    cfg.values['agreement']['variance_ratio'] = 4
    table = pd.concat([pairs_table(), pairs_table().iloc[:3].assign(comparison_id='02')], ignore_index=True)
    path = tmp_path/'pairs.csv'
    table.to_csv(path,index=False)
    first, unavailable = run_agreement(cfg,path,tmp_path/'a')
    assert unavailable
    table.sample(frac=1, random_state=12).to_csv(path,index=False)
    second, _ = run_agreement(cfg,path,tmp_path/'b')
    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(read_table(tmp_path/'a/regression_bootstrap.csv'),
                                  read_table(tmp_path/'b/regression_bootstrap.csv'))
    assert first[first.statistic.eq('deming')].variance_ratio.eq(4).all()
    ci = first[first.comparison_id.eq('02') & first.statistic.eq('passing_bablok')].iloc[0]
    assert ci.slope_ci_low == -np.inf and ci.slope_ci_high == np.inf


def test_hplus_custom_divisor_and_failed_qc_preserved(tmp_path):
    cfg = settings(tmp_path)
    cfg.values['agreement']['h_per_tpa'] = 4
    source = species_table()
    source.loc[1, 'qc_status'] = 'fail'
    path = tmp_path/'species.csv'
    source.to_csv(path,index=False)
    result = run_equivalents(cfg,path,tmp_path/'out')
    assert result.hplus_equivalent.iloc[0] == 10
    assert result.tpa_equivalent.iloc[0] == 2.5
    assert result.status.iloc[1] == 'rejected'
    assert np.isnan(result.tpa_equivalent.iloc[1])
    assert result.status.iloc[2] == 'unavailable'


def test_unavailable_cv_group_preserved_and_warning_pairs_included(tmp_path):
    cfg = settings(tmp_path)
    pairs = pairs_table().assign(qc_y='warn')
    path, rep_path = tmp_path/'pairs.csv', tmp_path/'rep.csv'
    pairs.to_csv(path,index=False)
    rep = replicates().assign(status='quantified',qc_status='pass',dataset='synthetic',synthetic=True)
    rep.loc[2:, 'status'] = 'below_loq'
    rep.to_csv(rep_path,index=False)
    summary, unavailable = run_agreement(cfg,path,tmp_path/'out',repeatability_path=rep_path)
    assert unavailable and summary.n_included.eq(12).all()
    cv = read_table(tmp_path/'out/repeatability.csv')
    assert cv.status.iloc[0] == 'unavailable' and cv.n_excluded.iloc[0] == 2
    assert len(read_table(tmp_path/'out/replicates.csv')) == 4


@pytest.mark.parametrize('draw', [0,-1,.5,'bad'])
def test_invalid_species_draw_identity(tmp_path, draw):
    path = tmp_path/'species.csv'
    source = species_table()
    source['draw'] = source.draw.astype(object)
    source.loc[0,'draw'] = draw
    source.to_csv(path,index=False)
    with pytest.raises(InputError, match='positive integer'):
        run_equivalents(settings(tmp_path),path,tmp_path/'out')


def test_hplus_cli_korean_windows_console_encoding(tmp_path):
    cfg = settings(tmp_path)
    path = tmp_path/'species.csv'
    species_table().iloc[:2].to_csv(path,index=False)
    result = subprocess.run([sys.executable,'-m','colorimetry.cli','hplus-equivalent',
        '--species',str(path),'--config',str(cfg.path),'--fixture',str(ROOT/'config/fixture.yaml'),
        '--output',str(tmp_path/'out')], cwd=ROOT, env=dict(os.environ,PYTHONIOENCODING='cp949'),
        capture_output=True, text=True, encoding='cp949', check=False)
    assert result.returncode == 0, result.stderr
    assert 'H+' in result.stdout
