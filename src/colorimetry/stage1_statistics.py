"""Conditional CC curve diagnostics using existing 4PL and agreement engines.

Intervals below concern fitted mean curves, never sample prediction intervals.
No unsupported concentration is extrapolated; non-identifiable draws are kept.
"""
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from .agreement import bland_altman, icc_2_1
from .bootstrap import cluster_indices
from .calibration_models import FourPL
from .config import InputError


def fit_curve(table, metric):
    standard = table[table.role.eq('standard')]
    counts = standard.groupby('nominal_uM').size()
    if len(counts) < 4 or (counts < 2).any() or 0 not in counts.index:
        raise InputError('검량에는 0점을 포함한 4수준 이상과 수준당 시료 2개 이상이 필요합니다.')
    return FourPL(standard.nominal_uM.to_numpy(float), standard[metric].to_numpy(float)), standard


def curve_report(table, metric, n_bootstrap, progress=lambda *args: None, seed=1105):
    model, standard = fit_curve(table, metric)
    c, signal = standard.nominal_uM.to_numpy(float), standard[metric].to_numpy(float)
    grid = np.linspace(model.minimum, model.maximum, 161)
    rng = np.random.default_rng(seed)
    draws, failures = [], []
    for i in range(n_bootstrap):
        indices, sampled_levels = cluster_indices(c, rng)
        try:
            fitted = FourPL(c[indices], signal[indices])
            values = fitted.response(grid)
            # A draw missing an endpoint cannot support that portion of the grid.
            values[(grid < fitted.minimum) | (grid > fitted.maximum)] = np.nan
            draws.append(values)
            failures.append(dict(draw=i, status='fit', indices=indices.tolist(), sampled_levels=sampled_levels.tolist(),
                                 parameters=fitted.parameters.tolist()))
        except (InputError, ValueError, np.linalg.LinAlgError) as exc:
            draws.append(np.full(len(grid), np.nan))
            failures.append(dict(draw=i, status='unidentified', reason=str(exc), indices=indices.tolist()))
        if (i + 1) % 100 == 0:
            progress('calibration', f'4PL 평균곡선 구간 재표본 {i + 1}/{n_bootstrap}')
    array = np.asarray(draws)
    # An unidentified fit contributes an unbounded interval rather than being
    # silently discarded and making uncertainty artificially small.
    lower_values = np.where(np.isfinite(array), array, -np.inf)
    upper_values = np.where(np.isfinite(array), array, np.inf)
    low = np.quantile(lower_values, .025, axis=0, method='lower')
    high = np.quantile(upper_values, .975, axis=0, method='higher')
    prediction, boundary = model.predict(signal)
    back = [dict(sample_id=r.sample_id, nominal_uM=float(r.nominal_uM),
                 predicted_uM=float(p) if np.isfinite(p) and b == 0 else None,
                 boundary=int(b), evaluation='training_backfit_not_independent_validation')
            for r, p, b in zip(standard.itertuples(), prediction, boundary)]
    cv = []
    for level in sorted(np.unique(c)):
        held = c == level
        if level in (model.minimum, model.maximum):
            cv.extend(dict(sample_id=r.sample_id, nominal_uM=float(level), predicted_uM=None,
                           status='endpoint_requires_extrapolation') for r in standard.loc[held].itertuples())
            continue
        try:
            fitted = FourPL(c[~held], signal[~held])
            estimated, bounds = fitted.predict(signal[held])
            cv.extend(dict(sample_id=r.sample_id, nominal_uM=float(level),
                predicted_uM=float(p) if np.isfinite(p) and b == 0 else None,
                status='in_range' if np.isfinite(p) and b == 0 else 'outside_training_response')
                for r, p, b in zip(standard.loc[held].itertuples(), estimated, bounds))
        except (InputError, ValueError, np.linalg.LinAlgError) as exc:
            cv.extend(dict(sample_id=r.sample_id, nominal_uM=float(level), predicted_uM=None,
                           status='fit_failed', reason=str(exc)) for r in standard.loc[held].itertuples())
    scored = [r for r in cv if r['predicted_uM'] is not None]
    blanks = table[table.no_hcl_control]
    limits = dict(status='unavailable', blank_n=len(blanks), dedicated_blank_n=int(blanks.role.eq('blank').sum()),
                  calibration_zero_n=int(blanks.role.eq('standard').sum()),
                  method='bounded inverse 4PL at mean blank + response direction * k * sample SD; k=3/10',
                  qualification='exploratory_shared_calibration_zero_single_session')
    if len(blanks) >= 20:
        mean, sd = float(blanks[metric].mean()), float(blanks[metric].std(ddof=1))
        limits.update(blank_mean=mean, blank_sd=sd)
        if np.isfinite(sd) and sd > 0:
            targets = mean + model.sign * np.array([3., 10.]) * sd
            estimated, bounds = model.predict(targets)
            for name, value, bound, target in zip(('lod', 'loq'), estimated, bounds, targets):
                limits[name + '_signal'] = float(target)
                limits[name + '_uM'] = float(value) if np.isfinite(value) and bound == 0 else None
                limits[name + '_status'] = 'in_calibration_range' if np.isfinite(value) and bound == 0 else 'outside_calibration_range'
            limits['status'] = 'exploratory'
        else:
            limits['reason'] = 'blank SD가 0이거나 유효하지 않습니다.'
    else:
        limits['reason'] = 'QC 통과한 염산 무첨가 대조군이 20개 미만입니다.'
    levels = np.sort(np.unique(c))
    high_test = dict(tested_upper_uM=float(levels[-1]), confirmed_operating_upper_uM=None,
                     status='independent_validation_and_acceptance_margin_required')
    if len(levels) >= 2:
        a = signal[c == levels[-2]]; b = signal[c == levels[-1]]
        result = stats.ttest_ind(b, a, equal_var=False)
        variance = np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b)
        df = variance**2 / ((np.var(a, ddof=1)/len(a))**2/(len(a)-1) + (np.var(b, ddof=1)/len(b))**2/(len(b)-1)) if variance > 0 else np.inf
        margin = float(stats.t.ppf(.975, df) * np.sqrt(variance)) if variance > 0 else 0.
        delta = float(b.mean() - a.mean())
        slope = np.gradient(model.response(grid), grid)
        high_test.update(lower_level_uM=float(levels[-2]), upper_level_uM=float(levels[-1]),
            mean_signal_difference=delta, difference_ci95=[delta-margin, delta+margin],
            welch_p=float(result.pvalue) if np.isfinite(result.pvalue) else None,
            interval_contains_zero=delta-margin <= 0 <= delta+margin,
            upper_slope_over_max_slope=float(abs(slope[-1])/max(np.max(np.abs(slope)), 1e-15)),
            note='차이가 유의하지 않다는 결과만으로 포화·동등성·작동 상한을 확정하지 않습니다.')
    return dict(status='fit', n_standards=len(standard), n_levels=len(levels), parameters=model.parameters.tolist(),
        minimum_uM=model.minimum, maximum_uM=model.maximum, signal_rmse=model.rmse,
        response=[dict(concentration_uM=float(x), mean=float(y),
                       lower=float(l) if np.isfinite(l) else None, upper=float(u) if np.isfinite(u) else None,
                       interval_unbounded=not (np.isfinite(l) and np.isfinite(u)))
                  for x, y, l, u in zip(grid, model.response(grid), low, high)],
        bootstrap_n=n_bootstrap, bootstrap_unidentified=int(sum(r['status'] != 'fit' for r in failures)),
        limits=limits, upper_range=high_test, backfit=back, group_cv=cv,
        cv_rmse_uM=float(np.sqrt(np.mean([(r['predicted_uM']-r['nominal_uM'])**2 for r in scored]))) if scored else None,
        cv_scored_n=len(scored), cv_unavailable_n=len(cv)-len(scored)), failures


def compare_devices(table, metric, n_permutations=1000, seed=1105, progress=lambda *args: None):
    pivot = table.pivot(index='sample_id', columns='device_id', values=metric).dropna()
    devices = list(pivot.columns)
    if len(devices) < 2 or len(pivot) < 4:
        return dict(status='unavailable', reason='기기 간 공통 QC 통과 시료가 부족합니다.'), []
    ratings = pivot.to_numpy(float)
    agreement = icc_2_1(ratings)
    pairs = []
    for i, a in enumerate(devices):
        for b in devices[i + 1:]:
            pairs.append(dict(device_a=a, device_b=b, **bland_altman(pivot[a].to_numpy(), pivot[b].to_numpy())))
    joined = table.drop_duplicates('sample_id').set_index('sample_id').loc[pivot.index]
    standard = joined.role.eq('standard').to_numpy()
    c, y = joined.nominal_uM.to_numpy(float)[standard], ratings[standard]
    common_counts = pd.Series(c).value_counts()
    if len(common_counts) < 4 or common_counts.min() < 2:
        return dict(status='partial', paired_samples=len(pivot), icc=agreement, pairs=pairs,
                    curve_test_status='insufficient_common_standard_levels'), []
    def sse(values):
        common = FourPL(np.tile(c, values.shape[1]), values.T.ravel())
        shared = float(np.sum((values-common.response(c)[:, None])**2))
        separate = 0.
        for j in range(values.shape[1]):
            fit = FourPL(c, values[:, j])
            separate += float(np.sum((values[:, j]-fit.response(c))**2))
        return max(0., shared-separate)
    try:
        observed = sse(y)
    except (InputError, ValueError, np.linalg.LinAlgError) as exc:
        return dict(status='partial', paired_samples=len(pivot), icc=agreement, pairs=pairs,
                    curve_test_status='unidentified', reason=str(exc)), []
    rng = np.random.default_rng(seed)
    draws, exceed = [], 0
    for i in range(n_permutations):
        order = np.array([rng.permutation(y.shape[1]) for _ in range(len(y))])
        shuffled = np.take_along_axis(y, order, axis=1)
        try:
            statistic = sse(shuffled)
            greater = statistic >= observed
            draws.append(dict(draw=i, statistic=statistic, status='fit'))
        except (InputError, ValueError, np.linalg.LinAlgError) as exc:
            # Unidentified permutations count against rejecting the null.
            greater = True
            draws.append(dict(draw=i, statistic=None, status='unidentified', reason=str(exc)))
        exceed += int(greater)
        if (i + 1) % 100 == 0:
            progress('agreement', f'시료 내 기기 라벨 재배열 {i + 1}/{n_permutations}')
    return dict(status='available', paired_samples=len(pivot), devices=devices, icc=agreement, pairs=pairs,
        curve_test='within-physical-tube device-label permutation; common vs device-specific 4PL SSE gain',
        curve_test_statistic=observed, curve_test_p=(exceed+1)/(n_permutations+1), permutation_n=n_permutations,
        unidentified_permutations=sum(r['status'] != 'fit' for r in draws),
        merge_equivalence_proven=False, pooling_status='equivalence_margin_and_independent_validation_required'), draws
