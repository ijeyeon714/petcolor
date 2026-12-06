"""Concentration-cluster bootstrap with repositioning noise and explicit censoring."""
import numpy as np
import pandas as pd

from .calibration import Trajectory, bounded_result, calibration_arrays, numeric
from .config import InputError
from .calibration_models import Quantifier


def cluster_indices(concentration, rng):
    levels = np.unique(concentration)
    sampled = rng.choice(levels, len(levels), replace=True)
    # A selected concentration carries ALL its replicates, including repeated clusters.
    indices = np.concatenate([np.flatnonzero(concentration == value) for value in sampled])
    return indices, sampled


def prediction_bootstrap(concentration, points, samples, reposition_covariance, *,
                         n_resamples=1000, seed=0, confidence=.95, smoothing=1., loq=0.,
                         sample_ids=None, model_kind='trajectory_pchip', max_components=3, max_attempt_multiplier=50):
    c, x = calibration_arrays(concentration, points)
    samples = numeric(samples, 2)
    if len(samples)==0 or model_kind not in ('trajectory_pchip','four_pl','pls','gp'):
        raise InputError('Nonempty samples and a supported bootstrap model are required')
    covariance = numeric(reposition_covariance, 3)
    if type(n_resamples) is not int or n_resamples < 1000:
        raise InputError('Bootstrap requires at least 1000 successful concentration-cluster refits')
    if type(max_attempt_multiplier) is not int or max_attempt_multiplier < 1:
        raise InputError('max_attempt_multiplier must be a positive integer')
    if not 0 < confidence < 1:
        raise InputError('confidence must be between zero and one')
    n, dim = samples.shape
    if covariance.shape != (n, dim, dim) or dim != x.shape[1]:
        raise InputError('Repositioning covariance must have shape (sample, dimension, dimension)')
    if not np.allclose(covariance, covariance.swapaxes(1, 2), rtol=0, atol=1e-14):
        raise InputError('Repositioning covariance must be symmetric')
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if np.any(eigenvalues < -1e-14):
        raise InputError('Repositioning covariance must be positive semidefinite')
    transforms = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))[:, None, :]
    ids = list(map(str, sample_ids)) if sample_ids is not None else list(map(str, range(n)))
    if len(ids) != n or len(set(ids)) != n:
        raise InputError('Unique sample IDs required for bootstrap export')
    rng = np.random.default_rng(seed)
    draws, audit = [], []
    successful, attempts = 0, 0
    while successful < n_resamples:
        attempts += 1
        if attempts > n_resamples * max_attempt_multiplier:
            raise InputError('Too few identifiable cluster resamples; no reliable prediction interval')
        indices, selected = cluster_indices(c, rng)
        record = dict(attempt=attempts, selected_concentrations=';'.join(map(str, selected)),
                      unique_concentrations=len(np.unique(selected)), status='fit_failed', error='')
        try:
            fitted = (Trajectory(c[indices], x[indices], smoothing=smoothing) if model_kind == 'trajectory_pchip'
                      else Quantifier(c[indices], x[indices], model_kind, smoothing, max_components))
        except (ValueError, np.linalg.LinAlgError) as exc:
            record['error'] = str(exc)
            audit.append(record)
            continue
        successful += 1
        record.update(status='available', draw=successful)
        audit.append(record)
        jitter = np.einsum('nij,nj->ni', transforms, rng.normal(size=(n, dim)))
        values, projection = fitted.predict(samples + jitter)
        for j, value in enumerate(values):
            prediction, report, status = bounded_result(value, fitted.minimum, fitted.maximum, loq,
                                                       projection.boundary[j])
            # Finite censor bounds let downstream MC handle omitted endpoint clusters honestly.
            bound = fitted.maximum if status == 'above_range' else max(loq, fitted.minimum) if status == 'below_loq' else np.nan
            draws.append(dict(draw=successful, attempt=attempts, sample_id=ids[j],
                              concentration=prediction, status=status, report=report, censor_bound=bound,
                              s=projection.s[j], d=projection.d[j],
                              calibration_min=fitted.minimum, calibration_max=fitted.maximum, model=model_kind))
    distribution = pd.DataFrame(draws)
    summaries = []
    tail = (1-confidence) / 2
    for sample_id, group in distribution.groupby('sample_id', sort=False):
        # Never compute a misleading finite-only percentile after dropping censored draws.
        lower_values = group.concentration.to_numpy().copy()
        upper_values = lower_values.copy()
        lower = group.status.eq('below_loq').to_numpy()
        upper = group.status.eq('above_range').to_numpy()
        unknown = group.status.eq('unavailable').to_numpy()
        lower_values[lower | unknown] = -np.inf
        upper_values[lower] = group.loc[lower, 'censor_bound']
        lower_values[upper] = group.loc[upper, 'censor_bound']
        upper_values[upper | unknown] = np.inf
        # Order-statistic quantiles avoid interpolation between infinities.
        low = float(np.quantile(lower_values, tail, method='inverted_cdf'))
        high = float(np.quantile(upper_values, 1-tail, method='inverted_cdf'))
        summaries.append(dict(sample_id=sample_id, pi_lower=low if np.isfinite(low) else np.nan,
                              pi_upper=high if np.isfinite(high) else np.nan,
                              pi_lower_report=f'{low:.8g}' if np.isfinite(low) else '< LOQ',
                              pi_upper_report=f'{high:.8g}' if np.isfinite(high) else '> 상한',
                              pi_lower_censored=not np.isfinite(low), pi_upper_censored=not np.isfinite(high),
                              below_loq_fraction=float(lower.mean()), above_range_fraction=float(upper.mean()),
                              unavailable_fraction=float(unknown.mean()), finite_draws=int(np.isfinite(group.concentration).sum()),
                              bootstrap_draws=n_resamples, confidence=confidence))
    return pd.DataFrame(summaries), distribution, pd.DataFrame(audit)
