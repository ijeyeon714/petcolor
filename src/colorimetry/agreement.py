"""Independent paired method comparisons and molar H+ equivalents.

Differences are y-x; Deming lambda is Var(error_y)/Var(error_x).
Confidence intervals are confidence intervals of parameters, not prediction limits.
See config/agreement_input.md for assumptions and references.
"""
import math

import numpy as np
import pandas as pd
from scipy import stats

from .config import InputError


def _probability(value, name):
    if not np.isfinite(value) or not 0 < value < 1:
        raise InputError(f'{name} must be strictly between 0 and 1')
    return float(value)


def _pairs(x, y, minimum=3):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or len(x) < minimum:
        raise InputError(f'At least {minimum} independent paired observations are required')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise InputError('Complete finite paired observations are required; no implicit omission')
    return x, y


def bland_altman(x, y, confidence=.95, loa_coverage=.95):
    """Normal-theory LoA, t bias CI, delta-method LoA CIs and proportional bias.

    The LoA SE is s*sqrt(1/n + z^2/(2*(n-1))); approximate even under normality.
    OLS of differences on pair means tests proportional bias (not equivalence).
    """
    x, y = _pairs(x, y)
    confidence = _probability(confidence, 'confidence')
    loa_coverage = _probability(loa_coverage, 'loa_coverage')
    n = len(x)
    d, means = y-x, (x+y)/2
    bias, sd = float(d.mean()), float(d.std(ddof=1))
    t = stats.t.ppf((1+confidence)/2, n-1)
    z = stats.norm.ppf((1+loa_coverage)/2)
    lo, hi = bias-z*sd, bias+z*sd
    bias_margin = t*sd/math.sqrt(n)
    loa_margin = t*sd*math.sqrt(1/n+z*z/(2*(n-1)))
    result = dict(n=n, bias=bias, sd_difference=sd, loa_low=lo, loa_high=hi,
                  bias_ci_low=bias-bias_margin, bias_ci_high=bias+bias_margin,
                  loa_low_ci_low=lo-loa_margin, loa_low_ci_high=lo+loa_margin,
                  loa_high_ci_low=hi-loa_margin, loa_high_ci_high=hi+loa_margin,
                  confidence=confidence, loa_coverage=loa_coverage,
                  ci_method='normal LoA; t bias; delta-method approximate LoA CI',
                  proportional_status='unavailable: constant pair means')
    if np.ptp(means) > 0:
        if sd == 0:
            result.update(proportional_status='available', proportional_slope=0.,
                          proportional_intercept=bias, proportional_p=1.,
                          proportional_slope_ci_low=0., proportional_slope_ci_high=0.)
        else:
            fit = stats.linregress(means, d)
            margin = stats.t.ppf((1+confidence)/2, n-2)*fit.stderr
            result.update(proportional_status='available', proportional_slope=float(fit.slope),
                          proportional_intercept=float(fit.intercept), proportional_p=float(fit.pvalue),
                          proportional_slope_ci_low=float(fit.slope-margin),
                          proportional_slope_ci_high=float(fit.slope+margin))
    return result


def deming(x, y, variance_ratio=1.):
    """Unweighted Deming point estimate with lambda=error variance y / variance x."""
    x, y = _pairs(x, y, 2)
    if not np.isfinite(variance_ratio) or variance_ratio <= 0:
        raise InputError('Deming variance_ratio must be positive and finite')
    xc, yc = x-x.mean(), y-y.mean()
    xx, yy, xy = float(xc@xc), float(yc@yc), float(xc@yc)
    if xx == 0:
        raise InputError('Deming: no variation in x / vertical line')
    delta = yy-variance_ratio*xx
    if xy == 0:
        if delta >= 0:
            raise InputError('Deming: vertical or unidentified orientation')
        slope = 0.
    else:
        disc = math.hypot(delta, 2*math.sqrt(variance_ratio)*xy)
        slope = ((delta+disc)/(2*xy) if delta >= 0
                 else 2*variance_ratio*xy/(disc-delta))
    intercept = float(y.mean()-slope*x.mean())
    if not np.isfinite([intercept, slope]).all():
        raise InputError('Deming: coefficient overflow')
    return dict(intercept=intercept, slope=slope, variance_ratio=float(variance_ratio))


def passing_bablok(x, y, max_pairwise_slopes=500000):
    """Classic positive-association Passing-Bablok, original tangent median.

    Excludes identical pairs and slopes exactly -1; includes vertical slopes as
    +infinity. The median rank is shifted by the number of slopes below -1.
    A negative-association design is outside this method's declared domain.
    """
    x, y = _pairs(x, y, 2)
    if (isinstance(max_pairwise_slopes, bool) or not np.isfinite(max_pairwise_slopes)
            or int(max_pairwise_slopes) != max_pairwise_slopes or max_pairwise_slopes < 1):
        raise InputError('max_pairwise_slopes must be a positive integer')
    if len(x)*(len(x)-1)//2 > max_pairwise_slopes:
        raise InputError('Passing-Bablok pair count exceeds configured exact-computation limit')
    if stats.kendalltau(x, y).statistic < 0:
        raise InputError('Passing-Bablok requires positive association; negative association is ineligible')
    i, j = np.triu_indices(len(x), 1)
    dx, dy = x[j]-x[i], y[j]-y[i]
    keep = (dx != 0) | (dy != 0)
    dx, dy = dx[keep], dy[keep]
    slopes = np.full(len(dx), np.inf)
    np.divide(dy, dx, out=slopes, where=dx != 0)
    slopes = np.sort(slopes[slopes != -1.])
    count = len(slopes)
    if count == 0:
        raise InputError('Passing-Bablok: no eligible pair slopes')
    shift = int(np.count_nonzero(slopes < -1))
    low, high = (count-1)//2+shift, count//2+shift
    if high >= count:
        raise InputError('Passing-Bablok: median rank outside positive-association domain')
    slope = float((slopes[low]+slopes[high])/2)
    if not np.isfinite(slope):
        raise InputError('Passing-Bablok: vertical line')
    return dict(intercept=float(np.median(y-slope*x)), slope=slope,
                eligible_pair_slopes=count, rank_shift=shift, median_method='tangent')


def icc_2_1(ratings, confidence=.95):
    """Two-way random single-rating absolute ICC, with McGraw-Wong F CI.

    Complete balanced subjects (rows) x raters/methods (columns), no imputation.
    Negative estimates are retained. A constant matrix has undefined reliability.
    """
    confidence = _probability(confidence, 'confidence')
    a = np.asarray(ratings, dtype=float)
    if a.ndim != 2 or min(a.shape) < 2 or not np.isfinite(a).all():
        raise InputError('ICC requires complete finite subjects x raters, each dimension >=2')
    n, k = a.shape
    row, column, grand = a.mean(axis=1), a.mean(axis=0), a.mean()
    msr = float(k*np.sum((row-grand)**2)/(n-1))
    msc = float(n*np.sum((column-grand)**2)/(k-1))
    mse = float(np.sum((a-row[:, None]-column[None, :]+grand)**2)/((n-1)*(k-1)))
    denominator = msr+(k-1)*mse+k*(msc-mse)/n
    if denominator <= 0:
        raise InputError('ICC undefined: no identifiable total variance')
    icc = (msr-mse)/denominator
    result = dict(n=n, k=k, icc=icc, ms_subject=msr, ms_rater=msc, ms_error=mse,
                  confidence=confidence, ci_method='McGraw-Wong approximate F, two-sided',
                  ci_status='available')
    # Algebraic scaling avoids division by MSE and preserves the zero-residual limit.
    b = n*(1+(k-1)*icc)-k*icc
    aa = k*icc*msc+b*mse
    vden = (n-1)*k*k*icc*icc*msc*msc+b*b*mse*mse
    if vden == 0:
        if mse == 0 and msc == 0 and msr > 0:
            return dict(result, ci_low=1., ci_high=1., ci_df=np.inf)
        return dict(result, ci_low=-np.inf, ci_high=np.inf, ci_df=np.nan,
                    ci_status='unbounded: unidentified F degrees of freedom')
    v = (k-1)*(n-1)*aa*aa/vden
    if v <= 0 or not np.isfinite(v):
        return dict(result, ci_low=-np.inf, ci_high=np.inf, ci_df=v,
                    ci_status='unbounded: unidentified F degrees of freedom')
    fu = stats.f.ppf((1+confidence)/2, n-1, v)
    fl = stats.f.ppf((1+confidence)/2, v, n-1)
    common = k*msc+(k*n-k-n)*mse
    dl, du = fu*common+n*msr, common+n*fl*msr
    low, high = n*(msr-fu*mse)/dl if dl > 0 else -np.inf, n*(fl*msr-mse)/du if du > 0 else np.inf
    if not np.isfinite([low, high]).all() or low > high:
        low, high = -np.inf, np.inf
        result['ci_status'] = 'unbounded: non-identifiable confidence limits'
    return dict(result, ci_low=float(low), ci_high=float(high), ci_df=float(v))


def _conservative_interval(values, confidence):
    """Order-statistic percentile CI; a failed draw contributes [-inf,+inf]."""
    values = np.asarray(values, dtype=float)
    alpha = (1-confidence)/2
    lower = np.sort(np.where(np.isfinite(values), values, -np.inf))
    upper = np.sort(np.where(np.isfinite(values), values, np.inf))
    return float(lower[math.floor(alpha*(len(values)-1))]), float(upper[math.ceil((1-alpha)*(len(values)-1))])


def compare_methods(x, y, *, confidence=.95, loa_coverage=.95, variance_ratio=1.,
                    n_bootstrap=2000, seed=919, max_pairwise_slopes=500000):
    """Paired, independent-subject resampling; retain every attempted bootstrap.

    Degenerate draws are NOT replaced or silently conditioned away. Their
    coefficients contribute unbounded intervals. Returns statistics, draw audit.
    """
    x, y = _pairs(x, y)
    _probability(confidence, 'confidence')
    if (isinstance(n_bootstrap, bool) or not np.isfinite(n_bootstrap)
            or int(n_bootstrap) != n_bootstrap or n_bootstrap < 1000):
        raise InputError('At least 1000 paired bootstrap draws are required')
    if isinstance(seed, bool) or not np.isfinite(seed) or int(seed) != seed or seed < 0:
        raise InputError('Bootstrap seed must be a nonnegative integer')
    if not np.isfinite(variance_ratio) or variance_ratio <= 0:
        raise InputError('Deming variance_ratio must be positive and finite')
    if (isinstance(max_pairwise_slopes, bool) or not np.isfinite(max_pairwise_slopes)
            or int(max_pairwise_slopes) != max_pairwise_slopes
            or max_pairwise_slopes < len(x)*(len(x)-1)//2):
        raise InputError('Passing-Bablok pair count exceeds configured exact-computation limit')
    methods = {'deming': lambda a, b: deming(a, b, variance_ratio),
               'passing_bablok': lambda a, b: passing_bablok(a, b, max_pairwise_slopes)}
    result = dict(bland_altman=bland_altman(x, y, confidence, loa_coverage))
    try:
        result['icc_2_1'] = dict(icc_2_1(np.column_stack([x, y]), confidence), status='available')
    except InputError as exc:
        result['icc_2_1'] = dict(status='unavailable', reason=str(exc))
    for name, method in methods.items():
        try:
            result[name] = dict(method(x, y), status='available')
        except InputError as exc:
            result[name] = dict(status='unavailable', reason=str(exc))
    rng = np.random.default_rng(int(seed))
    records = []
    for draw in range(1, int(n_bootstrap)+1):
        indices = rng.integers(0, len(x), len(x))
        record = dict(draw=draw, indices=' '.join(map(str, indices)))
        for name, method in methods.items():
            try:
                fitted = method(x[indices], y[indices])
                record.update({f'{name}_{key}': fitted[key] for key in ('intercept', 'slope')})
                record[f'{name}_status'] = 'available'
            except InputError as exc:
                record.update({f'{name}_{key}': np.nan for key in ('intercept', 'slope')})
                record[f'{name}_status'] = str(exc)
        records.append(record)
    draws = pd.DataFrame(records)
    for name in methods:
        result[name].update(confidence=confidence, ci_method='paired bootstrap percentile, conservative order statistics',
                            n_bootstrap=int(n_bootstrap), seed=int(seed),
                            failed_draws=int(draws[f'{name}_slope'].isna().sum()))
        for key in ('intercept', 'slope'):
            lo, hi = _conservative_interval(draws[f'{name}_{key}'], confidence)
            result[name].update({f'{key}_ci_low': lo, f'{key}_ci_high': hi})
        if result[name]['status'] == 'unavailable':
            for key in ('intercept', 'slope'):
                result[name].update({f'{key}_ci_low': -np.inf, f'{key}_ci_high': np.inf})
        result[name]['ci_status'] = ('unbounded' if any(not np.isfinite(result[name][f'{key}_ci_{side}'])
             for key in ('intercept', 'slope') for side in ('low', 'high')) else 'available')
    return result, draws


def repeatability(table):
    """One-way random session ANOVA per method/concentration/unit.

    CV_R here is within-laboratory between-session reproducibility, not a claim
    about interlaboratory reproducibility. Supports unequal session sizes.
    """
    keys = ['method_id', 'concentration_id', 'unit']
    required = keys+['session_id', 'replicate_id', 'value']
    if table.empty or not set(required).issubset(table):
        raise InputError('Repeatability requires '+', '.join(required))
    if table[required].isna().any().any() or table[required].astype(str).apply(lambda c:c.str.strip().eq('')).any().any():
        raise InputError('Repeatability has missing values')
    if table.duplicated(keys+['session_id', 'replicate_id']).any():
        raise InputError('Repeatability duplicate replicate identity')
    if not np.isfinite(pd.to_numeric(table.value, errors='coerce')).all():
        raise InputError('Repeatability requires finite values')
    rows = []
    for key, group in table.groupby(keys, sort=True):
        sessions = [s.value.to_numpy(dtype=float) for _, s in group.groupby('session_id')]
        if len(sessions) < 2 or any(len(s) < 2 for s in sessions):
            raise InputError('CV_r/CV_R require at least two sessions, each with >=2 independent replicates')
        n, j, mean = len(group), len(sessions), float(group.value.astype(float).mean())
        msw = sum(float(np.sum((s-s.mean())**2)) for s in sessions)/(n-j)
        msb = sum(len(s)*(s.mean()-mean)**2 for s in sessions)/(j-1)
        n0 = (n-sum(len(s)**2 for s in sessions)/n)/(j-1)
        raw = (msb-msw)/n0
        sr, sR = math.sqrt(msw), math.sqrt(msw+max(0., raw))
        rows.append(dict(zip(keys, key)) | dict(n=n, sessions=j, mean=mean, ms_within=msw,
            ms_between=msb, effective_replicates=n0, session_variance_raw=raw,
            session_variance=max(0., raw), sd_r=sr, sd_R=sR,
            cv_r_pct=100*sr/mean if mean > 0 else np.nan,
            cv_R_pct=100*sR/mean if mean > 0 else np.nan,
            flags=';'.join(filter(None, ['negative_variance_component_set_to_zero' if raw < 0 else '',
                                        'nonpositive_mean_cv_undefined' if mean <= 0 else '']))))
    return pd.DataFrame(rows)


def hplus_equivalent(tpa, mhet, bhet):
    """Molar concentrations in a common unit: 2*TPA + MHET + 0*BHET.

    This is a stoichiometric acid equivalent, never a free [H+] or pH prediction.
    All three species must be supplied explicitly, including measured zero BHET.
    """
    try:
        arrays = np.broadcast_arrays(*[np.asarray(v, dtype=float) for v in (tpa, mhet, bhet)])
    except ValueError as exc:
        raise InputError('Species concentrations must have compatible shapes') from exc
    if any(not np.isfinite(v).all() or (v < 0).any() for v in arrays):
        raise InputError('Species concentrations must be nonnegative and finite in a common molar unit')
    value = 2*arrays[0]+arrays[1]  # BHET is validated even though its coefficient is zero.
    if not np.isfinite(value).all():
        raise InputError('H+ equivalent overflow')
    return value.item() if value.ndim == 0 else value


def tpa_equivalent(tpa, mhet, bhet, h_per_tpa=2.):
    if not np.isfinite(h_per_tpa) or h_per_tpa <= 0:
        raise InputError('h_per_tpa must be positive and finite')
    with np.errstate(over='ignore',invalid='ignore'):
        value = np.asarray(hplus_equivalent(tpa, mhet, bhet))/h_per_tpa
    if not np.isfinite(value).all():
        raise InputError('TPA equivalent overflow')
    return value.item() if value.ndim==0 else value
