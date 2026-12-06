"""Read existing joint concentration bootstrap draws without fitting a model."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import InputError
from .reporting import read_table, require_columns


def finite_numbers(values, label):
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError(label + ': numeric values required') from exc
    if not np.isfinite(array).all():
        raise InputError(label + ': finite values required')
    return array


class CalibrationDistribution:
    """A draw ID is a shared calibration refit, not an independent sample index."""

    def __init__(self, directory):
        directory = Path(directory)
        self.paths = {name: directory/name for name in ('concentrations.csv', 'samples.used.csv',
            'bootstrap_distribution.csv', 'bootstrap_resamples.csv', 'provenance.json')}
        self.results = read_table(self.paths['concentrations.csv'])
        self.samples = read_table(self.paths['samples.used.csv'])
        self.distribution = read_table(self.paths['bootstrap_distribution.csv'])
        audit = read_table(self.paths['bootstrap_resamples.csv'])
        self.provenance = json.loads(self.paths['provenance.json'].read_text(encoding='utf-8'))
        if 'primary_model' in self.provenance:
            model = self.provenance['primary_model']
            if ('calibration_model' not in self.results or 'model' not in self.distribution or
                    not self.results.calibration_model.eq(model).all() or not self.distribution.model.eq(model).all()):
                raise InputError('Primary model and exported concentration distribution disagree')
        require_columns(self.results, ['sample_id', 'status', 'x_basis', 'concentration_unit',
                                      'calibration_min', 'calibration_max', 'loq'], 'Calibration results')
        require_columns(self.samples, ['sample_id', 'dataset', 'synthetic'], 'Calibration sample metadata')
        require_columns(self.distribution, ['sample_id', 'draw', 'attempt', 'status', 'x_basis',
            'concentration_unit', 'calibration_min', 'calibration_max'], 'Bootstrap distribution')
        if 'concentration' not in self.results or not {'concentration', 'censor_bound'}.issubset(self.distribution):
            raise InputError('Bootstrap requires concentration and explicit censor_bound columns')
        if any('true_concentration' in table for table in (self.results, self.samples, self.distribution, audit)):
            raise InputError('Blind truth must remain in a separate correspondence file')
        if self.results.sample_id.duplicated().any() or self.samples.sample_id.duplicated().any():
            raise InputError('Calibration sample IDs must be unique')
        ids = set(self.results.sample_id)
        if ids != set(self.samples.sample_id) or ids != set(self.distribution.sample_id):
            raise InputError('Calibration result/sample/distribution IDs differ')
        if self.results.x_basis.nunique() != 1 or self.results.concentration_unit.nunique() != 1:
            raise InputError('Use one concentration axis and unit')
        self.basis, self.unit = self.results.x_basis.iloc[0], self.results.concentration_unit.iloc[0]
        if self.basis not in ('nominal', 'hplc') or not self.distribution.x_basis.eq(self.basis).all() or not self.distribution.concentration_unit.eq(self.unit).all():
            raise InputError('Bootstrap concentration axis/unit mismatch')
        for key in ('draw', 'attempt'):
            values = finite_numbers(self.distribution[key], 'Bootstrap ' + key)
            if np.any(values < 1) or np.any(values != np.floor(values)):
                raise InputError('Bootstrap draw/attempt IDs must be positive integers')
            self.distribution[key] = values.astype(np.int64)
        if self.distribution.duplicated(['sample_id', 'draw']).any():
            raise InputError('Duplicate sample/draw in bootstrap distribution')
        require_columns(audit, ['attempt', 'status'], 'Bootstrap audit')
        fitted = audit[audit.status.eq('available')].copy()
        require_columns(fitted, ['draw', 'attempt'], 'Successful bootstrap audit')
        audit_ids = finite_numbers(fitted[['draw', 'attempt']], 'Bootstrap audit IDs')
        if np.any(audit_ids < 1) or np.any(audit_ids != np.floor(audit_ids)):
            raise InputError('Bootstrap audit IDs must be positive integers')
        fitted[['draw', 'attempt']] = audit_ids.astype(np.int64)
        if fitted.draw.duplicated().any() or fitted.attempt.duplicated().any() or len(fitted) < 1000:
            raise InputError('At least 1000 distinct successful bootstrap draws required')
        self.draw_ids = np.sort(fitted.draw.to_numpy(dtype=np.int64))
        if int(self.provenance.get('prediction_interval', {}).get('successful_refits', -1)) != len(fitted):
            raise InputError('Bootstrap audit and provenance refit counts disagree')
        attempts = fitted.set_index('draw').attempt
        if not self.distribution.attempt.eq(self.distribution.draw.map(attempts)).all():
            raise InputError('Bootstrap draw/attempt does not match the refit audit')
        for _, group in self.distribution.groupby('sample_id'):
            if not np.array_equal(np.sort(group.draw.to_numpy()), self.draw_ids):
                raise InputError('Every sample must retain the same complete joint draw IDs')
        for key in ('calibration_min', 'calibration_max'):
            self.distribution[key] = finite_numbers(self.distribution[key], 'Bootstrap bounds')
            if self.distribution.groupby('draw')[key].nunique().gt(1).any():
                raise InputError('A shared draw must use the same calibration range')
        self._validate_values()

    def _validate_values(self):
        allowed = {'quantified', 'below_loq', 'above_range', 'unavailable'}
        if not set(self.results.status).issubset(allowed) or not set(self.distribution.status).issubset(allowed):
            raise InputError('Unknown concentration status')
        limits = self.results.set_index('sample_id')
        for table in (self.results, self.distribution):
            minimum, maximum = [finite_numbers(table[key], 'Calibration bounds') for key in ('calibration_min', 'calibration_max')]
            if np.any(minimum < 0) or np.any(maximum <= minimum):
                raise InputError('Invalid calibration range')
            loq = finite_numbers(table.sample_id.map(limits.loq), 'LOQ')
            if np.any(loq < 0):
                raise InputError('LOQ must be nonnegative')
            exact = table.status.eq('quantified').to_numpy()
            values = finite_numbers(table.loc[exact, 'concentration'], 'Quantified concentration')
            if np.any(values < np.maximum(minimum, loq)[exact]) or np.any(values > maximum[exact]):
                raise InputError('Quantified concentration lies outside calibration/LOQ')
            missing = table.loc[~exact, 'concentration']
            if not (missing.isna() | missing.astype(str).eq('')).all():
                raise InputError('Censored concentrations must not contain substituted numbers')
        for state in ('below_loq', 'above_range'):
            rows = self.distribution[self.distribution.status.eq(state)]
            bound = finite_numbers(rows.censor_bound, 'Censor bounds')
            expected = (np.maximum(rows.calibration_min.to_numpy(float), rows.sample_id.map(limits.loq).to_numpy(float))
                        if state == 'below_loq' else rows.calibration_max.to_numpy(float))
            if not np.allclose(bound, expected, rtol=1e-10, atol=1e-12):
                raise InputError('Censor bounds disagree with the draw range/LOQ')

    def export_distribution(self, sample_id):
        """Return ALL original draws, including censoring, bounds and joint IDs."""
        rows = self.distribution[self.distribution.sample_id.eq(str(sample_id))]
        if rows.empty:
            raise InputError('No bootstrap distribution for sample: ' + str(sample_id))
        return rows.sort_values('draw').reset_index(drop=True).copy()


def concentration_intervals(distribution):
    """Extended-real intervals; censor bounds are never used as point estimates."""
    lower = np.full(len(distribution), -np.inf)
    upper = np.full(len(distribution), np.inf)
    exact = distribution.status.eq('quantified').to_numpy()
    lower[exact] = upper[exact] = finite_numbers(distribution.loc[exact, 'concentration'], 'Concentration')
    below, above = [distribution.status.eq(state).to_numpy() for state in ('below_loq', 'above_range')]
    upper[below] = finite_numbers(distribution.loc[below, 'censor_bound'], 'Censor bounds')
    lower[above] = finite_numbers(distribution.loc[above, 'censor_bound'], 'Censor bounds')
    return lower, upper
