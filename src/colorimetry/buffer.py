"""Paired-pH phosphate -> TAPS offset, constant or first order only."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import InputError


@dataclass
class BufferCorrection:
    columns: list[str]
    intercept: np.ndarray
    slope: np.ndarray
    center: float
    minimum: float
    maximum: float
    model: str
    max_constant_residual: float

    def apply(self, table, allow_ph_extrapolation=False):
        result = table.copy()
        result['buffer_correction_applied'] = False
        mask = result.buffer_type.eq('phosphate')
        if not result.buffer_type.isin(['phosphate', 'TAPS']).all():
            raise InputError('Buffer correction requires phosphate or TAPS labels')
        ph = result.loc[mask, 'pH'].to_numpy(float)
        outside = (ph < self.minimum) | (ph > self.maximum)
        if not np.isfinite(ph).all() or (outside.any() and not allow_ph_extrapolation):
            raise InputError('Buffer pH outside overlap range; correction extrapolation forbidden')
        result['buffer_shift_ph_extrapolated'] = False
        result.loc[mask,'buffer_shift_ph_extrapolated'] = outside
        correction = self.intercept + (ph[:, None] - self.center) * self.slope
        result.loc[mask, self.columns] = result.loc[mask, self.columns].to_numpy(float) + correction
        result.loc[mask, 'buffer_correction_applied'] = True
        return result

    def metadata(self):
        return dict(model=self.model, columns=self.columns, intercept=self.intercept.tolist(),
                    slope=self.slope.tolist(), center_pH=self.center,
                    pH_range=[self.minimum, self.maximum],
                    max_constant_residual=self.max_constant_residual, direction='TAPS - phosphate')


def fit_buffer_correction(table, columns, constant_tolerance):
    required = {'pH', 'buffer_type', 'replicate_id', *columns}
    if not required.issubset(table.columns) or table.empty:
        raise InputError('Incomplete buffer overlap CSV')
    if 'qc_status' in table and table.qc_status.isin(['reject','rejected','fail']).any():
        raise InputError('Rejected overlap wells cannot enter buffer correction')
    if not np.isfinite(constant_tolerance) or constant_tolerance < 0:
        raise InputError('Specify a nonnegative buffer constant_tolerance in feature units')
    if table[['pH', 'buffer_type', 'replicate_id']].isna().any().any():
        raise InputError('Missing buffer overlap identifiers')
    if not np.isfinite(table[['pH', *columns]].to_numpy(float)).all():
        raise InputError('Nonfinite buffer overlap measurements')
    if set(table.buffer_type) != {'phosphate', 'TAPS'}:
        raise InputError('Overlap requires phosphate and TAPS')
    levels = np.sort(table.pH.unique())
    if len(levels) != 3 or not np.allclose(levels, [7.4, 7.6, 7.8], rtol=0, atol=1e-8):
        raise InputError('Overlap requires pH 7.4/7.6/7.8')
    sizes = table.groupby(['pH', 'buffer_type']).replicate_id.nunique()
    if len(sizes) != 6 or (sizes != 3).any() or len(table) != 18:
        raise InputError('Overlap requires three distinct replicates per pH/buffer (18 rows)')
    means = table.groupby(['pH', 'buffer_type'])[columns].mean()
    differences = np.array([means.loc[(ph, 'TAPS')] - means.loc[(ph, 'phosphate')] for ph in levels])
    intercept = differences.mean(0)
    residual = float(np.max(np.linalg.norm(differences - intercept, axis=1)))
    center = float(levels.mean())
    model = 'constant' if residual <= constant_tolerance else 'linear'
    slope = (np.zeros(len(columns)) if model == 'constant' else
             np.linalg.lstsq((levels - center)[:, None], differences - intercept, rcond=None)[0][0])
    return BufferCorrection(columns, intercept, slope, center, float(levels[0]), float(levels[-1]), model, residual)
