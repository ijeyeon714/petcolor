"""Bounded spline trajectory, arc-length inversion and directional detection limits."""
from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import BSpline, PchipInterpolator, splrep

from .config import InputError


def numeric(values, ndim=None):
    try:
        result = np.asarray(values, dtype=float)
    except (ValueError, TypeError) as exc:
        raise InputError('Expected finite numeric observations') from exc
    if (ndim is not None and result.ndim != ndim) or not np.isfinite(result).all():
        raise InputError('Expected finite numeric observations')
    return result


def calibration_arrays(concentration, points):
    c, x = numeric(concentration, 1), numeric(points, 2)
    if len(c) != len(x) or len(c) < 4 or x.shape[1] < 1 or np.any(c < 0) or len(np.unique(c)) < 4:
        raise InputError('Calibration needs at least four distinct nonnegative CSV concentrations')
    return c, x


@dataclass
class Projection:
    s: np.ndarray
    d: np.ndarray
    t: np.ndarray
    point: np.ndarray
    boundary: np.ndarray  # -1 below, 0 within, +1 above; never concentration extrapolation
    directional_s: np.ndarray


class Trajectory:
    """Cubic smoothing splines ordered by concentration; nonlinear PCHIP s -> c."""

    def __init__(self, concentration, points, smoothing=1.0, grid_size=1025):
        c, x = calibration_arrays(concentration, points)
        if x.shape[1] < 1:
            raise InputError('Trajectory requires at least one feature coordinate')
        if not np.isfinite(smoothing) or smoothing < 0 or grid_size < 257:
            raise InputError('Invalid trajectory smoothing/grid_size')
        levels, inverse, counts = np.unique(c, return_inverse=True, return_counts=True)
        means = np.array([x[inverse == i].mean(0) for i in range(len(levels))])
        self.minimum, self.maximum = float(levels[0]), float(levels[-1])
        self.levels, self.dimension = levels, x.shape[1]
        self.scale = self.maximum - self.minimum
        knots = (levels - self.minimum) / self.scale
        # Replicate noise sets the smoothing residual budget, independently per coordinate.
        variance = np.sum((x - means[inverse]) ** 2, axis=0) / max(len(c) - len(levels), 1)
        self.splines = []
        for j in range(self.dimension):
            budget = smoothing * len(levels) * variance[j]
            if budget <= max(float(np.ptp(means[:, j]))**2, 1e-24)*1e-20:
                budget = 0.  # Exact replicate copies can leave roundoff-scale variance.
            tck, _, status, message = splrep(knots, means[:, j], w=np.sqrt(counts), k=3,
                                           s=budget, full_output=True)
            if status > 0:
                raise InputError('SPLINE_FIT_FAILED: ' + message)
            self.splines.append(BSpline(*tck))
        self.grid_t = np.unique(np.r_[np.linspace(0, 1, grid_size), knots])
        self.grid_x = self.evaluate(self.grid_t)
        speed = np.linalg.norm(self.evaluate(self.grid_t, 1), axis=1)
        arc = cumulative_trapezoid(speed, self.grid_t, initial=0)
        if arc[-1] <= 1e-12 or np.any(np.diff(arc) <= 0):
            raise InputError('UNIDENTIFIABLE_TRAJECTORY: zero arc length')
        self.total_length = float(arc[-1])
        self.arc = PchipInterpolator(self.grid_t, arc, extrapolate=False)
        self.inverse = PchipInterpolator(self.arc(knots), levels, extrapolate=False)
        projected = self.project(means)
        if np.any(np.diff(projected.s) <= self.total_length * 1e-8):
            raise InputError('UNIDENTIFIABLE_TRAJECTORY: concentration order reverses on projection')
        residual = self.project(x)
        # Perpendicular residual components only. Degrees of freedom account for level means.
        tangent = self.evaluate(residual.t, 1)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-24)
        displacement = x - residual.point
        perpendicular = displacement - np.sum(displacement*tangent, axis=1, keepdims=True)*tangent
        self.sigma_perpendicular = float(np.sqrt(np.sum(perpendicular ** 2) /
                                                (max(len(c) - len(levels), 1) * max(self.dimension - 1, 1))))
        self.distance_limit = max(3 * self.sigma_perpendicular, self.total_length * 1e-10)
        self.calibration_projection = residual

    def evaluate(self, t, derivative=0):
        return np.stack([s(t, nu=derivative) for s in self.splines], axis=-1)

    def project(self, points):
        x = numeric(points, 2)
        if x.shape[1] != self.dimension:
            raise InputError('Projection dimension mismatch')
        if not len(x):
            raise InputError('No points to project')
        # Global grid search, followed by bounded Newton refinement on the actual splines.
        # Chunking avoids an N x grid x dimension allocation for large exports.
        nearest = np.concatenate([np.argmin(np.sum((part[:, None] - self.grid_x) ** 2, axis=2), axis=1)
                                  for part in np.array_split(x, max(1, int(np.ceil(len(x) / 256))))])
        t = self.grid_t[nearest].copy()
        lo = self.grid_t[np.maximum(nearest - 2, 0)]
        hi = self.grid_t[np.minimum(nearest + 2, len(self.grid_t) - 1)]
        for _ in range(12):
            delta = self.evaluate(t) - x
            first, second = self.evaluate(t, 1), self.evaluate(t, 2)
            numerator = np.sum(delta * first, axis=1)
            denominator = np.sum(first * first + delta * second, axis=1)
            step = np.divide(numerator, denominator, out=np.zeros_like(t), where=denominator > 1e-24)
            t = np.clip(t - step, lo, hi)
        # Include both endpoints explicitly; small roundoff must not turn them into extrapolation.
        candidates = np.stack([t, lo, hi], axis=1)
        distances = np.sum((self.evaluate(candidates) - x[:, None]) ** 2, axis=2)
        t = candidates[np.arange(len(x)), np.argmin(distances, axis=1)]
        projected = self.evaluate(t)
        d = np.linalg.norm(x - projected, axis=1)
        s = self.arc(t)
        tangent = self.evaluate(t, 1)
        speed = np.linalg.norm(tangent, axis=1)
        component = np.sum((x - projected) * tangent, axis=1) / np.maximum(speed, 1e-24)
        below = (t <= 1e-9) & (component < -self.total_length * 1e-10)
        above = (t >= 1 - 1e-9) & (component > self.total_length * 1e-10)
        boundary = above.astype(int) - below.astype(int)
        # Signed tangent continuation is used ONLY for blank noise at a finite endpoint.
        # It prevents clipping half the blank noise to zero; it never predicts concentration.
        directional_s = s + np.where((t <= 1e-9) | (t >= 1 - 1e-9), component, 0)
        return Projection(s, d, t, projected, boundary, directional_s)

    def predict(self, points):
        projection = self.project(points)
        concentration = np.asarray(self.inverse(projection.s))
        concentration[projection.boundary != 0] = np.nan
        return concentration, projection


def detection_limits(trajectory, points, frame_ids, session_ids):
    """Use only signed along-trajectory blank noise, never Euclidean/perpendicular SD."""
    x = numeric(points, 2)
    if len(x) < 20 or len(frame_ids) != len(x) or len(session_ids) != len(x):
        raise InputError('LOD/LOQ requires at least 20 independent blank observations and frame/session IDs')
    if trajectory.minimum != 0:
        raise InputError('LOD/LOQ requires a zero-concentration calibration anchor')
    projection = trajectory.project(x)
    sigma_s = float(np.std(projection.directional_s, ddof=1))
    slope = float(np.linalg.norm(trajectory.evaluate(0, 1)) / trajectory.scale)
    if slope <= trajectory.total_length / trajectory.scale * 1e-10:
        raise InputError('UNRESOLVED_ZERO_SLOPE: LOD/LOQ cannot be converted')
    frames = set(zip(map(str, session_ids), map(str, frame_ids)))
    sessions = set(map(str, session_ids))
    warnings = []
    if len(frames) == 1:
        warnings.append('BLANK_SINGLE_FRAME')
    if len(sessions) == 1:
        warnings.append('BLANK_SINGLE_SESSION')
    if sigma_s <= trajectory.total_length * 1e-12:
        raise InputError('ZERO_BLANK_NOISE_UNRESOLVED')
    limits = dict(blank_n=len(x), frame_count=len(frames), session_count=len(sessions),
                  sigma_s=sigma_s, near_zero_ds_dc=slope, lod_s=3*sigma_s, loq_s=10*sigma_s,
                  lod=3*sigma_s/slope, loq=10*sigma_s/slope, warnings=warnings,
                  projection='finite spline plus signed endpoint tangent for blank SD only')
    # Historical study/schedule statistic: feature-unit squared, NOT a LOD.
    variance_trace = float(np.var(x, axis=0, ddof=1).sum())
    limits.update(legacy_coordinate_variance_trace=variance_trace,
                  legacy_three_variance=3*variance_trace,
                  legacy_three_vector_sd=3*np.sqrt(variance_trace),
                  legacy_note='diagnostic only; variance has squared coordinate units; not concentration LOD')
    if limits['loq'] > trajectory.maximum:
        limits['warnings'].append('LOQ_ABOVE_CALIBRATION_RANGE')
    return limits, projection


def bounded_result(value, minimum, maximum, loq, boundary=0):
    """Censor without clipping a concentration to a calibration endpoint."""
    if boundary > 0 or (np.isfinite(value) and value > maximum):
        return np.nan, '> 상한', 'above_range'
    if boundary < 0 or (np.isfinite(value) and value < max(minimum, loq)):
        return np.nan, '< LOQ', 'below_loq'
    if not np.isfinite(value):
        return np.nan, '미산출', 'unavailable'
    return float(value), f'{value:.8g}', 'quantified'
