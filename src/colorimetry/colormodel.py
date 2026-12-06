"""Neutral-preserving weighted linear camera RGB to XYZ(D50)."""

from dataclasses import dataclass

import colour
import numpy as np
from numpy.typing import NDArray

from .config import InputError


class ModelFitError(InputError):
    """Stable frame rejection code with the underlying fitting diagnostic."""
    def __init__(self, model, detail):
        self.model = model
        self.detail = str(detail)
        super().__init__(f'{model}_FIT_FAILED: {self.detail}')


def validate_model_stage(options, dataset=None, *, measurement=False):
    if options['model'] == 'auto' and (measurement or str(dataset).lower() != 'colorimetric-cc'):
        raise InputError('AUTO_MODEL_REQUIRES_COLORIMETRIC_CC: measurement requires a fixed color model')


def empty_model_audit():
    return dict(m2_status='NOT_ATTEMPTED', m2_matrix=None, m2_cv_de00=None,
                m3_status='NOT_ATTEMPTED', m3_matrix=None, m3_cv_de00=None,
                color_model=None, color_matrix=None, model_fit_error='')


def fit_failure_audit(exc):
    if isinstance(exc, ModelFitError):
        return dict(m2_status='FIT_FAILED' if exc.model == 'M2' else 'NOT_ATTEMPTED',
                    m3_status='FIT_FAILED' if exc.model == 'M3' else 'NOT_ATTEMPTED',
                    model_fit_error=exc.detail)
    return {}


def white_xyz() -> NDArray[np.float64]:
    """Read the standard white point from the versioned colour library."""
    return colour.xy_to_XYZ(colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D50"])


@dataclass(frozen=True)
class ColorModel:
    """A row-vector RGB to XYZ matrix and held-out patch errors."""

    matrix: NDArray[np.float64]
    cv_de00: NDArray[np.float64]
    name: str = "M1"

    def predict(self, rgb):
        return features(rgb, self.name) @ self.matrix


def fit_matrix(rgb: NDArray[np.float64], xyz: NDArray[np.float64],
               weights: NDArray[np.float64]) -> NDArray[np.float64]:
    """Solve WLS with the exact M1 neutral-preservation constraint."""
    white = white_xyz()
    reduced = rgb[:, :2] - rgb[:, 2, None]
    target = xyz - rgb[:, 2, None]*white
    if np.linalg.matrix_rank(reduced) != 2:
        raise InputError("색상표의 유효 색 차원이 부족하여 M1을 적합할 수 없습니다.")
    scale = np.sqrt(weights)[:, None]
    rows, *_ = np.linalg.lstsq(reduced*scale, target*scale, rcond=None)
    return np.vstack([rows, white-rows.sum(axis=0)])


def fit_m1(rgb: NDArray[np.float64], xyz: NDArray[np.float64],
           weights: NDArray[np.float64]) -> ColorModel:
    """Fit M1 and compute leave-one-patch-out CIEDE2000 errors."""
    errors = []
    illuminant = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D50"]
    for held in range(len(rgb)):
        keep = np.arange(len(rgb)) != held
        matrix = fit_matrix(rgb[keep], xyz[keep], weights[keep])
        predicted = rgb[held] @ matrix
        errors.append(float(colour.delta_E(colour.XYZ_to_Lab(predicted, illuminant),
                                           colour.XYZ_to_Lab(xyz[held], illuminant),
                                           method="CIE 2000")))
    return ColorModel(fit_matrix(rgb, xyz, weights), np.asarray(errors))


def xyz_to_uv(xyz: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert representative XYZ to CIE 1976 chromaticity once."""
    xyz = np.asarray(xyz)
    denominator = xyz[..., 0]+15*xyz[..., 1]+3*xyz[..., 2]
    if not np.isfinite(xyz).all() or np.any(xyz < 0) or np.any(denominator <= 0):
        raise InputError("음수/비유한 XYZ 또는 0 색도 분모는 보고할 수 없습니다.")
    return np.stack([4*xyz[..., 0]/denominator, 9*xyz[..., 1]/denominator], axis=-1)


def features(rgb, name):
    """Zero is valid (sqrt(0)=0); negative/nonfinite RGB is never clipped."""
    rgb = np.asarray(rgb, dtype=float)
    if rgb.ndim == 0 or rgb.shape[-1] != 3 or not np.isfinite(rgb).all():
        raise InputError('RGB must be finite triples')
    if name == 'M1':
        return rgb
    if name not in ('M2', 'M3'):
        raise InputError('Unsupported color model')
    if np.any(rgb < 0):
        raise InputError(f'{name}_NEGATIVE_RGB: root-polynomial requires nonnegative linear RGB')
    if name == 'M3':
        return colour.characterisation.polynomial_expansion_Finlayson2015(rgb, degree=3, root_polynomial_expansion=True)
    r,g,b = np.moveaxis(rgb, -1, 0)
    return np.concatenate([rgb, np.stack([np.sqrt(r*g),np.sqrt(g*b),np.sqrt(r*b)], -1)], -1)


def de00(a, b):
    white = colour.CCS_ILLUMINANTS['CIE 1931 2 Degree Standard Observer']['D50']
    return colour.delta_E(colour.XYZ_to_Lab(a, white), colour.XYZ_to_Lab(b, white), method='CIE 2000')


def patch_weights(reference, options):
    weights = np.where(reference.neutral, options['neutral'], options['color']).astype(float)
    ids = options.get('indicator_patch_ids', [])
    if not set(ids).issubset(set(reference.patch_id)):
        raise InputError('Unknown indicator patch ID')
    weights[reference.patch_id.isin(ids)] *= options.get('indicator', 1.0)
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise InputError('Patch weights must be finite and positive')
    return weights


def fit_model(rgb, xyz, weights, name='M1', nonlinear=False):
    """WLS and optional delta-E optimization, repeated within every LOPO fold."""
    from scipy.optimize import least_squares
    rgb, xyz, weights = [np.asarray(v, float) for v in (rgb, xyz, weights)]
    if rgb.ndim != 2 or xyz.shape != rgb.shape or weights.shape != (len(rgb),):
        raise InputError('Invalid calibration shapes')
    if not np.isfinite(xyz).all() or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise InputError('Invalid reference or weights')
    if name == 'M3' and len(rgb) != 140:
        raise InputError('M3 requires the 140-patch chart; never enable it for 24 patches')
    design = features(rgb, name)
    def solve(x, y, w):
        if name == 'M1':
            matrix = fit_matrix(x,y,w)
        else:
            if np.linalg.matrix_rank(x) < x.shape[1]:
                raise InputError(f'Rank-deficient {name} chart')
            scale = np.sqrt(w)[:,None]
            matrix = np.linalg.lstsq(x*scale,y*scale,rcond=None)[0]
        if nonlinear:
            def unpack(v):
                rows = v.reshape(-1,3)
                return np.vstack([rows,white_xyz()-rows.sum(0)]) if name == 'M1' else rows
            start = matrix[:2] if name == 'M1' else matrix
            result = least_squares(lambda v: np.sqrt(w)*de00(x@unpack(v),y), start.ravel(), max_nfev=2000)
            if not result.success:
                raise InputError('Delta-E optimization failed')
            matrix = unpack(result.x)
        return matrix
    errors = []
    for held in range(len(rgb)):
        keep = np.arange(len(rgb)) != held
        matrix = solve(design[keep],xyz[keep],weights[keep])
        errors.append(float(de00(design[held]@matrix,xyz[held])))
    return ColorModel(solve(design,xyz,weights),np.asarray(errors),name)


def select_model(rgb, reference, options, *, dataset=None):
    validate_model_stage(options,dataset)
    weights = patch_weights(reference,options['weights'])
    xyz = reference[['X','Y','Z']].to_numpy()
    models = {}
    names = ['M1', 'M2'] + (['M3'] if len(reference) == 140 or options['model'] == 'M3' else [])
    for name in names:
        try:
            models[name] = fit_model(rgb,xyz,weights,name,options.get('nonlinear_de00',False))
        except (ValueError, np.linalg.LinAlgError) as exc:
            if options['model'] == name:
                raise ModelFitError(name,exc) from exc
            models[name] = None
    selected = options['model']
    if selected == 'auto':
        if all(model is None for model in models.values()):
            raise ModelFitError('M2','No usable M1/M2 candidate')
        best = min(model.cv_de00.mean() for model in models.values() if model is not None)
        selected = next(name for name in names if models[name] is not None and
                        models[name].cv_de00.mean() <= best+options.get('simplicity_margin_dE00', .3))
    return models[selected], models


def model_audit(model, candidates, rgb, baseline):
    drift = de00(model.predict(rgb),baseline.predict(rgb)) if baseline is not None else None
    return dict(color_model=model.name,color_matrix=model.matrix.tolist(),
                m1_matrix=candidates['M1'].matrix.tolist() if candidates['M1'] else None, m2_matrix=candidates['M2'].matrix.tolist() if candidates['M2'] else None,
                m2_status='available' if candidates['M2'] else 'FIT_FAILED',
                m3_status='available' if candidates.get('M3') else 'NOT_ENABLED_OR_FIT_FAILED',
                m3_matrix=candidates['M3'].matrix.tolist() if candidates.get('M3') else None,
                m3_cv_de00=float(candidates['M3'].cv_de00.mean()) if candidates.get('M3') else None,
                session_start_patch_de00=drift.tolist() if drift is not None else None,
                m1_cv_de00=float(candidates['M1'].cv_de00.mean()) if candidates['M1'] else None,m2_cv_de00=float(candidates['M2'].cv_de00.mean()) if candidates['M2'] else None,
                session_start_de00_mean=float(np.mean(drift)) if drift is not None else None,
                session_start_de00_max=float(np.max(drift)) if drift is not None else None)
