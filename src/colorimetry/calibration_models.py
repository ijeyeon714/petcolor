"""Always reported 4PL baseline, concentration-group CV PLS, and bounded GP."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares, minimize
from scipy.special import expit
from scipy.spatial import ConvexHull, QhullError

from .calibration import Trajectory, calibration_arrays, numeric
from .config import InputError


class FourPL:
    """Monotonic four-parameter response vs concentration; invert within measured range."""

    def __init__(self, concentration, signal):
        c, x = calibration_arrays(concentration, np.asarray(signal)[:, None])
        y = x[:, 0]
        self.minimum, self.maximum = float(c.min()), float(c.max())
        self.scale = float(c.max())
        self.center, self.y_scale = float(y.mean()), float(np.ptp(y))
        if self.y_scale <= 1e-14:
            raise InputError('4PL_UNIDENTIFIABLE: constant channel')
        levels = np.unique(c)
        mean = np.array([y[c == level].mean() for level in levels])
        self.sign = 1 if mean[-1] > mean[0] else -1
        target = (y - self.center) / self.y_scale
        def residual(p):
            return self._response(c, p) - target
        initial = [(mean[0] - self.center) / self.y_scale, np.log(1.5), np.log(.5), 0]
        fit = least_squares(residual, initial,
                            bounds=([-20, -8, -9, np.log(.1)], [20, 8, 9, np.log(8)]),
                            max_nfev=600, ftol=1e-9, xtol=1e-9, gtol=1e-9)
        if not fit.success or np.linalg.matrix_rank(fit.jac) < 4:
            raise InputError('4PL_FIT_FAILED: ' + fit.message)
        self.parameters = fit.x
        self.rmse = float(np.sqrt(np.mean(residual(fit.x)**2)) * self.y_scale)

    def _response(self, c, parameters):
        low, amplitude, midpoint, hill = parameters
        c = np.asarray(c, float)
        logc = np.full(c.shape, -np.inf)
        np.log(c / self.scale, out=logc, where=c > 0)
        return low + self.sign * np.exp(amplitude) * expit(np.exp(hill) * (logc - midpoint))

    def response(self, concentration):
        return self.center + self.y_scale * self._response(concentration, self.parameters)

    def predict(self, signal):
        y = numeric(signal, 1)
        endpoints = self.response(np.array([self.minimum, self.maximum]))
        oriented = self.sign * y
        boundary = (oriented > self.sign * endpoints[1] + self.y_scale*1e-10).astype(int)
        boundary -= (oriented < self.sign * endpoints[0] - self.y_scale*1e-10).astype(int)
        low, amplitude, midpoint, hill = self.parameters
        fraction = ((y - self.center) / self.y_scale - low) / (self.sign * np.exp(amplitude))
        c = np.full(len(y), np.nan)
        valid = (boundary == 0) & (fraction > 0) & (fraction < 1)
        c[valid] = self.scale * np.exp(midpoint + np.log(fraction[valid] / (1-fraction[valid])) / np.exp(hill))
        c[np.isclose(y, endpoints[0], rtol=0, atol=self.y_scale*1e-10)] = self.minimum
        c[np.isclose(y, endpoints[1], rtol=0, atol=self.y_scale*1e-10)] = self.maximum
        return c, boundary


class PLS:
    """PLS1 with centered/scaled predictors and NIPALS deflation (up to 3 components)."""

    def __init__(self, concentration, points, components):
        c, x = calibration_arrays(concentration, points)
        if type(components) is not int or not 1 <= components <= min(3, x.shape[1]):
            raise InputError('PLS components must be 1..min(3, feature count)')
        self.center = x.mean(0)
        self.scale = x.std(0, ddof=1)
        self.scale[self.scale < 1e-12] = 1
        self.y_center = c.mean()
        residual = (x - self.center) / self.scale
        response = c - self.y_center
        weights, loadings, responses = [], [], []
        for _ in range(components):
            w = residual.T @ response
            norm = np.linalg.norm(w)
            if norm < 1e-12:
                raise InputError('PLS_RANK_DEFICIENT')
            w /= norm
            score = residual @ w
            denom = score @ score
            p, q = residual.T @ score / denom, response @ score / denom
            weights.append(w)
            loadings.append(p)
            responses.append(q)
            residual -= np.outer(score, p)
            response -= score * q
        w, p = np.array(weights).T, np.array(loadings).T
        self.coefficients = w @ np.linalg.pinv(p.T @ w) @ np.array(responses)
        self.components = components

    def predict(self, points):
        points = numeric(points,2)
        if points.shape[1] != len(self.center):
            raise InputError('PLS prediction feature dimension mismatch')
        return (points - self.center) / self.scale @ self.coefficients + self.y_center


def select_pls(concentration, points, maximum_components=3):
    c, x = calibration_arrays(concentration, points)
    if type(maximum_components) is not int or not 1 <= maximum_components <= 3:
        raise InputError('pls_max_components must be 1..3')
    levels = np.unique(c)
    if len(levels) < 5:
        raise InputError('PLS group CV requires at least five concentrations')
    errors = {}
    for k in range(1, min(maximum_components, x.shape[1]) + 1):
        squared = []
        try:
            # Endpoints would require extrapolation from the remaining range.
            for level in levels[1:-1]:
                held = c == level
                fitted = PLS(c[~held], x[~held], k)
                predicted = fitted.predict(x[held])
                if np.any((predicted < c[~held].min()) | (predicted > c[~held].max())):
                    raise InputError('PLS inner CV outside training range')
                # Each held-out concentration has equal weight, regardless of replicate count.
                squared.append(np.mean((predicted - c[held])**2))
            errors[k] = float(np.sqrt(np.mean(squared)))
        except InputError:
            continue
    if not errors:
        raise InputError('PLS_CV_FAILED')
    selected = min(errors, key=lambda k: (errors[k], k))
    return PLS(c, x, selected), errors


class GaussianProcess:
    """RBF + white-noise GP; no prediction outside the training feature convex hull."""

    def __init__(self, concentration, points, hyperparameters=None):
        c, x = calibration_arrays(concentration, points)
        self.center, self.scale = x.mean(0), x.std(0, ddof=1)
        self.scale[self.scale < 1e-12] = 1
        self.x = (x - self.center) / self.scale
        self.y_center, self.y_scale = c.mean(), c.std(ddof=1)
        y = (c - self.y_center) / self.y_scale
        self.squared = np.sum((self.x[:, None] - self.x[None, :])**2, axis=2)
        def nll(theta, gradient=False):
            try:
                factor = cho_factor(self.kernel(theta), lower=True)
                alpha = cho_solve(factor, y)
                value = .5*y @ alpha + np.log(np.diag(factor[0])).sum() + len(y)*.5*np.log(2*np.pi)
                if not gradient:
                    return value
                amplitude, length, noise = np.exp(theta)
                signal = amplitude**2 * np.exp(-self.squared/(2*length**2))
                sensitivity = cho_solve(factor, np.eye(len(y))) - np.outer(alpha, alpha)
                derivatives = (2*signal, signal*self.squared/length**2, 2*noise**2*np.eye(len(y)))
                return value, np.array([.5*np.sum(sensitivity*derivative) for derivative in derivatives])
            except np.linalg.LinAlgError:
                return (1e100, np.zeros(3)) if gradient else 1e100
        if hyperparameters is None:
            bounds = [(-4, 5), (-4, 5), (-10, 0)]
            fitted = minimize(lambda theta: nll(theta, True), [0, 0, -3], jac=True,
                              method='L-BFGS-B', bounds=bounds, options={'maxls':50})
            self.optimizer = 'L-BFGS-B with analytic gradient'
            if not fitted.success:
                # Nearly noiseless replicate copies can defeat a gradient line search.
                fitted = minimize(nll, fitted.x, method='Powell', bounds=bounds)
                self.optimizer = 'Powell after gradient line-search failure'
            if not fitted.success:
                raise InputError('GP_FIT_FAILED: ' + fitted.message)
            self.hyperparameters = fitted.x
        else:
            self.hyperparameters = numeric(hyperparameters, 1)
            self.optimizer = 'fixed hyperparameters'
        factor = cho_factor(self.kernel(self.hyperparameters), lower=True)
        self.alpha = cho_solve(factor, y)
        _, singular, vectors = np.linalg.svd(self.x, full_matrices=False)
        rank = int(np.sum(singular > max(singular[0]*1e-9, 1e-12)))
        if rank == 0:
            raise InputError('GP_RANK_DEFICIENT')
        self.basis = vectors[:rank].T
        coordinates = self.x @ self.basis
        self.domain_min, self.domain_max = coordinates.min(0), coordinates.max(0)
        self.equations = None
        if rank > 1:
            try:
                self.equations = ConvexHull(coordinates).equations
            except QhullError as exc:
                raise InputError('GP_DOMAIN_UNRESOLVED') from exc

    def kernel(self, theta):
        amplitude, length, noise = np.exp(theta)
        return amplitude**2 * np.exp(-self.squared / (2*length**2)) + np.eye(len(self.x))*(noise**2 + 1e-10)

    def predict(self, points):
        points = numeric(points,2)
        if points.shape[1] != len(self.center):
            raise InputError('GP prediction feature dimension mismatch')
        x = (points - self.center) / self.scale
        coordinates = x @ self.basis
        within = np.linalg.norm(x - coordinates @ self.basis.T, axis=1) <= 1e-7
        if self.equations is not None:
            within &= np.all(coordinates @ self.equations[:, :-1].T + self.equations[:, -1] <= 1e-8, axis=1)
        else:
            within &= np.all((coordinates >= self.domain_min - 1e-8) & (coordinates <= self.domain_max + 1e-8), axis=1)
        amplitude, length, _ = np.exp(self.hyperparameters)
        squared = np.sum((x[:, None] - self.x[None, :])**2, axis=2)
        predicted = self.y_center + self.y_scale * (amplitude**2*np.exp(-squared/(2*length**2))) @ self.alpha
        predicted[~within] = np.nan
        return predicted, within


class Quantifier:
    """Configured model plus its common bounded feature trajectory and diagnostics."""

    def __init__(self, concentration, points, kind='trajectory_pchip', smoothing=1., max_components=3):
        c, x = calibration_arrays(concentration, points)
        if kind not in ('trajectory_pchip', 'four_pl', 'pls', 'gp'):
            raise InputError('Unknown calibration.model')
        if kind == 'four_pl' and x.shape[1] != 1:
            raise InputError('four_pl requires one explicit deltaA feature')
        self.kind = kind
        self.geometry = Trajectory(c, x, smoothing=smoothing)
        self.minimum, self.maximum = self.geometry.minimum, self.geometry.maximum
        self.tuning = {}
        if kind == 'trajectory_pchip':
            self.model = self.geometry
        elif kind == 'four_pl':
            self.model = FourPL(c, x[:, 0])
        elif kind == 'pls':
            self.model, self.tuning = select_pls(c, x, max_components)
        else:
            self.model = GaussianProcess(c, x)

    def predict(self, points):
        x = numeric(points, 2)
        projected = self.geometry.project(x)
        if self.kind == 'trajectory_pchip':
            return self.geometry.predict(x)
        if self.kind == 'four_pl':
            values, boundary = self.model.predict(x[:, 0])
            projected.boundary = np.where(projected.boundary != 0, projected.boundary, boundary)
        elif self.kind == 'pls':
            values = self.model.predict(x)
        else:
            values, _ = self.model.predict(x)
        values[projected.boundary != 0] = np.nan
        return values, projected
