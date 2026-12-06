"""Explicit, auditable handling of signed linear measurement estimates."""
import numpy as np

from .config import InputError


def nonnegative(values, noise_sd, options=None):
    """Apply the policy after linear aggregation; never alter the source in place."""
    options = options or {'negative_policy': 'reject', 'noise_sigma_multiplier': 0}
    value = np.asarray(values, float).copy()
    if not np.isfinite(value).all():
        raise InputError('NONFINITE_LINEAR_VALUE')
    negative = value < 0
    if not negative.any():
        return value, ''
    if options['negative_policy'] == 'reject':
        raise InputError('NEGATIVE_LINEAR_VALUE')
    if options['negative_policy'] != 'zero_within_patch_noise':
        raise InputError('Unknown negative linear policy')
    noise = np.broadcast_to(np.asarray(noise_sd, float), value.shape)
    if not np.isfinite(noise).all() or (noise < 0).any():
        raise InputError('PATCH_NOISE_UNAVAILABLE')
    if np.any(-value[negative] > options['noise_sigma_multiplier'] * noise[negative]):
        raise InputError('NEGATIVE_BEYOND_NOISE')
    value[negative] = 0
    return value, 'NEGATIVE_WITHIN_NOISE'


def propagated_noise(model, rgb, noise_sd):
    """Independent-channel SD propagation; finite envelopes at M2's zero boundary."""
    rgb, noise = np.asarray(rgb, float), np.asarray(noise_sd, float)
    if noise.shape != (3,) or not np.isfinite(noise).all() or (noise < 0).any():
        raise InputError('PATCH_NOISE_UNAVAILABLE')
    if model.name == 'M1':
        return np.sqrt(noise**2 @ model.matrix**2)
    center = model.predict(rgb)
    responses = []
    for channel in range(3):
        low, high = rgb.copy(), rgb.copy()
        low[channel] = max(0., rgb[channel] - noise[channel])
        high[channel] += noise[channel]
        responses.append(np.maximum(np.abs(model.predict(high)-center),
                                    np.abs(model.predict(low)-center)))
    return np.sqrt(np.sum(np.square(responses), axis=0))
