"""Sequential tube pixel cleaning, robust linear estimates and optional profile fit."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label
from scipy.stats import trim_mean, median_abs_deviation

from .config import InputError


@dataclass(frozen=True)
class Estimate:
    rgb: np.ndarray
    standard_error: np.ndarray
    labels: np.ndarray
    n_pixels: int
    mask_fraction: float
    bubble_components: int


def extract_roi(image, saturated, valid, roi, conf, noise_floor=None, *, allow_signed=False):
    pixels = image[roi]
    codes = np.zeros(len(pixels),np.uint8)
    codes[saturated[roi]] = 1
    invalid = ~valid[roi] | ~np.isfinite(pixels).all(1)
    if not allow_signed:
        invalid |= (pixels < 0).any(1)
    codes[invalid] = 2
    floor = np.full(3,conf['mad_floor'])
    if noise_floor is not None:
        finite = noise_floor[roi & valid]
        if len(finite):
            floor = np.maximum(floor,np.nanmedian(finite,axis=0))
    def clean():
        p = pixels[codes == 0]
        if len(p) < conf['min_pixels']:
            raise InputError('INSUFFICIENT_ROI_PIXELS')
        return p
    p = clean()
    brightness = pixels.mean(1)
    saturation = np.ptp(pixels,axis=1)/np.maximum(pixels.max(1),np.finfo(float).eps)
    b = brightness[codes == 0]; s = saturation[codes == 0]
    bz = (brightness-np.median(b))/max(median_abs_deviation(b,scale='normal'),floor.max())
    sz = (np.median(s)-saturation)/max(median_abs_deviation(s,scale='normal'),floor.max()/max(np.median(p),1e-12))
    codes[(codes == 0) & (bz > conf['highlight_brightness_z']) & (sz > conf['highlight_low_saturation_z'])] = 3
    p = clean()
    mad = np.maximum(median_abs_deviation(p,axis=0,scale='normal'),floor)
    codes[(codes == 0) & (np.abs(pixels-np.median(p,axis=0)) > conf['mad_k']*mad).any(1)] = 4
    p = clean()
    estimator = conf['estimator']
    trim = conf['trim_fraction_each_tail'] if estimator == 'trimmed_mean_20' else None
    rgb = trim_mean(p,trim,axis=0) if trim is not None else np.median(p,axis=0)
    if trim is not None:
        # Winsorized variance is the asymptotic variance of a trimmed mean.
        ordered = np.sort(p,axis=0); k = int(len(p)*trim)
        winsor = np.clip(p,ordered[k],ordered[len(p)-k-1])
        se = winsor.std(0,ddof=1)/(np.sqrt(len(p))*(1-2*k/len(p)))
    else:
        se = 1.253314*p.std(0,ddof=1)/np.sqrt(len(p))
    labels = np.zeros(roi.shape,np.uint8); labels[roi] = codes
    components,n = label(labels == 4)
    count = int(np.sum(np.bincount(components.ravel())[1:] >= 2))
    return Estimate(rgb,se,labels,len(p),float(np.mean(codes != 0)),count)


def fit_profile(image, valid, saturated, tube, incident_rgb):
    """Fit -log(I/I0) to 2 sqrt(R²-x²); output is per fixture pixel, not concentration."""
    incident = np.asarray(incident_rgb,float)
    if incident.shape != (3,) or not np.isfinite(incident).all() or (incident <= 0).any():
        raise InputError('PROFILE_REQUIRES_POSITIVE_INCIDENT_RGB')
    lengths, values = [],[]
    for y,left,right,c in zip(tube.rows,tube.left,tube.right,tube.center):
        x = np.arange(int(left)+2,int(right)-1)
        good = valid[y,x] & ~saturated[y,x] & (image[y,x] > 0).all(1) & np.isfinite(image[y,x]).all(1)
        radius = (right-left)/2
        lengths.extend(2*np.sqrt(np.maximum(0,radius**2-(x[good]-c)**2)))
        values.extend(-np.log(image[y,x[good]]/incident))
    length = np.asarray(lengths); values = np.asarray(values)
    if len(length) < 30 or not np.any(length > 0):
        raise InputError('INSUFFICIENT_PROFILE_PIXELS')
    coefficient = length@values/(length@length)
    return dict(coefficient_per_pixel=coefficient.tolist(),
                central_rgb=(incident*np.exp(-coefficient*tube.diameter)).tolist(),
                rmse=np.sqrt(np.mean((values-length[:,None]*coefficient)**2,axis=0)).tolist())
