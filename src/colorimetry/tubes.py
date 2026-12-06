"""Image-derived tube walls and cylindrical liquid region in fixture coordinates."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter, label, binary_closing

from .config import InputError


@dataclass(frozen=True)
class Tube:
    rows: np.ndarray
    left: np.ndarray
    right: np.ndarray
    center: np.ndarray
    diameter: float
    slope: float
    top: int
    bottom: int
    roi: np.ndarray


def detect_tube(image, valid, window, options):
    """Detect paired horizontal edges, then a stable-width vertical interval.

    Endpoints are optical transition candidates, not anatomical classification.
    Reject unbounded or ambiguous regions rather than substituting fixture bounds.
    """
    x0,y0,x1,y1 = map(int, window)
    h,w = valid.shape
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise InputError('TUBE_WINDOW_OUT_OF_BOUNDS')
    crop = image[y0:y1,x0:x1]
    if not np.isfinite(crop).all() or not valid[y0:y1,x0:x1].all():
        raise InputError('TUBE_WINDOW_INVALID')
    gray = gaussian_filter(crop @ np.array([.2126,.7152,.0722]), options['wall_smoothing_sigma'])
    grad = np.abs(np.gradient(gray, axis=1))
    mid = grad.shape[1]//2
    left = np.argmax(grad[:,1:mid],axis=1)+1
    right = np.argmax(grad[:,mid:-1],axis=1)+mid
    left = median_filter(left,size=5)
    right = median_filter(right,size=5)
    rows = np.arange(len(left))
    strength = np.minimum(grad[rows,left],grad[rows,right])
    widths = right-left
    strong = strength > options['edge_min']
    if strong.sum() < options['min_rows']:
        raise InputError('TUBE_WALLS_NOT_FOUND')
    # Wide cylindrical section precedes taper; thin cone rows are excluded.
    diameter = float(np.percentile(widths[strong],80))
    stable = strong & (np.abs(widths-diameter) <= diameter*options['width_tolerance_frac'])
    stable = median_filter(stable.astype(np.uint8),size=5).astype(bool)
    gap = max(1,int(np.ceil(diameter*options['max_wall_gap_diameter_frac'])))
    stable = binary_closing(stable,structure=np.ones(gap+1,bool))
    groups,n = label(stable)
    sizes = np.bincount(groups)[1:]
    if n == 0 or sizes.max() < options['min_rows']:
        raise InputError('CYLINDER_NOT_FOUND')
    if np.sum(sizes >= options['min_rows']) != 1:
        raise InputError('AMBIGUOUS_CYLINDER')
    interval = np.flatnonzero(groups == np.argmax(sizes)+1)
    if interval[0] < 2 or interval[-1] >= len(rows)-2:
        raise InputError('UNBOUNDED_CYLINDER')
    # Refine upper/lower transitions with the central vertical brightness profile.
    half = max(2,int(diameter*options['width_fraction']/2))
    vertical = gaussian_filter(np.median((crop @ np.array([.2126,.7152,.0722]))[:,mid-half:mid+half+1],axis=1),1)
    vg = np.abs(np.gradient(vertical))
    top,bottom = int(interval[0]),int(interval[-1]+1)
    # Tube walls can continue above the liquid. Use the central intensity step
    # in the upper half to exclude the air region inside otherwise parallel walls.
    search = vg[max(1,top-3):(top+bottom)//2]
    peak = int(np.argmax(search))+max(1,top-3)
    if vg[peak] >= options['edge_min']:
        top = max(top,peak+1)
    radius = max(4,int(np.ceil(3*options['wall_smoothing_sigma'][0])))
    lo,hi = max(top+1,bottom-radius),min(len(vg),bottom+radius+1)
    peak = int(np.argmax(vg[lo:hi]))+lo
    if vg[peak] >= options['edge_min']:
        bottom = min(bottom,peak)
    for boundary in (top,bottom):
        lo,hi = max(0,boundary-4),min(len(vg),boundary+5)
        if vg[lo:hi].max() < options['edge_min'] and boundary == top:
            raise InputError('MENISCUS_NOT_FOUND')
    margin = max(1,int(np.ceil(diameter*options['end_margin_diameter_frac'])))
    use = interval[(interval >= top+margin) & (interval < bottom-margin)]
    if len(use) < options['min_rows']:
        raise InputError('CYLINDER_TOO_SHORT')
    centers = (left[use]+right[use])/2+x0
    fit = np.polyfit(use+y0,centers,1)
    fitted = np.polyval(fit,use+y0)
    if np.max(np.abs(centers-fitted)) > diameter*options['center_residual_frac']:
        raise InputError('TUBE_CENTERLINE_NONLINEAR')
    if abs(fit[0]) > options['max_slope']:
        raise InputError('TUBE_TILT')
    roi = np.zeros((h,w),bool)
    xx = np.arange(w)
    for y,c,d in zip(use+y0,fitted,widths[use]):
        roi[y] = np.abs(xx-c) <= d*options['width_fraction']/2
    return Tube(use+y0,left[use]+x0,right[use]+x0,fitted,diameter,
                float(fit[0]),top+y0,bottom+y0,roi)
