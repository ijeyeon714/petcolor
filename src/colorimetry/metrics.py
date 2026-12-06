"""Four descriptive metrics, computed only from linear representatives."""
import json

import colour
import numpy as np
import pandas as pd

from .colormodel import xyz_to_uv
from .config import InputError

RGB = ['R', 'G', 'B']
XYZ = ['X', 'Y', 'Z']
LAB = ['L_star', 'a_star', 'b_star']


def representative_metrics(rgb, xyz):
    rgb, xyz = np.asarray(rgb, float), np.asarray(xyz, float)
    if rgb.shape != (3,) or xyz.shape != (3,) or not np.isfinite(rgb).all() or (rgb < 0).any():
        raise InputError('INVALID_LINEAR_REPRESENTATIVE')
    uv = xyz_to_uv(xyz)
    white = colour.CCS_ILLUMINANTS['CIE 1931 2 Degree Standard Observer']['D50']
    lab = colour.XYZ_to_Lab(xyz, white)
    # The multichannel result is a feature vector, not an untrained concentration model.
    return {**dict(zip(RGB, rgb)), **dict(zip(XYZ, xyz)), 'u': uv[0], 'v': uv[1],
            **dict(zip(LAB, lab)), 'multichannel_rgb_xyz': json.dumps([*rgb, *xyz])}


def absorbance(sample, control):
    sample, control = np.asarray(sample, float), np.asarray(control, float)
    result = np.full(3, np.nan)
    valid = np.isfinite(sample) & np.isfinite(control) & (sample > 0) & (control > 0)
    result[valid] = -np.log10(sample[valid] / control[valid])
    return result, '' if valid.all() else 'ABSORBANCE_NONPOSITIVE'


def pair_metrics(active, control):
    result = {}
    for key in ['u', 'v', *LAB, *RGB, *XYZ]:
        result['delta_' + key] = active[key] - control[key]
    result['de00'] = float(colour.delta_E([active[k] for k in LAB],
                                         [control[k] for k in LAB], method='CIE 2000'))
    result['uv_distance'] = float(np.hypot(result['delta_u'], result['delta_v']))
    flags = []
    features = []
    for space, names in [('rgb', RGB), ('xyz', XYZ)]:
        delta, flag = absorbance([active[k] for k in names], [control[k] for k in names])
        result.update({f'deltaA_{space}_{key}': value for key, value in zip(names, delta)})
        result[f'deltaA_{space}_status'] = flag or 'available'
        features.extend(None if not np.isfinite(v) else float(v) for v in delta)
        if flag:
            flags.append(flag + '_' + space.upper())
    result['multichannel_deltaA_rgb_xyz'] = json.dumps(features, allow_nan=False)
    result['multichannel_deltaA_l2'] = float(np.linalg.norm(features)) if all(v is not None for v in features) else np.nan
    result['metric_flags'] = ';'.join(flags)
    return result


def frame_differences(observations, options):
    """Emit every actual pair, retaining failed/missing requested controls explicitly."""
    if options.get('mode', 'pairwise') != 'pairwise':
        raise InputError('Only pairwise differencing is supported')
    control_role = {'neg': 'control_neg', 'heat': 'control_heat',
                    'background': 'control_background'}[options.get('frame_control', 'neg')]
    rows = []
    for image, group in observations.groupby('image', sort=False):
        records = group.to_dict('records')
        names = {'sample':'active', 'standard':'standard', 'reference':'reference', 'blank':'blank'}
        active = [r for r in records if r['role'] in names]
        heat = [r for r in records if r['role'] == 'control_heat']
        requests = [(r, 'control_neg', names[r['role']]+'-neg') for r in active]
        requests += [(r, 'control_heat', names[r['role']]+'-heat') for r in active]
        requests += [(r, 'control_neg', 'heat-neg') for r in heat]
        if control_role == 'control_background' or any(r['role'] == 'control_background' for r in records):
            requests += [(r, 'control_background', names[r['role']]+'-background') for r in active]
        for a, role, pair in requests:
            controls = [r for r in records if r['role'] == role]
            for b in controls or [None]:
                row = dict(image=image, pair=pair, primary=a['role'] in names and role == control_role,
                           qc_status='reject', qc_reason='', flags=a.get('flags', ''))
                for prefix, record in [('active', a), ('control', b)]:
                    for key in ('sample_id', 'container_id', 'role', 'slot', 'slot_x', 'slot_y', 'direction'):
                        row[prefix + '_' + key] = record.get(key) if record else None
                if b is None:
                    row['qc_reason'] = 'MISSING_CONTROL_' + role.upper()
                elif a['qc_status'] == 'reject' or b['qc_status'] == 'reject':
                    row['qc_reason'] = 'PAIR_MEMBER_REJECTED'
                else:
                    row.update(pair_metrics(a, b))
                    row['flags'] = ';'.join(filter(None, (row['flags'], b.get('flags', ''), row['metric_flags'])))
                    row['qc_status'] = 'flag' if row['flags'] else 'pass'
                rows.append(row)
    metric_columns = [*[f'delta_{key}' for key in ['u','v',*LAB,*RGB,*XYZ]], 'de00','uv_distance',
                      *[f'deltaA_{space}_{key}' for space,keys in [('rgb',RGB),('xyz',XYZ)] for key in keys],
                      'deltaA_rgb_status','deltaA_xyz_status','multichannel_deltaA_rgb_xyz',
                      'multichannel_deltaA_l2','metric_flags']
    return pd.DataFrame(rows, columns=list(dict.fromkeys([
        'image', 'pair', 'primary', 'qc_status', 'qc_reason', 'flags',
        *[key for row in rows for key in row], *metric_columns])))
