"""Explicit matrix descriptors and audited standard/sample comparisons."""
import numpy as np

from .config import InputError

NUMERIC_FIELDS = ('storage_buffer_frac_pct', 'dmso_pct', 'ethanol_pct',
                  'indicator_volume_uL', 'dilution_factor', 'reaction_buffer_pH')
TEXT_FIELDS = ('indicator_composition', 'reaction_buffer_type')
MATRIX_FIELDS = (*NUMERIC_FIELDS, *TEXT_FIELDS, 'filtered')


def validate_descriptor(descriptor):
    if not isinstance(descriptor, dict) or any(key not in descriptor for key in MATRIX_FIELDS):
        raise InputError('Incomplete matrix descriptor: ' + ', '.join(MATRIX_FIELDS))
    result = {key: descriptor[key] for key in MATRIX_FIELDS}
    for key in NUMERIC_FIELDS:
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            raise InputError(f'Invalid matrix.{key}')
        if key.endswith('_pct') and value > 100:
            raise InputError(f'Invalid matrix.{key}')
    if result['dilution_factor'] < 1 or result['indicator_volume_uL'] <= 0 or result['reaction_buffer_pH'] > 14:
        raise InputError('Invalid matrix dilution/indicator volume/pH')
    if any(not isinstance(result[k], str) or result[k].strip().upper() in ('', 'TBD', 'TODO') for k in TEXT_FIELDS):
        raise InputError('Matrix composition/buffer must be explicitly described')
    if type(result['filtered']) is not bool:
        raise InputError('matrix.filtered must be true/false')
    return result


def matrix_difference(standard, sample):
    standard, sample = validate_descriptor(standard), validate_descriptor(sample)
    changed = [key for key in MATRIX_FIELDS if
               (not np.isclose(standard[key], sample[key], rtol=0, atol=1e-10)
                if key in NUMERIC_FIELDS else standard[key] != sample[key])]
    return {'matrix_mismatch': bool(changed), 'matrix_mismatch_fields': ';'.join(changed)}


def matrix_catalog(config):
    if config.get('negative_control_receives_storage_buffer') is not True:
        raise InputError('negative_control_receives_storage_buffer must be true (same 10 uL storage buffer)')
    catalog = config.get('descriptors')
    if not isinstance(catalog, dict) or not catalog:
        raise InputError('matrix.descriptors requires named standard/sample descriptors')
    return {str(key): validate_descriptor(value) for key, value in catalog.items()}
