"""Slot roles, configured label codes and validated acquisition logs (5.14–5.15)."""
from datetime import datetime
import re

import numpy as np
import pandas as pd

from .config import InputError

ROLES = {'control_neg', 'control_heat', 'control_background', 'sample',
         'reference', 'standard', 'blank'}
LOG_FIELDS = ['role', 'label', 'container_id', 'mass_before_g', 'mass_after_g',
              'enzyme_added_at', 'buffer_added_at', 'incubator_position',
              'aliquot_at', 'indicator_added_at', 'captured_at',
              'sample_temperature_c', 'room_temperature_c']


def parse_label(label, options):
    """Keep the nominal timepoint separate from elapsed reaction time."""
    match = re.fullmatch(r'(\d{8}|\d{4})-([^-]+)-([^-]+)-(\d+(?:\.\d+)?)-(\d+)', str(label))
    if not match:
        raise InputError('INVALID_LABEL: expected date-experiment-condition-timepoint-repeat')
    date, experiment, condition, timepoint, repeat = match.groups()
    if experiment not in options.get('experiment_codes', {}) or condition not in options.get('condition_codes', {}):
        raise InputError('UNKNOWN_LABEL_CODE')
    if len(date) == 4:
        year = options.get('label_year')
        if not isinstance(year, int) or isinstance(year, bool):
            raise InputError('LABEL_YEAR_REQUIRED for MMDD')
        date = f'{year:04d}' + date
    try:
        day = datetime.strptime(date, '%Y%m%d').date()
    except ValueError as exc:
        raise InputError('INVALID_LABEL_DATE') from exc
    if int(repeat) < 1:
        raise InputError('INVALID_LABEL_REPEAT')
    return dict(label_date=day.isoformat(), experiment_code=experiment,
                experiment=options['experiment_codes'][experiment], condition_code=condition,
                condition=options['condition_codes'][condition], nominal_timepoint_h=float(timepoint),
                repeat=int(repeat))


def validate_log(table, options):
    if 'true_concentration' in table:
        raise InputError('Blind truth must be kept in a separate correspondence file')
    if table.empty:
        raise InputError('EMPTY_CAPTURE_LOG')
    missing = set(LOG_FIELDS) - set(table)
    if missing:
        raise InputError('MISSING_LOG_FIELDS: ' + ', '.join(sorted(missing)))
    records = []
    for row in table.to_dict('records'):
        flags = []
        if row['role'] not in ROLES:
            raise InputError('UNKNOWN_SLOT_ROLE: ' + str(row['role']))
        for key in ('container_id', 'label', 'incubator_position'):
            if pd.isna(row[key]) or not str(row[key]).strip():
                raise InputError('EMPTY_LOG_FIELD: ' + key)
            row[key] = str(row[key]).strip()
        row.update(parse_label(row['label'], options))
        times = {}
        for key in ('enzyme_added_at', 'buffer_added_at', 'aliquot_at', 'indicator_added_at', 'captured_at'):
            if pd.isna(row[key]) or str(row[key]).strip() == '':
                if key == 'enzyme_added_at' and row['role'] in ('control_neg', 'control_background', 'blank', 'reference', 'standard'):
                    continue
                raise InputError('MISSING_TIMESTAMP: ' + key)
            try:
                value = datetime.fromisoformat(str(row[key]).replace('Z', '+00:00'))
            except ValueError as exc:
                raise InputError('INVALID_TIMESTAMP: ' + key) from exc
            if value.utcoffset() is None:
                raise InputError('TIMESTAMP_TIMEZONE_REQUIRED: ' + key)
            times[key] = value
        # Reaction begins once both components are present; buffer-only controls use buffer time.
        start = max(times[k] for k in ('enzyme_added_at', 'buffer_added_at') if k in times)
        if not start <= times['aliquot_at'] <= times['indicator_added_at'] <= times['captured_at']:
            raise InputError('TIMESTAMP_ORDER')
        row['reaction_elapsed_h'] = (times['aliquot_at'] - start).total_seconds() / 3600
        row['post_indicator_s'] = (times['captured_at'] - times['indicator_added_at']).total_seconds()
        for key in ('mass_before_g', 'mass_after_g', 'sample_temperature_c', 'room_temperature_c'):
            if key == 'sample_temperature_c' and (pd.isna(row[key]) or row[key] == ''):
                row[key] = np.nan
                continue
            try:
                row[key] = float(row[key])
            except (ValueError, TypeError) as exc:
                raise InputError('INVALID_LOG_NUMBER: ' + key) from exc
            if not np.isfinite(row[key]):
                raise InputError('INVALID_LOG_NUMBER: ' + key)
            if key.endswith('_temperature_c') and row[key] < -273.15:
                raise InputError('INVALID_TEMPERATURE')
        if row['mass_before_g'] <= 0 or row['mass_after_g'] < 0:
            raise InputError('INVALID_MASS')
        row['evap_frac'] = 1 - row['mass_after_g'] / row['mass_before_g']
        if row['evap_frac'] < 0:
            flags.append('MASS_GAIN')
        row['evaporation_correction_applied'] = False
        row['log_flags'] = ';'.join(flags)
        records.append(row)
    result = pd.DataFrame(records)
    # A container is the physical identity, even if someone changes its sample label.
    for _, group in result.groupby('container_id'):
        if group.role.nunique() != 1:
            raise InputError('CONTAINER_ROLE_CHANGED')
        if group.role.iloc[0].startswith('control_') and group.image.nunique() > 1:
            result.loc[group.index, 'log_flags'] = group.log_flags.map(
                lambda value: ';'.join(filter(None, (value, 'control_reused'))))
    if result.duplicated(['image', 'container_id']).any():
        raise InputError('CONTAINER_DUPLICATED_IN_FRAME')
    return result
