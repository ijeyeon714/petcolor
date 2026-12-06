"""Capture filename identities and comparisons to actual EXIF acquisition metadata."""
from datetime import datetime
from fractions import Fraction
from pathlib import Path
import re

import numpy as np

from .config import InputError


def parse_capture_filename(path):
    match = re.fullmatch(r'(\d{8})_(S\d{2})_(F\d{3})_(\d+)\.(dng|jpg|jpeg|heic|heif|npy|tif|tiff)',
                         Path(path).name,re.IGNORECASE)
    if not match:
        raise InputError('INVALID_CAPTURE_FILENAME: YYYYMMDD_S##_F###_#.dng (or supported image extension)')
    day,session,frame,index,extension = match.groups()
    try:
        date = datetime.strptime(day,'%Y%m%d').date().isoformat()
    except ValueError as exc:
        raise InputError('INVALID_CAPTURE_DATE') from exc
    if int(session[1:])<1 or int(frame[1:])<1 or int(index)<1:
        raise InputError('Capture session/frame/index must be positive')
    return dict(capture_date=date,session_id=session.upper(),frame_id=frame.upper(),
                capture_index=int(index),extension=extension.lower())


def acquisition_metadata_flags(metadata,expected):
    fields = {'phone':('Model',),'app':('Software',),'app_version':('Software',),
              'iso':('ISOSpeedRatings','PhotographicSensitivity'),'shutter':('ExposureTime',),
              'focus':('FocusMode',),'aperture':('FNumber',),'focal_length':('FocalLength',),
              'white_balance':('WhiteBalance',), 'exposure_mode':('ExposureMode',)}
    flags=[]
    # EXIF 0 is automatic for both tags. Record this even without an expectation.
    for tag, label in [('WhiteBalance','WHITE_BALANCE'),('ExposureMode','EXPOSURE'),('FocusMode','FOCUS')]:
        actual = str(metadata.get(tag,'')).strip().casefold()
        if actual == 'auto' or (tag != 'FocusMode' and actual == '0'):
            flags.append('AUTO_'+label)
    for field,keys in fields.items():
        if field not in expected:
            continue
        wanted=expected[field]
        actual=next((metadata[key] for key in keys if key in metadata),None)
        if actual is None:
            flags.append('EXIF_UNVERIFIED_'+field.upper())
            continue
        if wanted in (None,'TBD'):
            flags.append('EXIF_EXPECTATION_UNRESOLVED_'+field.upper())
            continue
        if field in ('iso','shutter','aperture','focal_length'):
            try:
                matched=np.isclose(float(Fraction(str(actual))),float(Fraction(str(wanted))),rtol=1e-6,atol=1e-10)
            except (ValueError,ZeroDivisionError):
                matched=False
        elif field in ('white_balance','exposure_mode'):
            normalize = lambda value: {'0':'auto','1':'manual'}.get(str(value).strip().casefold(),str(value).strip().casefold())
            matched=normalize(actual)==normalize(wanted)
        elif field in ('app','app_version'):
            matched=re.search(r'(?<!\w)'+re.escape(str(wanted).strip())+r'(?!\w)',str(actual),re.IGNORECASE) is not None
        else:
            matched=str(actual).strip().casefold()==str(wanted).strip().casefold()
        if not matched:
            flags.append('EXIF_MISMATCH_'+field.upper())
    return flags
