"""Explicit stage-one acid-standard inputs; source files remain immutable."""
import csv
import io
import re
from pathlib import Path

import numpy as np

from .config import InputError


def read_worktable(raw, *, preparation_uL=2000., aliquot_uL=1000., indicator_uL=150.):
    if not (preparation_uL > 0 and 0 < aliquot_uL <= preparation_uL and indicator_uL >= 0):
        raise InputError('조제·분취·지시약 부피를 확인하세요.')
    try:
        table = list(csv.reader(io.StringIO(raw.decode('utf-8-sig'))))
        start = next(i for i, r in enumerate(table) if r[:3] == ['순서', '튜브ID', '처리군'])
        rows = []
        for line, row in enumerate(table[start + 1:], start + 2):
            if not row or not row[0].isdigit():
                continue
            if len(row) != 12:
                raise InputError(f'작업표 {line}행: 12개 열이 필요합니다.')
            number = int(row[0])
            match = re.fullmatch(r'C(\d+)(?: \(blank\))?', row[2])
            if not match:
                raise InputError(f'작업표 {line}행: 처리군을 확인하세요.')
            stock = 0. if row[5] == '-' else float(row[5].removesuffix(' mM'))
            acid = 0. if row[6] == '-' else float(row[6])
            water = float(row[4])
            if not np.isfinite([stock, acid, water]).all() or min(stock, acid, water) < 0:
                raise InputError(f'작업표 {line}행: 염산·물은 유한한 비음수여야 합니다.')
            nominal = stock * acid / preparation_uL * 1000
            if not np.isclose(nominal, float(match.group(1)), rtol=0, atol=1e-6):
                raise InputError(f'작업표 {line}행: 처리군과 염산 첨가량이 일치하지 않습니다.')
            if not np.isclose(1900 + 20 + water + acid, preparation_uL, rtol=0, atol=1e-6):
                raise InputError(f'작업표 {line}행: 조제 부피 합계가 맞지 않습니다.')
            blank = bool(re.fullmatch(r'S1-B\d+', row[1]))
            standard = re.fullmatch(r'S1-C(\d+)-(\d+)', row[1])
            if not blank and not standard:
                raise InputError(f'작업표 {line}행: S1 튜브ID 형식이 필요합니다.')
            if standard and float(standard.group(1)) != nominal:
                raise InputError(f'작업표 {line}행: 튜브ID와 농도가 다릅니다.')
            if blank and acid:
                raise InputError(f'작업표 {line}행: blank에 염산이 기재되어 있습니다.')
            rows.append(dict(sample_number=number, sample_id=row[1], source_row=line,
                role='blank' if blank else 'standard', no_hcl_control=acid == 0,
                nominal_uM=nominal, reading_uM=nominal * aliquot_uL / (aliquot_uL + indicator_uL),
                stock_mM=stock, hcl_uL=acid, extra_water_uL=water,
                replicate_id=int(standard.group(2)) if standard else None))
    except (UnicodeError, StopIteration, ValueError, IndexError) as exc:
        raise InputError('UTF-8 1단계 작업표의 [D] 순서·튜브ID·처리군·염산 열을 확인하세요.') from exc
    if not rows or len(rows) > 200 or len(rows) % 2:
        raise InputError('두 시료씩 촬영한 짝수 개의 작업표 행이 필요합니다(최대 200개).')
    if [r['sample_number'] for r in rows] != list(range(1, len(rows) + 1)):
        raise InputError('작업표 순서는 1부터 빠짐없이 증가해야 합니다.')
    if len({r['sample_id'] for r in rows}) != len(rows):
        raise InputError('작업표 튜브ID가 중복됩니다.')
    return rows


def safe_name(value):
    if not isinstance(value, str) or not value or Path(value).name != value or any(c in value for c in '\\/:\x00'):
        raise InputError('원본 파일명만 사용하세요. 경로는 사용할 수 없습니다.')
    if Path(value).suffix.lower() not in ('.jpg', '.jpeg', '.heic', '.heif'):
        raise InputError('JPEG/HEIF 원본 사진만 지원합니다.')
    if any(ord(c) < 32 for c in value) or value.endswith((' ', '.')) or re.fullmatch(r'(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])', Path(value).stem):
        raise InputError('운영체제에서 안전하게 보관할 수 없는 파일명입니다.')
    return value


def validate_plan(plan, sample_count):
    if plan.get('schema_version') != 1 or plan.get('dataset') != 'Colorimetric-CC':
        raise InputError('1단계는 Colorimetric-CC 탐색 전용입니다. Validation은 이 경로에서 처리하지 않습니다.')
    if plan.get('photo_order_confirmed') is not True:
        raise InputError('사진 순번과 작업표 순서의 좌우 대응을 먼저 확인하세요.')
    devices = plan.get('devices', [])
    if not 1 <= len(devices) <= 3 or len({d.get('id') for d in devices}) != len(devices):
        raise InputError('서로 다른 기기 1~3개를 등록하세요.')
    for device in devices:
        if not re.fullmatch(r'd[123]', device.get('id', '')):
            raise InputError('기기 ID는 d1/d2/d3입니다.')
        if not isinstance(device.get('name'), str) or not 1 <= len(device['name']) <= 80:
            raise InputError('기기 이름을 입력하세요.')
        photos = device.get('photos', [])
        if len(photos) != sample_count // 2 or [p.get('sequence') for p in photos] != list(range(1, len(photos) + 1)):
            raise InputError('기기마다 작업표 시료 수의 절반인 사진을 순서대로 등록하세요.')
        names = [safe_name(p.get('name')) for p in photos]
        if len({name.casefold() for name in names}) != len(names):
            raise InputError('기기 안에서 사진 파일명이 중복됩니다.')
        geometry = device.get('geometry', {})
        if geometry.get('reference_name') not in names:
            raise InputError('좌표를 지정한 원본 사진이 업로드 목록에 있어야 합니다.')
        corners, windows = np.asarray(geometry.get('chart_corners'), float), np.asarray(geometry.get('windows'), float)
        size = np.asarray(geometry.get('image_size'), float)
        if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise InputError('좌표 기준 사진의 실제 크기가 필요합니다.')
        if corners.shape != (4, 2) or windows.shape != (2, 4) or not np.isfinite(corners).all() or not np.isfinite(windows).all():
            raise InputError('색상표 네 모서리와 좌우 관찰 창 두 개의 좌표가 필요합니다.')
        if np.any(corners < 0) or np.any(corners >= size) or np.any(windows < 0) or np.any(windows[:, [0, 2]] > size[0]) or np.any(windows[:, [1, 3]] > size[1]):
            raise InputError('좌표가 원본 사진 밖에 있습니다.')
        if np.any(windows[:, 2:] <= windows[:, :2]) or windows[0, 0] >= windows[1, 0]:
            raise InputError('관찰 창은 왼쪽·오른쪽 순서의 유효한 사각형이어야 합니다.')
    if plan.get('reference_device', devices[0]['id']) not in {d['id'] for d in devices}:
        raise InputError('공통 기준 기기를 확인하세요.')
    if plan.get('reference_basis', 'relative_photo') not in ('relative_photo', 'measured_xyz'):
        raise InputError('색 기준은 공통 기준사진 또는 실측 XYZ입니다.')
    if plan.get('metric', 'b_star') not in ('b_star', 'log_RG', 'deltaA_G'):
        raise InputError('지원 지표: b*, log(R/G), ΔA G.')
    if plan.get('qc_statistic', 'mean') not in ('mean', 'max') or not 0 < float(plan.get('delta_e_limit', 5)) <= 20:
        raise InputError('ΔE00 평균/최댓값과 양수 한계를 확인하세요.')
    if type(plan.get('bootstrap_n', 1000)) is not int or not 1000 <= plan.get('bootstrap_n', 1000) <= 3000:
        raise InputError('부트스트랩은 1,000~3,000회입니다.')
    if type(plan.get('permutation_n', 1000)) is not int or not 1000 <= plan.get('permutation_n', 1000) <= 3000:
        raise InputError('기기 비교 재배열은 1,000~3,000회입니다.')
    return plan
