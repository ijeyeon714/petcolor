"""Read-only preparation checks for the real-capture input folder, without unblinding."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import csv
import math
from pathlib import Path

import pandas as pd
import yaml

from .config import InputError, REFERENCE_COLUMNS, load_reference, validate_photometry
from .matrix import MATRIX_FIELDS, validate_descriptor
from .slots import ROLES, parse_label, validate_log

DATASETS = {'pilot': 'composition', 'cc': 'Colorimetric-CC', 'timeseries': 'timeseries',
            'validation': 'Validation', 'lay': 'lay'}
PLACEHOLDERS = {'TBD', 'TODO'}
LOG_PLAN = ['image', 'slot', 'session_id', 'frame_id', 'sample_id', 'container_id',
            'role', 'label', 'burst_id', 'direction', 'operator', 'tube_lot', 'matrix_id',
            'dataset', 'synthetic']
LOG_MEASURED = ['mass_before_g', 'mass_after_g', 'buffer_added_at', 'incubator_position',
                'aliquot_at', 'indicator_added_at', 'captured_at', 'room_temperature_c']


def missing(value):
    return value is None or (isinstance(value, float) and not math.isfinite(value)) or (isinstance(value, str) and
                            (not value.strip() or value.strip().upper() in PLACEHOLDERS))


def require_value(condition):
    if not condition:
        raise ValueError('Invalid input value')


def leaves(value, prefix=''):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from leaves(child, f'{prefix}.{key}' if prefix else key)
    else:
        yield prefix, value


def unfinished(value, key=''):
    if isinstance(value, dict):
        if not value:
            yield key
        for name, child in value.items():
            yield from unfinished(child, f'{key}.{name}' if key else str(name))
    elif isinstance(value, list):
        if not value:
            yield key
        for index, child in enumerate(value):
            yield from unfinished(child, f'{key}[{index}]')
    elif missing(value):
        yield key


@dataclass(frozen=True)
class Issue:
    file: str
    field: str
    code: str
    message: str
    severity: str = 'error'
    row: int | None = None


class Check:
    def __init__(self, root, dataset, phase):
        self.root = Path(root).resolve()
        self.selected = list(DATASETS) if dataset == 'all' else [dataset]
        self.phase = phase
        self.issues = []
        self.files = set()
        self.configs, self.tables, self.sessions, self.logs = {}, {}, {}, {}
        self.fixture = {}
        self.synthetic_reference = False

    # Path hooks: the real-capture folder layout by default; web bundles map their own files.
    def config_relative(self, name):
        return f'config/photometry_{name}.yaml'

    def fixture_relative(self):
        return 'config/fixture_real.yaml'

    def session_relative(self, stem):
        return f'sessions/{stem}.yaml'

    def log_relative(self, stem):
        return f'logs/{stem}.csv'

    def label(self, path):
        path = Path(path).resolve()
        return path.relative_to(self.root).as_posix() if path.is_relative_to(self.root) else str(path)

    def add(self, path, field, code, message, severity='error', row=None):
        issue = Issue(self.label(path), field, code, message, severity, row)
        if issue not in self.issues:
            self.issues.append(issue)

    def readable(self, path, severity='error'):
        path = Path(path).resolve()
        if path.is_relative_to(self.root/'private'):
            self.add(path, '', 'PRIVATE_INPUT', '비공개 대응표를 다른 입력의 경로로 사용하지 마세요.')
            return False
        self.files.add(self.label(path))
        if not path.is_file():
            self.add(path, '', 'FILE_MISSING', '파일을 준비하고 경로를 확인하세요.', severity)
            return False
        return True

    def yaml(self, relative):
        path = self.root/relative
        if not self.readable(path):
            return {}
        try:
            data = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
            if not isinstance(data, dict):
                raise ValueError('YAML 최상위는 항목 이름과 값의 매핑이어야 합니다.')
            return data
        except (OSError, UnicodeError, ValueError, yaml.YAMLError) as exc:
            self.add(path, '', 'YAML_INVALID', f'YAML 구문을 수정하세요: {exc}')
            return {}

    def csv(self, relative, required, *, due=True, unique=(), numeric=(), dataset=None,
            matrix=None, optional=()):
        path = self.root/relative
        relative = self.label(path)
        severity = 'error' if due else 'deferred'
        if not self.readable(path, severity):
            return []
        rows, header = [], []
        try:
            with path.open(encoding='utf-8-sig', newline='') as stream:
                reader = csv.reader(stream, strict=True)
                header = next(reader, [])
                if not header or any(not name.strip() for name in header) or len(set(header)) != len(header):
                    self.add(path, 'header', 'CSV_HEADER', '비어 있거나 중복된 열 이름을 수정하세요.')
                    return []
                if any(name != name.strip() for name in header):
                    self.add(path, 'header', 'HEADER_WHITESPACE', '열 이름 앞뒤 공백을 제거하세요.')
                for column in set(required)-set(header):
                    self.add(path, column, 'COLUMN_MISSING', '기존 양식의 필수 열을 복원하세요.', severity)
                if any(name.strip().lower() == 'true_concentration' for name in header):
                    self.add(path, 'true_concentration', 'BLIND_TRUTH', '참값 열을 비공개 대응표로 분리하세요.')
                previous_line = reader.line_num
                for cells in reader:
                    line = previous_line+1
                    previous_line = reader.line_num
                    if len(cells) != len(header):
                        self.add(path, '', 'CSV_WIDTH', '헤더와 같은 수의 칸을 사용하세요.', row=line)
                        continue
                    rows.append(dict(zip(header, cells), _line=line))
        except (OSError, UnicodeError, csv.Error) as exc:
            self.add(path, '', 'CSV_INVALID', f'UTF-8 CSV 구문을 수정하세요: {exc}')
            return []
        self.tables[relative] = rows
        if not rows:
            self.add(path, '', 'ROWS_MISSING', '헤더 아래 실제 행을 채우세요.' if due else
                     '촬영 후 또는 해당 선택 단계에서 실제 행을 채우세요.', severity)
        for record in rows:
            for column in required:
                if missing(record.get(column)):
                    self.add(path, column, 'VALUE_MISSING', '빈칸/TBD를 실제 값으로 채우세요.', severity, record['_line'])
            for column, value in record.items():
                if column == '_line' or column not in header:
                    continue
                if value and value != value.strip():
                    self.add(path, column, 'VALUE_WHITESPACE', '값 앞뒤 공백을 제거하세요.', severity, record['_line'])
                if column not in required and column not in optional and value.strip().upper() in PLACEHOLDERS:
                    self.add(path, column, 'OPTIONAL_PENDING', '사용 여부를 정하고 필요한 경우 실제 값을 채우세요.', 'deferred', record['_line'])
            for column in numeric:
                if not missing(record.get(column)):
                    try:
                        if not math.isfinite(float(record[column])):
                            raise ValueError
                    except (ValueError, TypeError):
                        self.add(path, column, 'NUMBER_INVALID', '단위 없는 유한한 숫자로 입력하세요.', severity, record['_line'])
            if dataset and not missing(record.get('dataset')) and record['dataset'].lower() not in {v.lower() for v in dataset}:
                self.add(path, 'dataset', 'DATASET_MISMATCH', '이 입력에 허용된 dataset으로 원 자료를 연결하세요.', row=record['_line'])
            if 'synthetic' in header and not missing(record.get('synthetic')) and record['synthetic'].lower() != 'false':
                self.add(path, 'synthetic', 'SYNTHETIC_INPUT', '실물 입력에는 synthetic=false를 기록하세요.', row=record['_line'])
            if matrix is not None and not missing(record.get('matrix_id')) and record['matrix_id'] not in matrix:
                self.add(path, 'matrix_id', 'MATRIX_UNKNOWN', '설정 matrix.descriptors에 같은 ID를 정의하세요.', severity, record['_line'])
            if record.get('qc_status', '').lower() in ('reject', 'rejected', 'fail'):
                self.add(path, 'qc_status', 'REJECTED_INPUT', '기각 기록은 보존하고 정량 입력은 재측정 자료로 준비하세요.', severity, record['_line'])
        for keys in unique:
            counts = Counter(tuple(row.get(k, '') for k in keys) for row in rows)
            for row in rows:
                if counts[tuple(row.get(k, '') for k in keys)] > 1:
                    self.add(path, ','.join(keys), 'ID_DUPLICATE', '같은 독립 관측의 중복 또는 ID 충돌을 수정하세요.', severity, row['_line'])
        return rows

    def config(self, name):
        relative = self.config_relative(name)
        path = self.root/relative
        conf = self.yaml(relative)
        self.configs[name] = conf
        if not conf:
            return
        sections = ('input', 'acquisition', 'illumination', 'matrix', 'chart', 'capture_log',
                    'calibration', 'tubes', 'qc', 'metrics', 'darkflat', 'roi', 'colormodel')
        invalid = [key for key in sections if not isinstance(conf.get(key), dict)]
        if invalid:
            for key in invalid:
                self.add(path, key, 'CONFIG_SECTION', '원 설정의 필수 매핑 블록을 복원하세요.')
            self.configs[name] = {}
            return
        options = conf['calibration']
        if (options.get('x_basis') not in ('nominal', 'hplc') or
                not isinstance(options.get('baseline_column'), str) or
                not isinstance(options.get('buffer_correction', {}), dict) or
                any(not isinstance(options.get(key), list) or
                    not options[key] or not all(isinstance(v, str) for v in options[key])
                    for key in ('trajectory_columns', 'alternative_columns'))):
            self.add(path, 'calibration', 'CONFIG_SECTION', '명목/HPLC 축과 특징 열 이름·목록을 원 형식으로 복원하세요.')
            self.configs[name] = {}
            return
        for key in ('phone', 'app', 'app_version', 'iso', 'shutter', 'focus', 'white_balance',
                    'exposure_mode', 'N_sec', 'lighting', 'fixture', 'chart', 'indicator'):
            if key not in conf['acquisition']:
                self.add(path, 'acquisition.'+key, 'KEY_MISSING', '필수 촬영 조건 항목을 복원하세요.')
        for field in unfinished(conf):
            active = field.startswith(('acquisition.', 'illumination.', 'matrix.'))
            active |= field in ('chart.product', 'chart.reference_csv', 'capture_log.experiment_codes', 'capture_log.condition_codes')
            if self.phase == 'analysis':
                active |= field.startswith(('linearize.', 'chart.', 'colormodel.', 'metrics.',
                                            'roi.', 'tubes.', 'qc.', 'calibration.'))
                active |= name == 'timeseries' and field.startswith('degradation.')
            if (field == 'capture_log.label_year' or field.endswith('indicator_patch_ids') or
                    (field == 'tubes.profile_incident_rgb' and not conf.get('tubes', {}).get('profile_enabled')) or
                    (field.startswith('darkflat.') and not conf.get('darkflat', {}).get('enabled'))):
                active = False
            if name == 'pilot' and field == 'acquisition.N_sec':
                active = False
            self.add(path, field, 'YAML_UNFINISHED',
                     ('실제 값 또는 확인한 설정으로 채우세요.' if active else '해당 분석/선택 단계에서 필요 여부를 확인해 채우세요.'),
                     'error' if active else 'deferred')
        expected = dict(format='jpeg_heif', bit_depth=8, synthetic=False, dataset=DATASETS[name])
        if conf.get('input') != expected:
            self.add(path, 'input', 'INPUT_MODE', f'실물 JPEG/HEIF 및 dataset={DATASETS[name]} 설정을 확인하세요.')
        try:
            validate_photometry(conf)
        except (InputError, TypeError, ValueError, AttributeError) as exc:
            self.add(path, '', 'CONFIG_INVALID', f'설정 형식과 지원 옵션을 확인하세요: {exc}')
        descriptors = conf.get('matrix', {}).get('descriptors', {})
        if not isinstance(descriptors, dict):
            self.add(path, 'matrix.descriptors', 'MATRIX_CATALOG', 'ID별 매트릭스 기술자를 매핑으로 기록하세요.')
            conf['matrix']['descriptors'] = {}
            descriptors = {}
        if isinstance(descriptors, dict):
            for key, descriptor in descriptors.items():
                for column in MATRIX_FIELDS:
                    if not isinstance(descriptor, dict) or column not in descriptor:
                        self.add(path, f'matrix.descriptors.{key}.{column}', 'KEY_MISSING', '매트릭스 기술자를 명시하세요.')
                if not list(unfinished(descriptor)):
                    try:
                        validate_descriptor(descriptor)
                    except InputError as exc:
                        self.add(path, f'matrix.descriptors.{key}', 'MATRIX_INVALID', str(exc))
        if conf.get('matrix', {}).get('negative_control_receives_storage_buffer') is not True:
            self.add(path, 'matrix.negative_control_receives_storage_buffer', 'NEGATIVE_MATRIX', '동일 보관 버퍼를 받는 음성군 설정을 기록하세요.')
        standard = conf.get('calibration', {}).get('standard_matrix_id')
        if not missing(standard) and (not isinstance(standard, str) or standard not in descriptors):
            self.add(path, 'calibration.standard_matrix_id', 'MATRIX_UNKNOWN', '등록된 매트릭스 ID를 선택하세요.')
        correction = conf['calibration'].get('buffer_correction', {})
        if correction.get('enabled') and missing(correction.get('constant_tolerance')):
            self.add(path, 'calibration.buffer_correction.constant_tolerance', 'VALUE_MISSING',
                     '버퍼 중첩 결과로 검증한 상수 보정 허용오차를 기록하세요.',
                     'error' if self.phase == 'analysis' else 'deferred')
        if self.phase == 'analysis':
            if conf.get('frozen') is not True:
                self.add(path, 'frozen', 'NOT_FROZEN', '최종 분석에는 별도의 두 단계 동결 검사를 통과해야 합니다. CC/파일럿 탐색과 구분하세요.', 'warning')
            for key in ('tubes', 'qc'):
                if conf.get(key, {}).get('thresholds_validated') is not True:
                    self.add(path, f'{key}.thresholds_validated', 'QC_NOT_VALIDATED', '실물 검증·승인 여부를 확인하세요. 검사 명령은 이를 승인하지 않습니다.', 'warning')

    def geometry(self):
        path = self.root/self.fixture_relative()
        self.fixture = self.yaml(self.fixture_relative())
        fx = self.fixture
        plate_used = any(conf.get('calibration', {}).get('buffer_correction', {}).get('enabled')
                         for conf in self.configs.values())
        for field in unfinished(fx):
            self.add(path, field, 'GEOMETRY_UNFINISHED', '실제 영상 좌표·치수·마커 정보를 채우세요.',
                     'deferred' if field.startswith('plate.') and not plate_used else 'error')
        if fx.get('synthetic_geometry') is not False:
            self.add(path, 'synthetic_geometry', 'SYNTHETIC_GEOMETRY', '실측한 geometry를 사용하고 false로 기록하세요.')
        if not fx or any(not field.startswith('plate.') or plate_used for field in unfinished(fx)):
            return
        try:
            width, height = fx['canvas']['width'], fx['canvas']['height']
            require_value(type(width) is int and type(height) is int and min(width, height) > 0)
            ids = [str(slot['id']) for slot in fx['slots']]
            require_value(ids and len(set(ids)) == len(ids))
            for slot in fx['slots']:
                x0, y0, x1, y1 = slot['window']
                require_value(all(type(v) is int for v in slot['window']))
                require_value(0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height)
            require_value(len(fx['aruco']['ids']) == len(set(fx['aruco']['ids'])) == 4)
            require_value(len(fx['aruco']['centers']) == 4)
            require_value(all(type(v) is int and v >= 0 for v in fx['aruco']['ids']))
            for x, y in fx['aruco']['centers']:
                require_value(math.isfinite(float(x)) and math.isfinite(float(y)))
                require_value(0 <= x < width and 0 <= y < height)
            require_value(float(fx['aruco']['marker_size']) > 0)
            for key in (('chart', 'plate') if plate_used else ('chart',)):
                require_value(all(type(fx[key][v]) is int and fx[key][v] > 0 for v in ('rows', 'cols')))
                for field in ('origin_center', 'pitch', *(['patch_size'] if key == 'chart' else [])):
                    require_value(len(fx[key][field]) == 2)
                    require_value(all(math.isfinite(float(v)) and float(v) >= 0 for v in fx[key][field]))
        except (KeyError, TypeError, ValueError):
            self.add(path, '', 'GEOMETRY_INVALID', '양의 영상/격자 크기·중복 없는 마커/슬롯·영상 안의 정수 창 좌표를 확인하세요.')

    def reference(self, name):
        conf = self.configs.get(name, {})
        value = conf.get('chart', {}).get('reference_csv')
        if missing(value):
            return
        path = ((self.root/self.config_relative(name)).parent/str(value)).resolve()
        rows = self.csv(path, REFERENCE_COLUMNS, numeric=['X', 'Y', 'Z'])
        if not rows or any(missing(row.get(k)) for row in rows for k in REFERENCE_COLUMNS):
            return
        try:
            chart = self.fixture.get('chart', {})
            count = chart['rows']*chart['cols']
            if type(count) is int:
                load_reference(path, self.synthetic_reference, count)  # Existing file only: never creates a template.
                if conf.get('colormodel', {}).get('model') == 'M3' and count != 140:
                    self.add(self.root/self.config_relative(name), 'colormodel.model', 'M3_PATCH_COUNT',
                             'M3는 140패치에서만 사용합니다. 실제 색상표에 맞는 모델을 선택하세요.')
        except (InputError, KeyError, TypeError, ValueError) as exc:
            self.add(path, '', 'REFERENCE_INVALID', f'실물 색상표 기준값·출처·패치 순서를 확인하세요: {exc}')

    def image_path(self, owner, value, field, row=None):
        try:
            path = (owner.parent/value).resolve()
        except (OSError, ValueError):
            self.add(owner, field, 'PATH_INVALID', '운영체제에서 사용할 수 있는 파일 경로를 입력하세요.', row=row)
            return owner.parent/'__invalid_image_path__'
        if not path.parent.is_dir():
            self.add(owner, field, 'PATH_PARENT_MISSING', '이미지 경로의 저장 폴더가 없습니다. 상대 경로 기준을 확인하세요.', row=row)
        elif not path.is_file():
            self.add(owner, field, 'IMAGE_MISSING', '해당 원본 이미지가 아직 없습니다.',
                     'error' if self.phase == 'analysis' else 'warning', row)
        return path

    def session_log(self, stem, name):
        path = self.root/self.session_relative(stem)
        data = self.yaml(self.session_relative(stem))
        self.sessions[stem] = data
        for field in ('session_id', 'images'):
            if field not in data or missing(data[field]) or data[field] == []:
                self.add(path, field, 'SESSION_UNFINISHED', '실제 세션 ID와 예정 이미지 목록을 채우세요.')
        if data.get('synthetic') is not False or data.get('input_format') != 'jpeg_heif':
            self.add(path, 'synthetic/input_format', 'SESSION_MODE', '실물 JPEG/HEIF 세션으로 기록하세요.')
        paths = []
        darkflat = self.configs.get(name, {}).get('darkflat', {})
        for group in ('images', 'dark', 'flat'):
            names = data.get(group, [])
            if not isinstance(names, list):
                self.add(path, group, 'PATH_LIST', '경로를 YAML 목록으로 기록하세요.')
                continue
            for i, value in enumerate(names):
                field = f'{group}[{i}]'
                if not isinstance(value, str) or missing(value):
                    self.add(path, field, 'PATH_UNFINISHED', '실제 이미지 경로를 채우세요.')
                else:
                    paths.append(self.image_path(path, value, field))
            if darkflat.get('enabled') and group in ('dark', 'flat') and len(names) != self.configs[name].get('burst_n'):
                self.add(path, group, 'DARKFLAT_COUNT', '동일 조건의 burst_n장 보정 사진을 각각 준비하세요.')
        if len(paths) != len(set(paths)):
            self.add(path, 'images/dark/flat', 'IMAGE_REUSED', '같은 파일을 중복 또는 보정/시료에 재사용하지 마세요.')
        if bool(data.get('dark')) != bool(data.get('flat')):
            self.add(path, 'dark/flat', 'DARKFLAT_PAIR', 'dark와 flat 목록을 함께 준비하세요.')
        if darkflat.get('enabled') and data.get('jpeg_response_locked') is not True:
            self.add(path, 'jpeg_response_locked', 'RESPONSE_UNLOCKED', '동일 JPEG 처리 응답의 잠금을 확인하세요.')
        log = self.log_relative(stem)
        conf = self.configs.get(name, {})
        required = LOG_PLAN + (LOG_MEASURED if self.phase == 'analysis' else [])
        records = self.csv(log, required, unique=[('image', 'slot'), ('image', 'container_id')],
                           dataset=[DATASETS[name]], matrix=conf.get('matrix', {}).get('descriptors', {}),
                           optional=['notes', 'sample_temperature_c', 'enzyme_added_at', *LOG_MEASURED])
        self.logs[stem] = records
        actual_pairs, resolved_images = set(), set()
        log_path = self.root/log
        for record in records:
            line = record['_line']
            if record.get('role') not in ROLES and not missing(record.get('role')):
                self.add(log_path, 'role', 'ROLE_UNKNOWN', '정의된 튜브 역할을 사용하세요.', row=line)
            if record.get('session_id') != data.get('session_id') and not missing(record.get('session_id')):
                self.add(log_path, 'session_id', 'SESSION_LINK', '세션 YAML과 같은 ID를 기록하세요.', row=line)
            if not missing(record.get('label')):
                try:
                    parse_label(record['label'], conf.get('capture_log', {}))
                except (InputError, TypeError, ValueError) as exc:
                    self.add(log_path, 'label', 'LABEL_INVALID', f'라벨 형식·코드 사전·연도를 확인하세요: {exc}', row=line)
            if not missing(record.get('image')):
                image = self.image_path(log_path, record['image'], 'image', line)
                from .acquisition import parse_capture_filename
                try:
                    identity = parse_capture_filename(record['image'])
                    if (record.get('session_id') != identity['session_id'] or
                            record.get('frame_id') != identity['frame_id']):
                        self.add(log_path, 'session_id,frame_id', 'FILENAME_LINK', '파일명과 로그의 세션/프레임 번호를 맞추세요.', row=line)
                except InputError as exc:
                    self.add(log_path, 'image', 'FILENAME_INVALID', f'원본 파일명 규칙을 확인하세요: {exc}', row=line)
                resolved_images.add(image)
                pair = (image, record.get('slot'))
                if pair in actual_pairs:
                    self.add(log_path, 'image,slot', 'IMAGE_ALIAS_DUPLICATE', '상대 경로가 달라도 같은 이미지/슬롯은 한 번만 기록하세요.', row=line)
                actual_pairs.add(pair)
        names = data.get('images', [])
        if isinstance(names, list) and all(isinstance(v, str) and not missing(v) for v in names):
            expected_images = {(path.parent/v).resolve() for v in names}
            if records and expected_images != resolved_images:
                self.add(log_path, 'image', 'IMAGE_LINK', '세션 images와 로그 image의 실제 파일 경로 집합을 맞추세요.')
            slots = self.fixture.get('slots', [])
            if isinstance(slots, list) and all(isinstance(s, dict) and 'id' in s for s in slots):
                expected = {(image, str(slot['id'])) for image in expected_images for slot in slots}
                if records and expected != actual_pairs:
                    self.add(log_path, 'image,slot', 'SLOT_COVERAGE', '모든 예정 이미지×fixture 슬롯을 정확히 한 번씩 연결하세요.')
        if records and self.phase == 'analysis':
            table = pd.DataFrame(records).drop(columns='_line')
            try:
                validate_log(table, conf.get('capture_log', {}))
                from .result_report import validated_capture_log
                validated_capture_log(table)
            except (InputError, KeyError, TypeError, ValueError) as exc:
                self.add(log_path, '', 'LOG_INVALID', f'실제 시각·질량·온도·튜브 사건을 확인하세요: {exc}')
            groups = defaultdict(list)
            for record in records:
                groups[(record.get('sample_id'), record.get('burst_id'), record.get('direction'))].append(record)
            for key, group in groups.items():
                if len(group) != conf.get('burst_n'):
                    self.add(log_path, 'sample_id,burst_id,direction', 'BURST_COUNT', '각 시료·burst·방향에 burst_n개 프레임을 연결하세요.', row=group[0]['_line'])
            directions = defaultdict(set)
            for sample, burst, direction in groups:
                directions[(sample, burst)].add(direction)
            if any(len(values) != (3 if conf.get('tubes', {}).get('rotation_enabled') else 1) for values in directions.values()):
                self.add(log_path, 'direction', 'ROTATION_COUNT', '회전 사용 여부에 맞춰 1방향 또는 3방향을 기록하세요.')
        elif records:
            self.add(log_path, 'captured_at/실측값', 'AFTER_CAPTURE', '첨가/촬영 시각·질량·온도와 완전한 burst는 촬영 후 모드에서 다시 검사하세요.', 'deferred')

    def foreign(self, source, source_key, target, target_key):
        rows, other = self.tables.get(source, []), self.tables.get(target, [])
        if not other:
            return
        allowed = {row.get(target_key) for row in other}
        for row in rows:
            value = row.get(source_key)
            if not missing(value) and value not in allowed:
                self.add(self.root/source, source_key, 'FOREIGN_KEY', f'{target}의 {target_key}와 연결하세요.', row=row['_line'])

    def chemistry(self):
        due = self.phase == 'analysis'
        need_training = 'cc' in self.selected or (due and any(v != 'pilot' for v in self.selected))
        owner = 'cc' if 'cc' in self.configs else next(iter(self.configs), 'pilot')
        conf = self.configs.get(owner, {})
        options = conf.get('calibration', {})
        from .calibration_report import primary_feature_columns
        try:
            primary = primary_feature_columns(conf)
            features = list(dict.fromkeys([*primary, options['baseline_column'], *options['alternative_columns']]))
        except (InputError, KeyError, TypeError):
            primary, features = [], []
        levels = self.csv('calibration/concentrations.csv', ['concentration_id', options.get('x_basis', 'nominal')],
                          due=need_training, unique=[('concentration_id',)], numeric=[options.get('x_basis', 'nominal')])
        mapping = self.csv('calibration/cc_map.csv', ['sample_id', 'concentration_id'],
                           due='cc' in self.selected, unique=[('sample_id',)])
        self.foreign('calibration/cc_map.csv', 'concentration_id', 'calibration/concentrations.csv', 'concentration_id')
        training_meta = ['frame_id', 'session_id', 'matrix_id', 'dataset', 'synthetic']
        matrices = conf.get('matrix', {}).get('descriptors', {})
        cal = self.csv('calibration/cc_observations.csv', ['observation_id', 'concentration_id', *training_meta, *features],
                       due=due and need_training, unique=[('observation_id',)], numeric=features,
                       dataset=['calibration', 'Colorimetric-CC'], matrix=matrices)
        blank = self.csv('calibration/blank.csv', ['blank_id', *training_meta, *primary],
                         due=due and need_training, unique=[('blank_id',)], numeric=primary,
                         dataset=['calibration', 'Colorimetric-CC'], matrix=matrices)
        self.foreign('calibration/cc_observations.csv', 'concentration_id', 'calibration/concentrations.csv', 'concentration_id')
        standards = {row['sample_id'] for stem, rows in self.logs.items() if stem == 'cc' or stem.startswith('cc_')
                     for row in rows if row.get('role') == 'standard' and not missing(row.get('sample_id'))}
        if mapping and standards and {r.get('sample_id') for r in mapping} != standards:
            self.add(self.root/'calibration/cc_map.csv', 'sample_id', 'STANDARD_LINK', 'CC 표준 튜브 전체와 농도 맵 ID를 일대일로 맞추세요.')
        if levels:
            try:
                numbers = [float(r[options.get('x_basis', 'nominal')]) for r in levels]
                require_value(all(math.isfinite(v) and v >= 0 for v in numbers))
                require_value(len(set(numbers)) == len(numbers))
                if need_training and (0 not in numbers or len(numbers) < (6 if 'cc' in self.selected else 4)):
                    self.add(self.root/'calibration/concentrations.csv', options.get('x_basis', 'nominal'), 'LEVELS_INVALID',
                             '촬영 전에 0 농도와 필요한 농도 수준을 계획하세요. V7은 6개, 일반 검량은 최소 4개가 필요합니다.')
            except (ValueError, KeyError):
                self.add(self.root/'calibration/concentrations.csv', options.get('x_basis', 'nominal'), 'LEVEL_VALUES', '서로 다른 유한한 비음수 농도를 기록하세요.')
        if due and need_training:
            if blank and len(blank) < 20:
                self.add(self.root/'calibration/blank.csv', 'blank_id', 'BLANK_COUNT', '독립 blank를 20개 이상 준비하세요.')
            if levels:
                try:
                    numbers = [float(r[options.get('x_basis', 'nominal')]) for r in levels]
                    require_value(all(math.isfinite(v) and v >= 0 for v in numbers) and 0 in numbers)
                    require_value(len(set(numbers)) == len(numbers) and len(numbers) >= 4)
                except (ValueError, KeyError):
                    self.add(self.root/'calibration/concentrations.csv', options.get('x_basis', 'nominal'), 'LEVELS_INVALID', '0을 포함하는 서로 다른 비음수 농도 4개 이상을 준비하세요. V7은 6개 이상이 필요합니다.')
            counts = Counter(row.get('concentration_id') for row in cal)
            if cal and (set(counts) != {row.get('concentration_id') for row in levels} or min(counts.values()) < 2):
                self.add(self.root/'calibration/cc_observations.csv', 'concentration_id', 'REPLICATES_MISSING', '모든 농도에 독립 반복 2개 이상을 연결하세요.')
        for name in self.selected:
            if name in ('pilot', 'cc'):
                continue
            conf = self.configs.get(name, {})
            try:
                primary = primary_feature_columns(conf)
                options = conf['calibration']
                features = list(dict.fromkeys([*primary, options['baseline_column'], *options['alternative_columns']]))
            except (InputError, KeyError, TypeError):
                continue
            relative = f'calibration/samples_{name}.csv'
            noise = [f'{key}_reposition_sd' for key in primary]
            rows = self.csv(relative, ['sample_id', *training_meta, *features, 'reposition_n', 'reposition_sd_source', *noise],
                            due=due, unique=[('sample_id',)], numeric=[*features, 'reposition_n', *noise],
                            dataset=[DATASETS[name]], matrix=conf.get('matrix', {}).get('descriptors', {}))
            if rows and due:
                from .calibration_report import repositioning_covariance
                try:
                    repositioning_covariance(pd.DataFrame(rows), primary)
                except (InputError, KeyError, TypeError, ValueError) as exc:
                    self.add(self.root/relative, 'reposition_cov', 'REPOSITION_COVARIANCE', f'재배치 SD/공분산 입력을 확인하세요: {exc}')
                for row in rows:
                    try:
                        number = float(row['reposition_n'])
                        require_value(math.isfinite(number) and number >= 2 and number.is_integer())
                        require_value(row['reposition_sd_source'] == 'independent_repositioning')
                        require_value(all(float(row[key]) >= 0 for key in noise))
                    except (KeyError, ValueError):
                        self.add(self.root/relative, 'reposition_n/reposition_sd', 'REPOSITION_INVALID', '독립 재배치 n≥2·출처·비음수 SD를 기록하세요. burst SD/화소 SE를 대신 쓰지 마세요.', row=row['_line'])
                samples = {r.get('sample_id') for stem, group in self.logs.items() if stem == name or stem.startswith(name+'_')
                           for r in group if r.get('role') == 'sample'}
                present = {r.get('sample_id') for r in rows}
                if samples and present-samples:
                    self.add(self.root/relative, 'sample_id', 'SAMPLE_LINK', '촬영 로그에 있는 sample 튜브 ID를 연결하세요.')
                if samples-present:
                    self.add(self.root/relative, 'sample_id', 'SAMPLE_NOT_PREDICTED', '특징이 없는 시료를 확인하세요. 기각 시료 제외의 적격성은 최종 QC 보고서가 판정합니다.', 'warning')

    def auxiliary(self):
        due = self.phase == 'analysis'
        for name in self.selected:
            if name != 'pilot':
                self.csv(f'qc/reference_{name}.csv', ['session_id', 'source_session_id', 'reference_id', 'phase',
                         'replicate_id', 'metric', 'value', 'captured_at'], due=False, numeric=['value'])
        if 'pilot' in self.selected:
            for relative, columns, numeric in (
                ('pilot/co2_drift.csv', ['time_h', 'container_id', 'role', 'metric', 'value', 'unit', 'dataset', 'synthetic'], ['time_h', 'value']),
                ('pilot/gate_pilot.csv', ['metric', 'expected_signal', 'unit', 'dataset', 'synthetic'], ['expected_signal']),
                ('pilot/time_color.csv', ['time_s', 'frame_id', 'container_id', 'metric', 'value', 'unit', 'dataset', 'synthetic'], ['time_s', 'value']),
                ('pilot/time_color_blank.csv', ['blank_id', 'metric', 'value', 'unit', 'dataset', 'synthetic'], ['value']),
            ):
                self.csv(relative, columns, due=False, numeric=numeric, dataset=['composition'])
        if 'timeseries' in self.selected:
            from .degradation import PARAMETERS
            columns = ['sample_id', *[key+suffix for key in PARAMETERS for suffix in ('', '_sd')]]
            relative = 'analysis/degradation_timeseries.csv'
            rows = self.csv(relative, columns, due=due, unique=[('sample_id',)], numeric=columns[1:],
                            optional=['reference_sample_id', *[key+'_group' for key in PARAMETERS]])
            self.foreign(relative, 'sample_id', 'calibration/samples_timeseries.csv', 'sample_id')
            for row in rows:
                if not missing(row.get('reference_sample_id')):
                    allowed = {r.get('sample_id') for r in self.tables.get('calibration/samples_timeseries.csv', [])}
                    if allowed and row['reference_sample_id'] not in allowed:
                        self.add(self.root/relative, 'reference_sample_id', 'REFERENCE_LINK', '같은 검량 배치에 포함된 참조 ID를 연결하세요.', row=row['_line'])
                for key in PARAMETERS:
                    try:
                        if float(row[key]) <= 0 or float(row[key+'_sd']) < 0:
                            self.add(self.root/relative, key, 'PHYSICAL_INPUT', '평균은 양수, SD는 0 이상으로 기록하세요.', 'error' if due else 'deferred', row['_line'])
                    except (KeyError, ValueError):
                        pass
        if 'validation' in self.selected:
            for relative, columns, numeric in (
                ('analysis/agreement_pairs_validation.csv', ['comparison_id', 'sample_id', 'method_x', 'method_y', 'unit_x', 'unit_y', 'x', 'y', 'status_x', 'status_y', 'qc_x', 'qc_y', 'operator_x', 'operator_y', 'dataset', 'synthetic'], []),
                ('analysis/agreement_replicates_validation.csv', ['method_id', 'concentration_id', 'unit', 'session_id', 'replicate_id', 'value', 'status', 'qc_status', 'dataset', 'synthetic'], []),
                ('analysis/species_validation.csv', ['sample_id', 'tpa', 'mhet', 'bhet', 'unit_tpa', 'unit_mhet', 'unit_bhet', 'status_tpa', 'status_mhet', 'status_bhet', 'qc_status', 'dataset', 'synthetic'], []),
            ):
                self.csv(relative, columns, due=False, numeric=numeric, dataset=['Validation'])
        correction = any(conf.get('calibration', {}).get('buffer_correction', {}).get('enabled') for conf in self.configs.values())
        self.csv('buffer/plate.csv', ['well', 'buffer_type', 'pH', 'replicate_id'], due=bool(correction),
                 unique=[('well',), ('buffer_type', 'pH', 'replicate_id')], numeric=['pH'])
        self.csv('buffer/overlap.csv', ['pH', 'buffer_type', 'replicate_id'], due=bool(correction and due), numeric=['pH'])

    def links(self):
        """Compare public metadata only; never infer identity from filenames or read truth."""
        for relative, records in self.tables.items():
            if relative == 'calibration/cc_observations.csv' or relative == 'calibration/blank.csv':
                name = 'cc'
            elif relative.startswith('calibration/samples_'):
                name = Path(relative).stem.removeprefix('samples_')
            else:
                continue
            group = [row for stem, rows in self.logs.items() if stem == name or stem.startswith(name+'_') for row in rows]
            known = {(row.get('session_id'), row.get('frame_id')) for row in group}
            for record in records:
                if known and (record.get('session_id'), record.get('frame_id')) not in known:
                    self.add(self.root/relative, 'session_id,frame_id', 'FRAME_LINK',
                             '같은 원본 로그의 세션/프레임에 연결하세요. 추가 세션 로그도 함께 준비하세요.', row=record['_line'])
                if name != 'cc' and group:
                    matched = [row for row in group if row.get('sample_id') == record.get('sample_id')]
                    if matched and any(row.get('matrix_id') != record.get('matrix_id') for row in matched):
                        self.add(self.root/relative, 'matrix_id', 'SAMPLE_MATRIX_LINK', '해당 시료의 촬영 로그와 같은 매트릭스 ID를 기록하세요.', row=record['_line'])
        baseline = self.configs.get('cc')
        if baseline:
            keys = ('colormodel', 'metrics', 'roi', 'tubes', 'differencing', 'linearize', 'calibration')
            for name, conf in self.configs.items():
                if name in ('cc', 'pilot'):
                    continue
                for key in keys:
                    left, right = dict(leaves(baseline.get(key))), dict(leaves(conf.get(key)))
                    for field in left.keys() & right.keys():
                        if not list(unfinished(left[field])) and not list(unfinished(right[field])) and left[field] != right[field]:
                            self.add(self.root/f'config/photometry_{name}.yaml', f'{key}.{field}', 'RECIPE_MISMATCH',
                                     'CC에서 선택한 동일한 분석 조건으로 맞추세요. dataset만 용도별로 구분합니다.',
                                     'error' if self.phase == 'analysis' else 'warning')

    def run(self):
        context = list(self.selected)
        if self.phase == 'analysis' and any(name != 'pilot' for name in context) and 'cc' not in context:
            context.append('cc')
        for name in context:
            self.config(name)
        self.geometry()
        for name in context:
            self.reference(name)
            self.session_log(name, name)
            stems = {path.stem for folder, extension in [('sessions', '*.yaml'), ('logs', '*.csv')]
                     for path in (self.root/folder).glob(name+'_'+extension)}
            for stem in sorted(stems):
                self.session_log(stem, name)
        self.chemistry()
        self.auxiliary()
        self.links()
        counts = Counter(issue.severity for issue in self.issues)
        return dict(root=str(self.root), dataset=self.selected, phase=self.phase,
                    status='needs_input' if counts['error'] else 'ok', checked_files=sorted(self.files),
                    counts={key:counts[key] for key in ('error', 'warning', 'deferred')},
                    issues=[asdict(v) for v in sorted(self.issues, key=lambda v:(v.file, v.row or 0, v.field, v.code))],
                    limitations=['입력 구조 검사이며 실제 촬영 성능·QC 승인·독립성·검량 성능을 판정하지 않습니다.',
                                 '이미지 화소와 비공개 맹검 대응표를 읽지 않으며 파일을 수정하거나 동결하지 않습니다.'])


def check_inputs(root, dataset='all', phase='capture'):
    if dataset not in (*DATASETS, 'all') or phase not in ('capture', 'analysis'):
        raise InputError('dataset은 all/pilot/cc/timeseries/validation/lay, phase는 capture/analysis입니다.')
    if not Path(root).is_dir():
        raise InputError('실물 입력 폴더가 없습니다. --root 경로를 확인하세요.')
    return Check(root, dataset, phase).run()


def render_text(report):
    counts = report['counts']
    lines = [f"입력 점검: {report['status']} / 단계={report['phase']}",
             f"필수 오류 {counts['error']} · 경고 {counts['warning']} · 이후/선택 단계 {counts['deferred']}"]
    grouped = defaultdict(list)
    for issue in report['issues']:
        grouped[issue['file']].append(issue)
    names = {'error':'필수', 'warning':'경고', 'deferred':'이후/선택'}
    for file in sorted(grouped):
        lines.append(f'\n{file}')
        for issue in grouped[file]:
            where = f"행 {issue['row']}, " if issue['row'] is not None else ''
            lines.append(f"  [{names[issue['severity']]}] {where}{issue['field'] or '파일'}: {issue['message']} ({issue['code']})")
    if not grouped:
        lines.append('요청한 범위에서 입력 구조 오류가 없습니다.')
    lines.extend(['', *report['limitations']])
    return '\n'.join(lines)
