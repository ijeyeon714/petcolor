"""Read-only preparation checks for web input packages before an analysis job.

The checks reuse the real-capture preflight rules (``preflight.Check``) and the
``bundle.json`` contract of ``web_bridge.run_bundle``. Nothing here decodes
pixels, fits calibration, fills a value, renames a photo or relaxes the
freeze/Validation guards. Passing these checks is not scientific approval.
"""
import csv
from collections import Counter
from dataclasses import asdict
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import zipfile

import pandas as pd

from .config import InputError, load_settings, validate_photometry
from .preflight import DATASETS, Check, missing

WEB_DATASETS = ('timeseries', 'validation', 'lay')
PHASES = ('capture', 'analysis')
PHOTO_SUFFIXES = {'.jpg', '.jpeg', '.heic', '.heif'}
MANIFEST_FILES = ('config', 'fixture', 'session', 'capture_log', 'calibration_data',
                  'concentrations', 'blank', 'repositioning')
OPTIONAL_FILES = ('reference_data', 'buffer_overlap')
# Unsafe archives and synthetic/real mixing cannot even be stored as a draft.
BLOCKING = {'ZIP_REJECTED', 'MANIFEST_INVALID', 'MANIFEST_PATH', 'PRIVATE_INPUT', 'BLIND_TRUTH',
            'SYNTHETIC_FLAG_MIXED', 'SYNTHETIC_INPUT', 'SYNTHETIC_GEOMETRY',
            'SYNTHETIC_PACKAGE_FOREIGN_PHOTO', 'DEMO_PHOTO_IN_REAL_PACKAGE'}
# Inconsistent links are fixed by correcting records, not by filling blanks.
CONFLICT = {'ID_DUPLICATE', 'IMAGE_ALIAS_DUPLICATE', 'IMAGE_REUSED', 'SESSION_LINK', 'FILENAME_LINK',
            'FILENAME_INVALID', 'IMAGE_LINK', 'SLOT_COVERAGE', 'FOREIGN_KEY', 'MATRIX_UNKNOWN',
            'SAMPLE_MATRIX_LINK', 'DATASET_MISMATCH', 'INPUT_MODE', 'SESSION_MODE', 'CSV_HEADER',
            'CSV_WIDTH', 'CSV_INVALID', 'YAML_INVALID', 'NUMBER_INVALID', 'ROLE_UNKNOWN', 'PATH_INVALID',
            'PATH_OUTSIDE', 'PHOTO_NOT_IN_SESSION', 'PHOTO_DUPLICATE', 'PHOTO_CONTENT_DUPLICATE',
            'PHOTO_TYPE', 'SESSION_NAME_DUPLICATE', 'REPOSITION_INVALID', 'REPOSITION_COVARIANCE',
            'EXAMPLE_PACKAGE', 'LABEL_INVALID', 'BURST_COUNT', 'ROTATION_COUNT', 'CONFIG_SECTION',
            'HEADER_WHITESPACE', 'VALUE_WHITESPACE', 'LEVEL_VALUES', 'REJECTED_INPUT'}
# The demo log/config predate the real-capture columns; synthetic packages are judged
# by their own consistent synthetic flags and by the run-time synthetic gate instead.
SYNTHETIC_EXEMPT = {'SESSION_MODE', 'SYNTHETIC_INPUT', 'SYNTHETIC_GEOMETRY', 'INPUT_MODE'}
SYNTHETIC_EXEMPT_COLUMNS = {'matrix_id', 'dataset', 'synthetic'}
TRUE = {'true', '1', 'yes'}
FALSE = {'false', '0', 'no'}


def category(issue):
    if issue['code'] in BLOCKING:
        return 'blocked'
    if issue['code'] in CONFLICT:
        return 'conflict'
    if issue['code'] == 'LOG_INVALID' and not any(key in issue['message'] for key in ('MISSING_', 'EMPTY_')):
        return 'conflict'
    return 'missing'


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def session_targets(root, session_path, names):
    """Map session image base names to paths that must stay inside the package.

    Unlike ``confined``, the file need not exist yet: a separately uploaded photo
    may supply it. Names are never inferred or renamed.
    """
    root = Path(root).resolve()
    targets = {}
    for value in names:
        if not isinstance(value, str) or missing(value) or '\\' in value or ':' in value:
            continue
        path = (Path(session_path).parent/value).resolve()
        if not path.is_relative_to(root):
            raise InputError('세션 이미지 경로는 입력 패키지 안에 있어야 합니다: ' + value)
        if Path(value).name in targets:
            raise InputError('사진 파일명은 세션 내에서 고유해야 합니다.')
        targets[Path(value).name] = path
    return targets


def package_synthetic(root, manifest):
    """The analysis configuration declares whether the whole package is synthetic."""
    import yaml
    try:
        path = (Path(root)/manifest['config']).resolve()
        if not path.is_relative_to(Path(root).resolve()):
            return False
        values = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
        return values.get('input', {}).get('synthetic') is True
    except (OSError, KeyError, TypeError, AttributeError, ValueError, yaml.YAMLError):
        return False


def mixing_error(synthetic, name, raw_hash, packaged, demo_hashes):
    """Return a refusal message when real and synthetic photos/packages are mixed."""
    if synthetic and raw_hash != packaged and raw_hash not in demo_hashes:
        return (f'{name}: 합성 패키지에는 패키지에 들어 있는 합성 사진만 사용할 수 있습니다. '
                '실제 사진은 그 촬영의 로그·설정·검량 자료가 담긴 실물 패키지로 검사하세요. '
                '파일명을 바꾸어 합성 사진처럼 맞추지 마세요.')
    if not synthetic and raw_hash in demo_hashes:
        return (f'{name}: 제공된 합성 시연 사진은 실물 패키지에 사용할 수 없습니다. '
                '실제 원본 사진을 선택하거나 합성 시연 모드를 사용하세요.')
    return None


class BundleCheck(Check):
    """Apply preflight rules to the files a bundle.json names."""

    def __init__(self, root, manifest, dataset, phase, synthetic):
        super().__init__(root, dataset, phase)
        self.manifest = manifest
        self.synthetic = synthetic
        self.synthetic_reference = synthetic
        self.paths = {}
        self.photos = []
        self.access = None

    def config_relative(self, name):
        return self.paths['config']

    def fixture_relative(self):
        return self.paths['fixture']

    def session_relative(self, stem):
        return self.paths['session']

    def log_relative(self, stem):
        return self.paths['capture_log']

    def image_path(self, owner, value, field, row=None):
        try:
            path = (owner.parent/value).resolve()
        except (OSError, ValueError):
            self.add(owner, field, 'PATH_INVALID', '운영체제에서 사용할 수 있는 파일 경로를 입력하세요.', row=row)
            return owner.parent/'__invalid_image_path__'
        if not path.is_relative_to(self.root):
            self.add(owner, field, 'PATH_OUTSIDE', '입력 패키지 밖의 경로는 사용할 수 없습니다. 패키지 안의 상대 경로로 기록하세요.', row=row)
        elif not path.is_file():
            self.add(owner, field, 'IMAGE_MISSING', '이 사진을 함께 선택하거나 패키지에 포함하세요. 촬영 로그와 같은 원래 파일명이어야 합니다.',
                     'error' if self.phase == 'analysis' else 'warning', row)
        return path

    def bundle_file(self):
        return self.root/'bundle.json'

    def manifest_paths(self):
        manifest = self.manifest
        if manifest.get('schema_version') != 1:
            self.add(self.bundle_file(), 'schema_version', 'MANIFEST_INVALID', 'bundle.json의 schema_version은 1이어야 합니다.')
        for key in (*MANIFEST_FILES, *OPTIONAL_FILES):
            value = manifest.get(key)
            self.paths[key] = None
            if key in OPTIONAL_FILES and value in (None, ''):
                continue
            if missing(value):
                self.add(self.bundle_file(), key, 'MANIFEST_PENDING', '이 입력 파일의 패키지 안 상대 경로를 기록하세요.')
                continue
            parts = PurePosixPath(value).parts if isinstance(value, str) else ()
            if (not isinstance(value, str) or '\\' in value or ':' in value or value.startswith('/')
                    or '..' in parts or not (self.root/value).resolve().is_relative_to(self.root)):
                self.add(self.bundle_file(), key, 'MANIFEST_PATH', 'ZIP 안의 상대 POSIX 경로만 사용할 수 있습니다.')
                continue
            if self.readable(self.root/value):
                self.paths[key] = value
        for key in ('exploratory', 'final_eval'):
            if key in manifest and not isinstance(manifest[key], bool):
                self.add(self.bundle_file(), key, 'MANIFEST_INVALID', 'true 또는 false로 기록하세요.')
        if manifest.get('exploratory') is True:
            self.add(self.bundle_file(), 'exploratory', 'EXPLORATORY_ACCESS',
                     '탐색 접근 결과는 EXPLORATORY로 표시되며 최종 결과가 아닙니다.', 'warning')
        if manifest.get('prepare_example'):
            self.add(self.bundle_file(), 'prepare_example', 'EXAMPLE_PACKAGE',
                     '검사 시연용 합성 오류 예제입니다. 분석 작업에는 사용할 수 없습니다.')

    def configuration(self, name):
        if not self.paths['config']:
            return
        if not self.synthetic:
            self.config(name)  # Full real-capture preflight rules for the selected dataset.
            return
        conf = self.yaml(self.paths['config'])
        self.configs[name] = conf
        try:
            validate_photometry(conf)
        except (InputError, TypeError, ValueError, AttributeError, KeyError) as exc:
            self.add(self.root/self.paths['config'], '', 'CONFIG_INVALID', f'설정 형식과 지원 옵션을 확인하세요: {exc}')

    def accept_photos(self, photos, demo_hashes):
        """Match uploads to session names exactly; never rename or guess an image."""
        if not self.paths['session']:
            for name, raw in photos:
                self.photos.append(dict(name=name, sha256=sha256(raw), size=len(raw), status='unchecked'))
            return
        session_path = self.root/self.paths['session']
        data = self.yaml(self.paths['session'])
        names = data.get('images', []) if isinstance(data.get('images', []), list) else []
        try:
            targets = session_targets(self.root, session_path, names)
        except InputError as exc:
            self.add(session_path, 'images', 'SESSION_NAME_DUPLICATE' if '고유' in str(exc) else 'PATH_OUTSIDE', str(exc))
            targets = {}
        for name, path in targets.items():
            if not self.synthetic and path.is_file() and sha256(path.read_bytes()) in demo_hashes:
                self.add(path, '', 'DEMO_PHOTO_IN_REAL_PACKAGE',
                         '실물 패키지에 제공된 합성 시연 사진이 들어 있습니다. 실제 원본으로 교체하세요.')
        names_seen, hashes_seen = set(), {}
        upload = self.root/'(업로드 사진)'
        for name, raw in photos:
            digest = sha256(raw)
            entry = dict(name=name, sha256=digest, size=len(raw), status='matched')
            self.photos.append(entry)
            if Path(name).suffix.lower() not in PHOTO_SUFFIXES or Path(name).name != name:
                entry['status'] = 'rejected'
                self.add(upload, name, 'PHOTO_TYPE', 'JPG·JPEG·HEIF 원본 사진만 선택하세요.')
                continue
            if name in names_seen:
                entry['status'] = 'rejected'
                self.add(upload, name, 'PHOTO_DUPLICATE', '같은 이름의 사진을 두 번 선택했습니다. 하나만 남기세요.')
                continue
            names_seen.add(name)
            if digest in hashes_seen:
                entry['status'] = 'rejected'
                self.add(upload, name, 'PHOTO_CONTENT_DUPLICATE',
                         f'{hashes_seen[digest]}와 내용이 같은 파일입니다. 서로 다른 촬영 프레임을 하나의 사진으로 재사용하지 마세요.')
                continue
            hashes_seen[digest] = name
            if not self.synthetic and digest in demo_hashes:
                entry['status'] = 'rejected'
                self.add(upload, name, 'DEMO_PHOTO_IN_REAL_PACKAGE', mixing_error(False, name, digest, None, demo_hashes))
                continue
            if name not in targets:
                entry['status'] = 'rejected'
                if self.synthetic and digest not in demo_hashes:
                    self.add(upload, name, 'SYNTHETIC_PACKAGE_FOREIGN_PHOTO', mixing_error(True, name, digest, None, demo_hashes))
                else:
                    self.add(upload, name, 'PHOTO_NOT_IN_SESSION',
                             '세션·촬영 로그에 없는 사진입니다. 파일명을 바꾸지 말고, 이 사진이 기록된 세션 images와 로그 행을 패키지에 추가하세요.')
                continue
            target = targets[name]
            packaged = sha256(target.read_bytes()) if target.is_file() else None
            refusal = mixing_error(self.synthetic, name, digest, packaged, demo_hashes)
            if refusal:
                entry['status'] = 'rejected'
                self.add(upload, name, 'SYNTHETIC_PACKAGE_FOREIGN_PHOTO' if self.synthetic else 'DEMO_PHOTO_IN_REAL_PACKAGE', refusal)
                continue
            entry['status'] = 'replaces_package_copy' if packaged and packaged != digest else 'matched'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)  # Inside this request's private scratch folder only.

    def chemistry_bundle(self, name):
        conf = self.configs.get(name, {}) or {}
        options = conf.get('calibration', {}) if isinstance(conf.get('calibration'), dict) else {}
        from .calibration_report import primary_feature_columns, repositioning_covariance
        try:
            primary = primary_feature_columns(conf)
            features = list(dict.fromkeys([*primary, options['baseline_column'], *options['alternative_columns']]))
        except (InputError, KeyError, TypeError, AttributeError):
            primary, features = [], []
        measured = self.phase == 'analysis'
        meta = ['frame_id', 'session_id', 'matrix_id', 'dataset', 'synthetic']
        matrices = conf.get('matrix', {}).get('descriptors', {}) if isinstance(conf.get('matrix'), dict) else {}
        matrices = matrices if isinstance(matrices, dict) else {}
        training = ['calibration', 'Colorimetric-CC']
        basis = options.get('x_basis', 'nominal')
        paths = self.paths
        label = lambda key: self.label(self.root/paths[key])
        levels = cal = blank = repositioning = []
        if paths['concentrations']:
            levels = self.csv(paths['concentrations'], ['concentration_id', basis], unique=[('concentration_id',)], numeric=[basis])
        if paths['calibration_data']:
            cal = self.csv(paths['calibration_data'], ['observation_id', 'concentration_id', *meta, *features],
                           due=measured, unique=[('observation_id',)], numeric=features, dataset=training, matrix=matrices)
            if paths['concentrations']:
                self.foreign(label('calibration_data'), 'concentration_id', label('concentrations'), 'concentration_id')
        if paths['blank']:
            blank = self.csv(paths['blank'], ['blank_id', *meta, *primary], due=measured, unique=[('blank_id',)],
                             numeric=primary, dataset=training, matrix=matrices)
        if measured and blank and len(blank) < 20:
            self.add(self.root/paths['blank'], 'blank_id', 'BLANK_COUNT', f'독립 blank가 {len(blank)}개입니다. 20개 이상의 실제 측정을 준비하세요.')
        if measured and levels:
            try:
                numbers = [float(row[basis]) for row in levels]
                if not (all(math.isfinite(v) and v >= 0 for v in numbers) and 0 in numbers and len(set(numbers)) >= 4):
                    self.add(self.root/paths['concentrations'], basis, 'LEVELS_INVALID', '0을 포함하는 서로 다른 비음수 농도 4개 이상을 준비하세요.')
            except (KeyError, ValueError):
                pass
        if measured and cal and levels:
            counts = Counter(row.get('concentration_id') for row in cal)
            short = sorted(k for k in {row.get('concentration_id') for row in levels} if counts[k] < 2)
            if short:
                self.add(self.root/paths['calibration_data'], 'concentration_id', 'REPLICATES_MISSING',
                         '독립 반복이 2개 미만인 농도: ' + ', '.join(map(str, short)))
        noise = [f'{key}_reposition_sd' for key in primary]
        if paths['repositioning']:
            repositioning = self.csv(paths['repositioning'], ['sample_id', 'reposition_n', 'reposition_sd_source', *noise],
                                     due=measured, unique=[('sample_id',)], numeric=['reposition_n', *noise],
                                     optional=[*features, *meta, 'qc_status'])
            complete = []
            for row in repositioning:
                if any(missing(row.get(key)) for key in ['reposition_n', 'reposition_sd_source', *noise]):
                    continue
                if any(not missing(row.get(key)) for key in features):
                    self.add(self.root/paths['repositioning'], ','.join(features), 'FEATURES_IGNORED',
                             '웹 분석은 사진에서 특징을 다시 측정합니다. 이 파일의 특징 값은 사용하지 않고 재배치 SD만 연결합니다.',
                             'warning', row['_line'])
                try:
                    number = float(row['reposition_n'])
                    if not (math.isfinite(number) and number >= 2 and number.is_integer()):
                        raise ValueError
                    if row['reposition_sd_source'] != 'independent_repositioning':
                        raise ValueError
                    if any(float(row[key]) < 0 for key in noise):
                        raise ValueError
                    complete.append(row)
                except (KeyError, ValueError):
                    self.add(self.root/paths['repositioning'], 'reposition_n/reposition_sd', 'REPOSITION_INVALID',
                             '독립 재배치 n≥2·출처 independent_repositioning·비음수 SD를 기록하세요. burst SD/화소 SE를 대신 쓰지 마세요.',
                             row=row['_line'])
            if complete and measured and len(complete) == len(repositioning):
                try:
                    repositioning_covariance(pd.DataFrame(complete).drop(columns='_line'), primary)
                except (InputError, KeyError, TypeError, ValueError) as exc:
                    self.add(self.root/paths['repositioning'], 'reposition_cov', 'REPOSITION_COVARIANCE', f'재배치 SD/공분산 입력을 확인하세요: {exc}')
        self.sample_links(repositioning, matrices, options)

    def sample_links(self, repositioning, matrices, options):
        paths = self.paths
        log = self.logs.get('bundle', [])
        samples = {row['sample_id'] for row in log if row.get('role') == 'sample' and not missing(row.get('sample_id'))}
        matrix_id = self.manifest.get('matrix_id')
        if missing(matrix_id):
            self.add(self.bundle_file(), 'matrix_id', 'MANIFEST_PENDING', '시료의 실제 매트릭스 ID를 기록하세요.')
        elif matrices and matrix_id not in matrices:
            self.add(self.bundle_file(), 'matrix_id', 'MATRIX_UNKNOWN', '설정 matrix.descriptors에 정의된 매트릭스 ID를 선택하세요.')
        else:
            standard = options.get('standard_matrix_id')
            if not missing(standard) and standard != matrix_id:
                self.add(self.bundle_file(), 'matrix_id', 'MATRIX_DIFFERS',
                         '시료와 검량 표준의 매트릭스가 다릅니다. 분석은 MATRIX_MISMATCH QC 경고를 남깁니다.', 'warning')
            for row in log:
                if row.get('role') == 'sample' and not missing(row.get('matrix_id')) and row['matrix_id'] != matrix_id:
                    self.add(self.root/paths['capture_log'], 'matrix_id', 'SAMPLE_MATRIX_LINK',
                             'bundle.json의 matrix_id와 시료 로그의 matrix_id가 다릅니다. 실제 시료 조성으로 맞추세요.', row=row['_line'])
        if not paths['repositioning']:
            return
        present = {row.get('sample_id') for row in repositioning}
        for sample in sorted(samples-present):
            self.add(self.root/paths['repositioning'], 'sample_id', 'REPOSITION_MISSING',
                     f'시료 {sample}의 독립 재배치 SD 행이 없습니다. 연속 촬영 SD·화소 SE로 대신하지 마세요.',
                     'error' if self.phase == 'analysis' else 'deferred')
        for row in repositioning:
            if samples and not missing(row.get('sample_id')) and row['sample_id'] not in samples:
                self.add(self.root/paths['repositioning'], 'sample_id', 'REPOSITION_UNUSED',
                         '촬영 로그의 sample 튜브에 없는 ID입니다. 오타이거나 다른 세션 자료인지 확인하세요.', 'warning', row['_line'])

    def synthetic_consistency(self):
        """A package is wholly synthetic or wholly real; mixed flags cannot be saved."""
        session = self.yaml(self.paths['session']) if self.paths['session'] else {}
        if self.paths['session'] and 'synthetic' in session and session.get('synthetic') is not self.synthetic:
            self.add(self.root/self.paths['session'], 'synthetic', 'SYNTHETIC_FLAG_MIXED',
                     '세션과 분석 설정의 synthetic 표시가 다릅니다. 합성 자료와 실물 자료를 한 패키지에 섞지 마세요.')
        if not self.synthetic:
            return  # Real rows marked synthetic are already reported by preflight (SYNTHETIC_INPUT).
        for relative, rows in self.tables.items():
            for row in rows:
                value = str(row.get('synthetic', '')).strip().lower()
                if value in FALSE:
                    self.add(self.root/relative, 'synthetic', 'SYNTHETIC_FLAG_MIXED',
                             '합성 패키지에 실물(synthetic=false) 행이 있습니다. 실물 자료는 별도 실물 패키지로 분리하세요.', row=row['_line'])

    def gate(self):
        """Run the existing access/freeze gate; never weaken or bypass it."""
        from .preprocess import load_session
        from .provenance import measurement_gate
        try:
            settings = load_settings(self.root/self.paths['config'])
            load_session(self.root/self.paths['session'], settings.values['input']['synthetic'])
            gate = measurement_gate(self.root/self.paths['config'], self.root/self.paths['fixture'],
                                    exploratory=self.manifest.get('exploratory') is True,
                                    final_eval=self.manifest.get('final_eval') is True)
            self.access = gate['status']
        except (InputError, KeyError, TypeError, ValueError) as exc:
            self.add(self.root/self.paths['config'], 'frozen/final_eval', 'ACCESS_GATE',
                     f'기존 분석 접근·동결 검사를 통과하지 못했습니다: {exc} 실물 근거로 동결하거나 정해진 절차를 따르세요. 이 화면은 가드를 완화하지 않습니다.')

    def inspect(self, photos, demo_hashes):
        name = self.selected[0]
        self.manifest_paths()
        self.configuration(name)
        if self.paths['fixture']:
            self.geometry()
        if self.paths['config'] and self.configs.get(name):
            self.reference(name)
        self.accept_photos(photos, demo_hashes)
        if self.paths['session'] and self.paths['capture_log']:
            self.session_log('bundle', name)
        self.chemistry_bundle(name)
        self.synthetic_consistency()
        if self.synthetic:
            log = self.label(self.root/self.paths['capture_log']) if self.paths['capture_log'] else None
            self.issues = [i for i in self.issues if i.code not in SYNTHETIC_EXEMPT and not (
                i.file == log and i.code in ('COLUMN_MISSING', 'VALUE_MISSING') and i.field in SYNTHETIC_EXEMPT_COLUMNS)]
        if (self.phase == 'analysis' and all(self.paths[k] for k in ('config', 'fixture', 'session'))
                and not any(i.severity == 'error' for i in self.issues)):
            self.gate()
        return self.export(name)

    def export(self, name):
        issues = [dict(asdict(issue)) for issue in sorted(self.issues, key=lambda v: (v.file, v.row or 0, v.field, v.code))]
        for issue in issues:
            issue['category'] = category(issue)
        errors = [i for i in issues if i['severity'] == 'error']
        if any(i['category'] == 'blocked' for i in errors):
            status = 'blocked'
        elif errors:
            status = 'needs_input'
        else:
            status = 'capture_ready' if self.phase == 'capture' else 'ready'
        counts = Counter(i['severity'] for i in issues)
        return dict(
            status=status, draft_savable=status != 'blocked', runnable=status == 'ready',
            synthetic=self.synthetic, dataset='synthetic' if self.synthetic else name, phase=self.phase,
            access=self.access, example=self.manifest.get('prepare_example') or None,
            counts={key: counts[key] for key in ('error', 'warning', 'deferred')},
            categories=dict(Counter(i['category'] for i in errors)),
            issues=issues, photos=self.photos, links=self.link_table(), checked_files=sorted(self.files),
            limitations=['입력 구조·연결 검사입니다. 실제 촬영 성능·QC 승인·독립성·검량 성능을 판정하지 않습니다.',
                         '이미지 화소와 비공개 맹검 대응표를 읽지 않으며 값을 채우거나 동결·검증 상태를 바꾸지 않습니다.',
                         '분석 가능 판정도 기존 접근·동결 가드 통과를 뜻할 뿐 과학적 승인이 아닙니다.'])

    def link_table(self):
        """Photo ↔ log row ↔ sample ↔ repositioning view for the preparation screen."""
        rows = self.logs.get('bundle', [])
        if not rows:
            return []
        log_path = self.root/self.paths['capture_log']
        repositioning = {row.get('sample_id') for row in self.tables.get(
            self.label(self.root/self.paths['repositioning']), [])} if self.paths['repositioning'] else set()
        uploaded = {p['name'] for p in self.photos if p['status'] in ('matched', 'replaces_package_copy')}
        out = []
        for row in rows[:500]:
            image = str(row.get('image', ''))
            try:
                exists = (log_path.parent/image).resolve().is_file()
            except (OSError, ValueError):
                exists = False
            photo = 'uploaded' if Path(image).name in uploaded else 'package' if exists else 'missing'
            role = row.get('role', '')
            out.append(dict(row=row['_line'], image=image, slot=row.get('slot', ''), session_id=row.get('session_id', ''),
                            frame_id=row.get('frame_id', ''), sample_id=row.get('sample_id', ''), role=role,
                            matrix_id=row.get('matrix_id') or self.manifest.get('matrix_id') or '',
                            captured_at=row.get('captured_at', ''), photo=photo,
                            repositioning=('ok' if row.get('sample_id') in repositioning else 'missing') if role == 'sample' else 'n/a'))
        return out


def inspect_upload(work, bundle, photos, *, dataset='timeseries', phase='analysis', demo_hashes=frozenset()):
    """Unpack into a fresh private folder and check without running an analysis."""
    from .web_server import unpack_bundle
    if dataset not in WEB_DATASETS or phase not in PHASES:
        raise InputError('촬영 종류는 timeseries/validation/lay, 단계는 capture/analysis입니다.')
    work = Path(work)
    try:
        unpack_bundle(bundle, work)
    except InputError as exc:
        return rejected('ZIP', 'ZIP_REJECTED', f'{exc} ZIP 안에는 bundle.json과 허용된 설정·CSV·사진만 상대 경로로 넣으세요.', dataset, phase)
    try:
        manifest = json.loads((work/'bundle.json').read_text(encoding='utf-8-sig'))
        if not isinstance(manifest, dict):
            raise ValueError
    except (OSError, UnicodeError, ValueError):
        return rejected('bundle.json', 'MANIFEST_INVALID', 'bundle.json을 올바른 JSON 객체로 작성하세요.', dataset, phase)
    synthetic = package_synthetic(work, manifest)
    return BundleCheck(work, manifest, dataset, phase, synthetic).inspect(photos, set(demo_hashes))


def rejected(file, code, message, dataset, phase):
    issue = dict(file=file, field='', code=code, message=message, severity='error', row=None, category='blocked')
    return dict(status='blocked', draft_savable=False, runnable=False, synthetic=None, dataset=dataset, phase=phase,
                access=None, example=None, counts=dict(error=1, warning=0, deferred=0), categories=dict(blocked=1),
                issues=[issue], photos=[], links=[], checked_files=[],
                limitations=['ZIP을 안전하게 열 수 없어 다른 검사를 진행하지 않았습니다.'])


# ---------------------------------------------------------------- examples
EXAMPLES = {
    'demo_missing': ('합성 · 누락 예제', '로그의 사진×슬롯 행, 시료 재배치 SD, blank 1개를 뺀 합성 패키지'),
    'demo_duplicate': ('합성 · 중복 예제', '같은 사진×슬롯 로그 행과 같은 검량 관측 ID를 두 번 넣은 합성 패키지'),
    'demo_mismatch': ('합성 · 불일치 예제', '세션 번호·매트릭스 ID·농도 ID·시료 ID 연결이 어긋난 합성 패키지'),
    'real_template': ('실물 · 빈 준비 초안', '실물 입력 양식(timeseries)을 그대로 묶은 미완성 패키지. 값은 비어 있습니다.'),
}


def _rewrite_csv(text, change):
    rows = list(csv.reader(io.StringIO(text)))
    rows = change(rows)
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator='\n').writerows(rows)
    return buffer.getvalue()


def example_bundle(kind, demo, real_capture):
    """Build a clearly labelled example ZIP in memory; real templates stay empty."""
    if kind == 'real_template':
        return real_template_bundle(real_capture)
    if kind not in EXAMPLES:
        raise KeyError(kind)
    source = Path(demo)/'demo_bundle.zip'
    with zipfile.ZipFile(source) as archive:
        files = {info.filename: archive.read(info) for info in archive.infolist() if not info.is_dir()}
    manifest = json.loads(files['bundle.json'])
    manifest.update(prepare_example=kind, prepare_example_note='SYNTHETIC ERROR EXAMPLE: inspection only, never analysis')
    text = lambda key: files[manifest[key]].decode('utf-8')
    if kind == 'demo_missing':
        # Drop one frame×slot log row, one sample's repositioning row and one blank.
        files[manifest['capture_log']] = _rewrite_csv(text('capture_log'), lambda r: r[:7]+r[8:]).encode()
        files[manifest['repositioning']] = _rewrite_csv(text('repositioning'),
            lambda r: [x for x in r if not x or x[0] != 'SYNTH_B']).encode()
        files[manifest['blank']] = _rewrite_csv(text('blank'), lambda r: r[:-1]).encode()
    elif kind == 'demo_duplicate':
        files[manifest['capture_log']] = _rewrite_csv(text('capture_log'), lambda r: r[:2]+[r[1]]+r[2:]).encode()
        files[manifest['calibration_data']] = _rewrite_csv(text('calibration_data'), lambda r: r[:2]+[r[1]]+r[2:]).encode()
    elif kind == 'demo_mismatch':
        def log(rows):
            column = rows[0].index('session_id')
            rows[3][column] = 'S02'
            return rows
        def observations(rows):
            rows[1][rows[0].index('concentration_id')] = 'c99'
            return rows
        def uncertainty(rows):
            column = rows[0].index('sample_id')
            for row in rows[1:]:
                if row and row[column] == 'SYNTH_B':
                    row[column] = 'SYNTH_X'
            return rows
        files[manifest['capture_log']] = _rewrite_csv(text('capture_log'), log).encode()
        files[manifest['calibration_data']] = _rewrite_csv(text('calibration_data'), observations).encode()
        files[manifest['repositioning']] = _rewrite_csv(text('repositioning'), uncertainty).encode()
        manifest['matrix_id'] = 'buffer_x'
    files['bundle.json'] = json.dumps(manifest, indent=2, ensure_ascii=False).encode()
    return _zip(files)


def real_template_bundle(real_capture, dataset='timeseries'):
    """Package the empty real-capture forms exactly as they are; nothing is filled in."""
    root = Path(real_capture)
    manifest = dict(schema_version=1, config=f'config/photometry_{dataset}.yaml', fixture='config/fixture_real.yaml',
                    session=f'sessions/{dataset}.yaml', capture_log=f'logs/{dataset}.csv',
                    calibration_data='calibration/cc_observations.csv', concentrations='calibration/concentrations.csv',
                    blank='calibration/blank.csv', repositioning=f'calibration/samples_{dataset}.csv',
                    matrix_id='TBD', exploratory=False, final_eval=dataset == 'validation')
    files = {'bundle.json': json.dumps(manifest, indent=2).encode()}
    for key in MANIFEST_FILES:
        files[manifest[key]] = (root/manifest[key]).read_bytes()
    files['reference/colorchecker.csv'] = (root/'reference/colorchecker.csv').read_bytes()
    return _zip(files)


def _zip(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()
