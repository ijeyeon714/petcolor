"""Two-stage freeze records and measurement access gates."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import yaml

from .config import InputError, file_hash, load_settings, source_provenance, git_commit


def digest(value: object) -> str:
    """Hash a canonical structured snapshot."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def acquisition_snapshot(values: dict) -> dict:
    """Include acquisition dependencies outside the acquisition block."""
    return {key: values.get(key) for key in
            ('acquisition', 'illumination', 'matrix', 'burst_n')}


def unresolved(value: object) -> bool:
    """Find unfinished values recursively."""
    if isinstance(value, dict):
        return any(unresolved(v) for v in value.values())
    if isinstance(value, list):
        return any(unresolved(v) for v in value)
    return value is None or (isinstance(value, str) and value.strip().upper() in
                             ('', 'TBD', 'TODO'))


def manifest_path(config: Path) -> Path:
    """Keep the exact YAML hash outside its own hashed content."""
    return config.with_suffix('.freeze.json')


def freeze(config: Path, fixture: Path, stage: str, reason: str) -> dict:
    """Record acquisition first and analysis second, preserving earlier records."""
    if stage not in ('acquisition', 'analysis') or not reason.strip():
        raise InputError('stage는 acquisition/analysis이며 변경 사유가 필요합니다.')
    settings = load_settings(config)
    values = settings.values
    target = manifest_path(config)
    records = json.loads(target.read_text(encoding='utf-8')) if target.exists() else {'history': []}
    synthetic = values['input']['synthetic']
    snapshot = acquisition_snapshot(values)
    required = ('phone', 'app', 'iso', 'shutter', 'focus', 'N_sec', 'lighting',
                'fixture', 'chart', 'indicator')
    if not synthetic and (any(k not in values['acquisition'] for k in required)
                          or unresolved(snapshot)):
        raise InputError('실제 촬영 조건에 누락/TBD가 있습니다. 촬영 기록을 먼저 확정하세요.')
    fixture_hash = file_hash(fixture)
    if stage == 'analysis':
        from .colormodel import validate_model_stage
        validate_model_stage(values['colormodel'],values['input']['dataset'],measurement=True)
        previous = records.get('acquisition', {})
        if (previous.get('snapshot_hash') != digest(snapshot)
                or previous.get('fixture_hash') != fixture_hash
                or previous.get('synthetic') != synthetic):
            raise InputError('현재 촬영 조건과 fixture를 먼저 동결하세요.')
        if not synthetic:
            from .config import load_reference
            fx = load_settings(fixture).values
            if fx.get('synthetic_geometry', False):
                raise InputError('실제 fixture가 필요합니다.')
            load_reference(config.parent / values['chart']['reference_csv'], False,
                           fx['chart']['rows'] * fx['chart']['cols'])
            blocks = {k: values.get(k) for k in ('linearize', 'chart', 'colormodel',
                       'metrics', 'roi', 'qc', 'calibration')}
            if 'tubes' in values and values['tubes'].get('thresholds_validated') is not True:
                raise InputError('실제 튜브 검출 임계값 검증이 필요합니다.')
            if values.get('qc', {}).get('thresholds_validated') is not True:
                raise InputError('실제 전체 QC 임계값 검증이 필요합니다.')
            if unresolved(blocks):
                raise InputError('분석 임계값과 검량 모델이 아직 확정되지 않았습니다.')
    values['frozen'] = stage == 'analysis'
    config.write_text(yaml.safe_dump(values, allow_unicode=True, sort_keys=False), encoding='utf-8')
    record = {'stage': stage, 'reason': reason, 'utc': datetime.now(timezone.utc).isoformat(),
              'synthetic': synthetic, 'config_hash': file_hash(config),
              'snapshot': snapshot, 'snapshot_hash': digest(snapshot),
              'fixture_hash': fixture_hash, 'fixture_path': str(fixture.resolve()),
              'code_commit': git_commit(config.resolve().parent), **source_provenance()}
    reference = (config.parent / values['chart']['reference_csv']).resolve()
    record['reference_hash'] = file_hash(reference) if reference.exists() else None
    records[stage] = record
    if stage == 'acquisition':
        records.pop('analysis', None)
    records['history'].append(record)
    target.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    return record


def freeze_warnings(config: Path, fixture: Path) -> list[str]:
    """Detect edits to settings, dependencies, and executable source."""
    values = load_settings(config).values
    path = manifest_path(config)
    if not path.exists():
        return ['NOT_FROZEN']
    records = json.loads(path.read_text(encoding='utf-8'))
    result = []
    acquisition = records.get('acquisition', {})
    if acquisition.get('snapshot_hash') != digest(acquisition_snapshot(values)):
        result.append('ACQUISITION_CHANGED')
    analysis = records.get('analysis', {})
    if not values.get('frozen') or not analysis:
        result.append('ANALYSIS_NOT_FROZEN')
    elif analysis.get('config_hash') != file_hash(config):
        result.append('CONFIG_HASH_CHANGED')
    record = analysis or acquisition
    if record.get('fixture_hash') != file_hash(fixture):
        result.append('FIXTURE_CHANGED')
    reference = config.parent / values['chart']['reference_csv']
    if record.get('reference_hash') != (file_hash(reference) if reference.exists() else None):
        result.append('REFERENCE_CHANGED')
    if record.get('code_source_hash') != source_provenance()['code_source_hash']:
        result.append('CODE_CHANGED')
    return result


def measurement_gate(config: Path, fixture: Path, exploratory: bool = False,
                     final_eval: bool = False) -> dict:
    """Guard dataset access; this does not perform measurement or final evaluation."""
    values = load_settings(config).values
    dataset = str(values['input']['dataset']).lower()
    if dataset not in ('composition', 'synthetic', 'calibration', 'colorimetric-cc', 'validation', 'timeseries', 'lay'):
        raise InputError('알 수 없는 dataset입니다.')
    if dataset == 'validation' and (exploratory or not final_eval):
        raise InputError('Validation은 --final-eval 전용이며 exploratory 접근은 금지됩니다.')
    warnings = freeze_warnings(config, fixture)
    if not values['input']['synthetic'] and not exploratory and warnings:
        raise InputError('동결 검사가 통과하지 못했습니다: ' + ', '.join(warnings))
    return {'status': 'EXPLORATORY' if exploratory else
            'SYNTHETIC' if values['input']['synthetic'] else 'FROZEN',
            'warnings': warnings, 'config_hash': file_hash(config), 'measurement_performed': False}
