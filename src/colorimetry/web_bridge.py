"""Connect immutable tube aggregates to calibration CSVs without re-averaging.

Real repositioning uncertainty is supplied separately; burst SD is never used.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .calibration_report import primary_feature_columns, repositioning_covariance
from .config import InputError, file_hash, load_settings
from .reporting import read_table
from .result_report import run_result_report
from .workflow import run_workflow
from .provenance import measurement_gate


def samples_from_report(report, repositioning, settings, matrix_id):
    """Exact sample identity join; preserve measured precision and QC exclusions."""
    if any('true_concentration' in t for t in (report, repositioning)):
        raise InputError('Blind truth cannot enter automatic calibration inputs')
    conf = settings.values
    options = conf['calibration']
    features = list(dict.fromkeys([*primary_feature_columns(conf), options['baseline_column'],
                                  *options['alternative_columns']]))
    selected = report[report.role.eq('sample') & ~report.rejected].copy()
    if selected.sample_id.duplicated().any():
        raise InputError('A sample ID must identify one reported physical sample')
    if selected.empty:
        return pd.DataFrame()
    if 'sample_id' not in repositioning or repositioning.sample_id.duplicated().any():
        raise InputError('Repositioning inputs need one unique row per sample_id')
    if not set(selected.sample_id).issubset(set(repositioning.sample_id)):
        raise InputError('Independent repositioning inputs missing for non-rejected samples')
    if matrix_id not in conf['matrix']['descriptors']:
        raise InputError('Unknown sample matrix_id')
    records = []
    for row in selected.to_dict('records'):
        log = json.loads(row['capture_log'])
        sessions = {str(item['session_id']) for item in log}
        if len(sessions) != 1:
            raise InputError('A sample aggregate must belong to one session')
        record = {key: row[key] for key in ['sample_id', *features]}
        if not np.isfinite(np.asarray([record[k] for k in features], float)).all():
            raise InputError('A sample feature is unavailable; inspect QC before calibration')
        # Retain all source frame IDs explicitly instead of inventing one measurement.
        record.update(frame_id=';'.join(dict.fromkeys(str(i['frame_id']) for i in log)),
                      session_id=next(iter(sessions)), matrix_id=matrix_id,
                      dataset=conf['input']['dataset'], synthetic=conf['input']['synthetic'],
                      qc_status=row['qc_status'])
        uncertainty = repositioning[repositioning.sample_id.eq(row['sample_id'])].iloc[0]
        for key, value in uncertainty.items():
            if key.startswith('reposition_') or key.endswith('_reposition_sd'):
                record[key] = value
        records.append(record)
    result = pd.DataFrame(records)
    repositioning_covariance(result, primary_feature_columns(conf))
    return result


def confined(root, name):
    if not isinstance(name, str) or not name or '\\' in name or ':' in name:
        raise InputError('Bundle paths must be relative POSIX paths')
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise InputError('Bundle references a missing or external file: ' + name)
    return path


def run_bundle(root: Path, output: Path, progress=lambda stage, message: None):
    """Use the existing gate → pixels → QC → features → calibration → final QC."""
    from .calibration_report import run_calibration
    from .preprocess import load_session
    manifest = json.loads((root/'bundle.json').read_text(encoding='utf-8'))
    if manifest.get('schema_version') != 1:
        raise InputError('Unsupported bundle schema_version')
    paths = {key: confined(root, manifest[key]) for key in
             ('config', 'fixture', 'session', 'capture_log', 'calibration_data',
              'concentrations', 'blank', 'repositioning')}
    settings = load_settings(paths['config'])
    fixture = load_settings(paths['fixture'])
    confined(root, str(paths['config'].parent.relative_to(root)/settings.values['chart']['reference_csv']))
    session = load_session(paths['session'], settings.values['input']['synthetic'])
    if any(not p.is_relative_to(root.resolve()) for p in (*session.images, *session.darks, *session.flats)):
        raise InputError('Session image paths must stay inside the upload bundle')
    gate = measurement_gate(paths['config'], paths['fixture'],
                            exploratory=manifest.get('exploratory') is True,
                            final_eval=manifest.get('final_eval') is True)
    reference = confined(root, manifest['reference_data']) if manifest.get('reference_data') else None
    output.mkdir(parents=True, exist_ok=True)
    progress('measurement', '이미지 선형화·색 보정·튜브 검출·QC 분석 중')
    measured = run_workflow(settings, fixture, output/'measured', gate,
                           session=paths['session'], layout=paths['capture_log'], reference_data=reference)
    progress('bridge', '측정 대표값과 시료 ID로 검량 입력 CSV 자동 연결 중')
    automatic = output/'automatic'; automatic.mkdir()
    samples = samples_from_report(measured, read_table(paths['repositioning']), settings, manifest['matrix_id'])
    samples.to_csv(automatic/'samples.csv', index=False)
    audit = dict(schema_version=1, synthetic=settings.values['input']['synthetic'],
                 source_report_sha256=file_hash(output/'measured/report/results.csv'),
                 repositioning_sha256=file_hash(paths['repositioning']),
                 samples_sha256=file_hash(automatic/'samples.csv'), n_samples=len(samples),
                 excluded_sample_ids=measured.loc[measured.role.eq('sample') & measured.rejected,'sample_id'].tolist(),
                 policy='Exact aggregate values; sample_id join; no burst-to-reposition substitution')
    (automatic/'bridge.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    if samples.empty:
        return measured, output/'measured/report', gate
    progress('calibration', '고정 검량 자료로 농도·95% 예측구간 계산 중 (1,000회 이상 재표본)')
    overlap = confined(root, manifest['buffer_overlap']) if manifest.get('buffer_overlap') else None
    run_calibration(settings, paths['calibration_data'], paths['concentrations'], automatic/'samples.csv',
                    paths['blank'], output/'calibration', gate, overlap)
    progress('report', '검량 결과와 최종 QC를 연결하고 보고서 작성 중')
    table = run_result_report(settings, output/'measured/measurement', output/'report',
                              output/'calibration', access=gate, reference_data=reference)
    return table, output/'report', gate
