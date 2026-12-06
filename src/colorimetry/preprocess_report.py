"""Auditable session preprocessing without tube measurement or concentration fitting."""

import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import pandas as pd

from .colormodel import select_model, model_audit, validate_model_stage, empty_model_audit, fit_failure_audit
from .config import InputError, Settings, file_hash, git_commit, load_reference, source_provenance
from .geometry import chart_boxes, map_points
from .linearize import LinearFrame, average_burst
from .pipeline import _failure_overlay, _save_overlay
from .preprocess import Session, path_identity, prepare_frame, read_sensor
from .qc import finite


def run_preprocess(session: Session, settings: Settings, fixture_settings: Settings,
                   output: Path, gate: dict, *, require_burst: bool = True) -> pd.DataFrame:
    """Retain failed rows/overlays and write a burst only when every frame is accepted."""
    config, fixture = settings.values, fixture_settings.values
    validate_model_stage(config['colormodel'],config['input']['dataset'])
    if not config['input']['synthetic'] and fixture.get('synthetic_geometry') is not False:
        raise InputError('실제 데이터에는 확인된 실제 fixture가 필요합니다.')
    reference_path = (settings.path.parent/config['chart']['reference_csv']).resolve()
    reference = load_reference(reference_path, config['input']['synthetic'],
                               fixture['chart']['rows']*fixture['chart']['cols'])
    output.mkdir(parents=True, exist_ok=True)
    provenance = {'stage': 'MILESTONE_3_COLOR_MODELS', 'config_hash': settings.sha256,
        'fixture_hash': fixture_settings.sha256, 'reference_hash': file_hash(reference_path),
        'session_hash': session.sha256, 'session_id': session.session_id,
        'code_commit': git_commit(Path(__file__).resolve().parents[2]), **source_provenance(),
        'access': gate, 'inputs': [path_identity(p) for p in session.images+session.darks+session.flats]}
    rows, burst_frames, patch_rows = [], [], []
    boxes = chart_boxes(fixture, config['chart']['patch_area_frac'])
    stamp = {k: provenance[k] for k in ('config_hash','fixture_hash','reference_hash','session_hash',
                                       'code_commit','code_source_hash')}
    baseline = None
    for index, path in enumerate(session.images):
        row = {**stamp, **empty_model_audit(), 'image': str(path), 'image_hash': file_hash(path),
               'input_format': session.input_format, 'qc_status': 'reject', 'qc_reason': '', 'metadata':'{}'}
        preview = None
        overlay_path = output/f'{index:03d}_overlay.png'
        try:
            sensor = read_sensor(path,session.input_format,config)
            row['metadata'] = json.dumps(sensor.metadata,ensure_ascii=False)
            preview = sensor.preview.copy()
            frame = prepare_frame(path, settings, fixture, reference, session, output/'darkflat_cache',sensor=sensor)
            preview = frame.sensor.preview.copy()
            flags = list(frame.flags) + gate['warnings']
            row['flags'] = ';'.join(flags)
            row['patch_noise_rgb'] = np.median(frame.patches.noise_sd, axis=0).tolist()
            row['negative_patch_channels'] = int(np.sum(frame.patches.original_rgb < 0))
            if gate['status'] == 'EXPLORATORY':
                flags.append('EXPLORATORY')
            reasons = []
            if require_burst and len(session.images) != config['burst_n']:
                reasons.append('INCOMPLETE_BURST')
            threshold = config['chart']['patch_cv_flag']
            if threshold == 'TBD':
                flags.append('PATCH_CV_THRESHOLD_UNVALIDATED')
            elif frame.patches.cv.max() > threshold:
                flags.append('PATCH_CV_HIGH')
            residual = frame.tone.residual if frame.tone else None
            if frame.tone:
                threshold = config['linearize']['tonecurve_resid_max']
                if threshold == 'TBD':
                    flags.append('TONECURVE_RESID_THRESHOLD_UNVALIDATED')
                elif residual > threshold:
                    reasons.append('TONECURVE_RESID')
            model, candidates = select_model(frame.patches.rgb, reference, config['colormodel'],dataset=config['input']['dataset'])
            if index == 0:
                baseline = model
            elif baseline is None:
                flags.append('SESSION_START_MODEL_UNAVAILABLE')
            row.update(model_audit(model, candidates, frame.patches.rgb, baseline))
            neutral = reference.neutral.to_numpy()
            row.update(chart_mean_de00=float(model.cv_de00.mean()),
                       chart_neutral_de00=float(model.cv_de00[neutral].mean()))
            drift_limits = [finite(config['qc'].get('session_model_de00_max')),
                            finite(config['colormodel'].get('session_start_de00_max'))]
            drift_limit = min(value for value in drift_limits if value is not None) if any(
                value is not None for value in drift_limits) else 'TBD'
            for value, threshold, reason in (
                (model.cv_de00.mean(), config['qc']['chart_mean_de00_max'], 'CHART_MEAN_DE00'),
                (model.cv_de00[neutral].mean(), config['qc']['chart_neutral_de00_max'], 'CHART_NEUTRAL_DE00'),
                (row['session_start_de00_max'], drift_limit, 'SESSION_MODEL_DRIFT')):
                if threshold == 'TBD':
                    flags.append(reason+'_THRESHOLD_UNVALIDATED')
                elif value is not None and value > threshold:
                    (flags if reason == 'SESSION_MODEL_DRIFT' else reasons).append(reason)
            if index == 0 and reasons:
                baseline = None
            row.update(qc_status='reject' if reasons else 'flag' if flags else 'pass',
                qc_reason=';'.join(reasons), flags=';'.join(flags),
                geometry_method=frame.geometry.method, geometry_scope=frame.geometry.scope,
                reprojection_error_px=frame.geometry.reprojection_error,
                homography=frame.geometry.homography.tolist(), darkflat_key=frame.darkflat_key,
                tonecurve_resid=residual, chart_cv_max=float(frame.patches.cv.max()),
                invalid_fraction=float((~frame.valid).mean()), saturation_fraction=float(frame.saturated.mean()),
                patch_saturation_fraction=float(frame.patches.saturation.max()),
                metadata=json.dumps(frame.sensor.metadata, ensure_ascii=False))
            for patch_id, (box, rgb, cv, saturation) in enumerate(zip(
                    boxes, frame.patches.rgb, frame.patches.cv, frame.patches.saturation)):
                x0,y0,x1,y1 = box
                polygon = map_points(np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]], float), frame.geometry)
                cv2.polylines(preview, [np.rint(polygon).astype(np.int32)], True, (0,255,0), 2)
                cv2.putText(preview, str(patch_id), tuple(np.rint(polygon[0]).astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, .4, (255,0,255), 1)
                patch_rows.append({**stamp, 'image': str(path), 'patch_id': patch_id,
                    'lopo_de00': model.cv_de00[patch_id],
                    'm1_lopo_de00': candidates['M1'].cv_de00[patch_id] if candidates['M1'] else None,
                    'm2_status': row['m2_status'],
                    'm2_lopo_de00': candidates['M2'].cv_de00[patch_id] if candidates['M2'] else None,
                    'm3_lopo_de00': candidates['M3'].cv_de00[patch_id] if candidates.get('M3') else None,
                    'R': rgb[0], 'G': rgb[1], 'B': rgb[2], 'cv': cv, 'saturation': saturation,
                    **dict(zip(['R_noise_sd','G_noise_sd','B_noise_sd'], frame.patches.noise_sd[patch_id])),
                    **dict(zip(['R_unadjusted','G_unadjusted','B_unadjusted'], frame.patches.original_rgb[patch_id])),
                    'flags': row['flags'],
                    'qc_status': row['qc_status'], 'qc_reason': row['qc_reason']})
            for center in frame.geometry.marker_centers:
                cv2.circle(preview, tuple(np.rint(center).astype(int)), 8, (0,255,255), 2)
            if frame.geometry.scope == 'fixture':
                for slot in fixture.get('slots', []):
                    x0,y0,x1,y1 = slot['window']
                    polygon = map_points(np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],float),frame.geometry)
                    cv2.polylines(preview,[np.rint(polygon).astype(np.int32)],True,(255,180,0),1)
            region = np.zeros(frame.valid.shape,bool)
            for x0,y0,x1,y1 in boxes:
                region[y0:y1,x0:x1] = True
            masked = region & (~frame.valid | frame.saturated)
            overlay_mask = cv2.warpPerspective(masked.astype(np.uint8),frame.geometry.homography,
                                               (preview.shape[1],preview.shape[0]),flags=cv2.INTER_NEAREST)
            preview[overlay_mask > 0] = (255,0,0)
            cv2.putText(preview, frame.geometry.scope.upper()+' / '+row['qc_status'].upper(),
                        (15,30), cv2.FONT_HERSHEY_SIMPLEX, .65, (255,0,0), 2)
            np.savez_compressed(output/f'{index:03d}_linear.npz', rgb=frame.rgb,
                valid=frame.valid, saturated=frame.saturated, noise_floor=frame.noise_floor,
                provenance=json.dumps(row, ensure_ascii=False))
            _save_overlay(overlay_path, preview, row)
            if not reasons:
                burst_frames.append(LinearFrame(frame.rgb, frame.saturated, ~frame.valid))
        except (InputError, OSError, ValueError) as exc:
            if index == 0:
                baseline = None
            row.update(qc_status='reject', qc_reason=str(exc))
            row.update(fit_failure_audit(exc))
            (output/f'{index:03d}_linear.npz').unlink(missing_ok=True)
            _failure_overlay(overlay_path, preview, row)
            for patch_id in reference.patch_id:
                patch_rows.append({**stamp, 'image': str(path), 'patch_id': patch_id,
                                   'qc_status': 'reject', 'qc_reason': str(exc),
                                   'm2_status': row['m2_status'], 'm2_lopo_de00': None})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(output/'frames.csv', index=False)
    if 'flags' not in table:
        table['flags'] = ''
    table[['image','image_hash','qc_status','qc_reason','flags','m2_status','model_fit_error']].to_csv(output/'qc_log.csv',index=False)
    pd.DataFrame(patch_rows).to_csv(output/'patches.csv', index=False)
    provenance['burst_written'] = False
    if require_burst and not table.qc_status.eq('reject').any() and len(burst_frames) == config['burst_n'] and len(burst_frames) >= 2:
        burst = average_burst(burst_frames, config['burst_n'])
        provenance['burst_written'] = True
        np.savez_compressed(output/'burst_linear.npz', mean=burst.mean, sd=burst.sd,
                            invalid=burst.invalid, provenance=json.dumps(provenance, ensure_ascii=False))
    else:
        # Do not leave a previous successful burst under a newly failed report.
        (output/'burst_linear.npz').unlink(missing_ok=True)
    (output/'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')
    for source, name in ((settings.path,'photometry.used.yaml'), (fixture_settings.path,'fixture.used.yaml'),
                          (session.path,'session.used.yaml'), (reference_path,'reference.used.csv')):
        if source.resolve() != (output/name).resolve():
            shutil.copyfile(source, output/name)
    warnings = sorted({flag for row in rows for flag in row.get('flags','').split(';') if flag})
    report = ('# 마일스톤 3 색 보정\n\n'
              f"입력: {len(rows)}장 / 기각: {table.qc_status.eq('reject').sum()}장\n\n"
              f"경고 프레임: {table.qc_status.eq('flag').sum()}장\n\n"
              f"경고 항목: {', '.join(warnings) or '없음'}\n\n"
              f"burst 평균·표본 SD 저장: {provenance['burst_written']}\n\n"
              f"설정 SHA256: `{settings.sha256}`\n\n코드 커밋: `{provenance['code_commit']}`\n\n"
              '패치 중앙값·CV는 선형 RGB에서 계산했습니다. 튜브 ROI·농도·예측구간은 미산출입니다.\n\n'
              '보조 검출의 chart-only 기하는 색상표에만 유효합니다. 튜브/웰 위치를 확정하지 않습니다.\n\n'
              'JPEG dark/flat은 동일한 잠긴 처리 응답을 가정하며 무채색 범위 밖 dark의 톤 외삽을 포함합니다. '
              '실물 검증 전에는 이 경로의 정확성을 주장할 수 없습니다.\n')
    (output/'report.md').write_text(report, encoding='utf-8')
    return table
