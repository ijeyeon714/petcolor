"""Stage-two exploratory reading of degradation / environmental tubes.

The photographs are measured with the same registered chart + two-window code
used by the stage-one web workflow (``stage1_measure.measure_frame``).  Two
relative-photo colour targets are supported:

* ``session_reference`` (primary): a common chart photo of this session, as in
  stage one; no concentration conversion, only control differences and HPLC
  rank comparisons;
* ``stage1_reference`` (diagnostic): the stage-one target, so the stage-one
  device curves can be applied.  Cross-session chart residuals are recorded
  and QC-failed values stay diagnostic.

Everything here is EXPLORATORY:

* the curves are stage-one nominal-HCl curves from a different session;
* intervals reflect the stage-one mean-curve bootstrap only, never an
  individual-sample prediction interval (no independent reposition SD);
* readings outside the stage-one response range are reported as censored,
  never extrapolated or clipped;
* the HPLC comparison uses 2*TPA + MHET + 0*BHET as stoichiometric acid
  equivalents, which is not free [H+], pH, or PET mass loss.

Source photographs, the shooting-order sheet and HPLC tables are read only.
"""
import csv
import io
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy import stats

from .agreement import hplus_equivalent, icc_2_1
from .bootstrap import cluster_indices
from .calibration_models import FourPL
from .config import InputError, file_hash, load_settings
from .image_io import decode_image
from .stage1_measure import (find_chart, measure_frame, nominal_xyz_d50, patch_measurements,
                             preview_geometry, save_overlay)

ROOT = Path(__file__).resolve().parents[2]
ORDER_HEADER = ['촬영 순서', '코드', '실험', '처리군']


def read_order(raw):
    """Read the shooting-order CSV (UTF-8) exported from 촬영순서.xlsx."""
    try:
        table = list(csv.reader(io.StringIO(raw.decode('utf-8-sig'))))
    except UnicodeError as exc:
        raise InputError('촬영순서 CSV는 UTF-8이어야 합니다.') from exc
    if not table or [c.strip() for c in table[0][:4]] != ORDER_HEADER:
        raise InputError('촬영순서 CSV 머리글은 촬영 순서, 코드, 실험, 처리군입니다.')
    rows = []
    for line, row in enumerate(table[1:], 2):
        if not any(cell.strip() for cell in row):
            continue
        if len(row) < 4 or not row[0].strip().isdigit():
            raise InputError(f'촬영순서 {line}행: 순서 번호와 네 열이 필요합니다.')
        code, experiment, group = (c.strip() for c in row[1:4])
        if not code or not experiment or not group:
            raise InputError(f'촬영순서 {line}행: 빈 칸이 있습니다.')
        rows.append(dict(order=int(row[0]), code=code, experiment=experiment, group=group,
                         group_key=group.split()[0]))
    if [r['order'] for r in rows] != list(range(1, len(rows) + 1)):
        raise InputError('촬영 순서는 1부터 빠짐없이 증가해야 합니다.')
    if len({r['code'] for r in rows}) != len(rows):
        raise InputError('촬영순서 코드가 중복됩니다.')
    if len(rows) % 2:
        raise InputError('두 튜브씩 촬영했으므로 짝수 개의 시료가 필요합니다.')
    return rows


def assign_photos(order, photo_names, first_index, excluded):
    """Pair order rows (odd=left, even=right) with photos from ``first_index``.

    Photos outside the assigned block are kept as explicit unassigned frames,
    never silently dropped.
    """
    needed = len(order) // 2
    excluded = sorted(set(excluded))
    usable = [i for i in range(len(photo_names)) if i not in excluded]
    block = [i for i in usable if i >= first_index][:needed]
    if len(block) != needed:
        raise InputError(f'시료 {len(order)}개에는 사진 {needed}장이 필요하지만 {len(block)}장만 배정할 수 있습니다.')
    assignment = {}
    for k, index in enumerate(block):
        assignment[index] = (order[2 * k], order[2 * k + 1])
    unassigned = [i for i in range(len(photo_names)) if i not in assignment]
    return assignment, unassigned


def read_photo_map(raw, order, photo_count):
    """Explicit user-supplied map: photo_index,left_code,right_code ('-' = no study tube).

    Every shooting-order code must appear exactly once; nothing is inferred.
    """
    try:
        table = list(csv.reader(io.StringIO(raw.decode('utf-8-sig'))))
    except UnicodeError as exc:
        raise InputError('사진 배정 CSV는 UTF-8이어야 합니다.') from exc
    if not table or [c.strip() for c in table[0][:3]] != ['photo_index', 'left_code', 'right_code']:
        raise InputError('사진 배정 CSV 머리글은 photo_index,left_code,right_code입니다.')
    by_code = {r['code']: r for r in order}
    assignment, used = {}, []
    for line, row in enumerate(table[1:], 2):
        if not any(cell.strip() for cell in row):
            continue
        if len(row) < 3 or not row[0].strip().isdigit():
            raise InputError(f'사진 배정 {line}행: 사진 번호와 좌우 코드가 필요합니다.')
        index = int(row[0])
        if not 0 <= index < photo_count or index in assignment:
            raise InputError(f'사진 배정 {line}행: 사진 번호가 범위 밖이거나 중복입니다.')
        pair = []
        for code in (c.strip() for c in row[1:3]):
            if code in ('', '-'):
                pair.append(None)
            elif code in by_code:
                pair.append(by_code[code])
                used.append(code)
            else:
                raise InputError(f'사진 배정 {line}행: 촬영순서에 없는 코드 {code}')
        if any(pair):
            assignment[index] = tuple(pair)
    duplicated = sorted({c for c in used if used.count(c) > 1})
    missing = [r['code'] for r in order if r['code'] not in used]
    if duplicated or missing:
        raise InputError(f'사진 배정: 중복 코드 {duplicated}, 누락 코드 {missing}')
    unassigned = [i for i in range(photo_count) if i not in assignment]
    return assignment, unassigned


def photo_assignment(plan, order, names, resolve):
    if plan.get('photo_map_csv'):
        return read_photo_map(resolve(plan['photo_map_csv']).read_bytes(), order, len(names))
    return assign_photos(order, names, plan['first_assigned_photo_index'], plan.get('excluded_photo_indices', []))


def stage1_selection(table, device_id):
    """Reproduce the stage-one curve selection rule for one device."""
    group = table[table.device_id.eq(device_id) & table.available].copy()
    accepted = group[group.qc_pass]
    counts = accepted[accepted.role.eq('standard')].groupby('nominal_uM').size()
    qualified = len(counts) >= 4 and (counts >= 2).all() and 0 in counts.index
    return (accepted if qualified else group), bool(qualified)


def load_stage1(stage1_output):
    out = Path(stage1_output)
    needed = ['measurements.csv', 'curves.json', 'reference_target.json', 'stage1.used.json', 'completion.json']
    missing = [n for n in needed if not (out/n).is_file()]
    if missing:
        raise InputError('1단계 결과 폴더에 필요한 파일이 없습니다: ' + ', '.join(missing))
    table = pd.read_csv(out/'measurements.csv', encoding='utf-8-sig')
    for col in ('available', 'qc_pass', 'no_hcl_control'):
        table[col] = table[col].astype(str).str.lower().eq('true')
    curves = json.loads((out/'curves.json').read_text(encoding='utf-8'))
    target = json.loads((out/'reference_target.json').read_text(encoding='utf-8'))
    plan = json.loads((out/'stage1.used.json').read_text(encoding='utf-8'))
    return table, curves, target, plan


def stage1_models(table, curves, metric, n_bootstrap=1000):
    """Refit each device's stage-one 4PL and its cluster bootstrap.

    The seed sequence matches ``stage1.run_stage1`` (1105 + device index), so
    the refit parameters are compared with the stored curve as a guard.
    """
    models = {}
    for index, device_id in enumerate(sorted(curves)):
        stored = curves[device_id]
        if stored.get('status') != 'fit':
            models[device_id] = dict(status='unavailable', reason=stored.get('reason', 'stage-one curve unavailable'))
            continue
        selected, qualified = stage1_selection(table, device_id)
        standard = selected[selected.role.eq('standard')]
        c, y = standard.nominal_uM.to_numpy(float), standard[metric].to_numpy(float)
        model = FourPL(c, y)
        if not np.allclose(model.parameters, stored['parameters'], rtol=0, atol=1e-6):
            raise InputError(f'{device_id}: 1단계 곡선 재적합이 저장된 매개변수와 다릅니다.')
        rng = np.random.default_rng(1105 + index)
        draws = []
        for _ in range(n_bootstrap):
            idx, _levels = cluster_indices(c, rng)
            try:
                draws.append(FourPL(c[idx], y[idx]))
            except (InputError, ValueError, np.linalg.LinAlgError):
                draws.append(None)
        no_acid = selected[selected.no_hcl_control]
        models[device_id] = dict(status='fit', model=model, draws=draws, qualified=qualified,
            fit_scope='qc_pass_only' if qualified else 'diagnostic_all_includes_qc_fail',
            zero_response=float(model.response(np.array([0.]))[0]),
            max_response=float(model.response(np.array([model.maximum]))[0]),
            stage1_no_acid_mean=float(no_acid[metric].mean()) if len(no_acid) else None,
            stage1_no_acid_sd=float(no_acid[metric].std(ddof=1)) if len(no_acid) > 1 else None,
            stage1_no_acid_n=int(len(no_acid)), limits=stored.get('limits', {}),
            stored_parameters=stored['parameters'], unidentified_draws=sum(d is None for d in draws))
    return models


def censor_label(value, boundary, model):
    if boundary > 0:
        return f'> {model.maximum:g}'
    if boundary < 0:
        return f'< {model.minimum:g} (0점 응답 밖)'
    return ''


def invert(entry, signal):
    """Point inverse plus curve-only bootstrap percentile interval."""
    model = entry['model']
    value, boundary = model.predict(np.array([signal]))
    values = []
    for draw in entry['draws']:
        if draw is None:
            values.append(np.nan)
            continue
        v, b = draw.predict(np.array([signal]))
        values.append(v[0] if b[0] == 0 and np.isfinite(v[0]) else np.nan)
    values = np.asarray(values, float)
    unsupported = int(np.isnan(values).sum())
    low = np.quantile(np.where(np.isfinite(values), values, -np.inf), .025, method='lower')
    high = np.quantile(np.where(np.isfinite(values), values, np.inf), .975, method='higher')
    ok = boundary[0] == 0 and np.isfinite(value[0])
    return dict(estimate_uM=float(value[0]) if ok else None, boundary=int(boundary[0]),
                censored=censor_label(value[0], boundary[0], model),
                curve_ci_low_uM=float(low) if np.isfinite(low) else None,
                curve_ci_high_uM=float(high) if np.isfinite(high) else None,
                curve_ci_unbounded=not (np.isfinite(low) and np.isfinite(high)),
                bootstrap_unsupported_draws=unsupported)


def anchored_inverse(entry, delta):
    """Inverse of f(0) + delta: session-control-differenced acid equivalent."""
    signal = entry['zero_response'] + delta
    return invert(entry, signal)


def read_hplc(path):
    table = pd.read_csv(path, encoding='utf-8-sig')
    need = {'hplc_id', 'tpa_uM', 'mhet_uM', 'bhet_uM'}
    if not need <= set(table.columns):
        raise InputError('HPLC CSV에는 hplc_id, tpa_uM, mhet_uM, bhet_uM 열이 필요합니다.')
    table['hplus_equivalent_uM'] = hplus_equivalent(table.tpa_uM, table.mhet_uM, table.bhet_uM)
    table['total_monomer_uM'] = table.tpa_uM + table.mhet_uM + table.bhet_uM
    return table


def match_hplc(code, hplc_ids):
    """Exact, documented code matching only (S2-L1-2 -> L1-2, D1 -> D1)."""
    candidate = re.sub(r'^S2-', '', code)
    return candidate if candidate in hplc_ids else None


def session_target(plan, photo_root, order, resolve):
    """Common relative target from one chart photo of the reference device (as in stage one).

    ``session_reference_photo_index`` fixes the photo independently of tube labels; the
    default is the reference device's first assigned photo.
    """
    device = next(d for d in plan['devices'] if d['id'] == plan.get('reference_device', plan['devices'][0]['id']))
    folder = photo_root/device['folder']
    names = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.heic', '.heif'))
    index = plan.get('session_reference_photo_index')
    if index is None:
        assignment, _ = photo_assignment(plan, order, names, resolve)
        index = min(assignment)
    path = folder/names[index]
    frame = decode_image(path)
    patches, _, _, clipped = patch_measurements(frame, find_chart(frame.rgb))
    if max(clipped) > 0:
        raise InputError('공통 기준사진의 색상표 패치가 포화되었습니다.')
    return nominal_xyz_d50(patches, frame.color_space), dict(
        basis='relative_photo', source='session_reference', device_id=device['id'], photo_name=path.name,
        source_photo_sha256=file_hash(path), physical_color_accuracy_validated=False), path


def run_stage2(config_path, output, progress=print):
    config_path, output = Path(config_path), Path(output)
    if output.exists() and any(output.iterdir()):
        raise InputError('재실행에는 새 빈 출력 폴더를 사용하세요.')
    output.mkdir(parents=True, exist_ok=True)
    plan = json.loads(config_path.read_text(encoding='utf-8'))
    base = config_path.parent
    resolve = lambda p: (base/p).resolve() if not Path(p).is_absolute() else Path(p)
    metric = plan.get('metric', 'b_star')
    limit = float(plan.get('delta_e_limit', 5.))
    mode = plan.get('target_mode', 'stage1_reference')
    if mode not in ('stage1_reference', 'session_reference'):
        raise InputError('target_mode는 stage1_reference 또는 session_reference입니다.')
    photo_root, order_path = resolve(plan['photo_root']), resolve(plan['order_csv'])
    order = read_order(order_path.read_bytes())
    stage1_table, stage1_curves, stage1_target, stage1_plan = load_stage1(resolve(plan['stage1_output']))
    stage1_names = {d['id']: d['name'] for d in stage1_plan['devices']}
    if mode == 'stage1_reference':
        if stage1_target.get('basis') != 'relative_photo':
            raise InputError('1단계 공통 기준사진 대상만 지원합니다.')
        target = np.asarray(stage1_target['target_xyz_d50'], float)
        target_info = {k: v for k, v in stage1_target.items() if k != 'target_xyz_d50'}
        target_info['source'], target_path = 'stage1_reference', None
    else:
        target, target_info, target_path = session_target(plan, photo_root, order, resolve)
    (output/'reference_target.json').write_text(json.dumps(json_safe(dict(target_info, target_xyz_d50=target)),
                                                           ensure_ascii=False, indent=2), encoding='utf-8')
    convert = mode == 'stage1_reference'
    models = {}
    if convert:
        progress('1단계 곡선 재적합·부트스트랩 1,000회')
        models = stage1_models(stage1_table, stage1_curves, metric, plan.get('bootstrap_n', 1000))
    roi_options = load_settings(ROOT/'config/photometry.yaml').values['roi']
    measurements, frames, provenance, geometry_log = [], [], [], []
    overlays = output/'overlays'
    overlays.mkdir()
    for device in plan['devices']:
        if stage1_names.get(device['id']) != device['name']:
            raise InputError(f'{device["id"]} 기기 이름이 1단계 결과와 다릅니다.')
        folder = photo_root/device['folder']
        names = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.heic', '.heif'))
        assignment, unassigned = photo_assignment(plan, order, names, resolve)
        # Register windows on the first photo (from a label-independent start) found unaided.
        start = plan.get('registration_photo_index', min(assignment))
        reference_index, registered = None, None
        for index in range(start, len(names)):
            try:
                registered = preview_geometry(folder/names[index])
                reference_index = index
                break
            except InputError as exc:
                geometry_log.append(dict(device_id=device['id'], photo_index=index, reason=str(exc)))
        if registered is None:
            raise InputError(f'{device["name"]}: 자동 좌표 등록 가능한 사진이 없습니다.')
        registered['reference_name'] = names[reference_index]
        geometry_log.append(dict(device_id=device['id'], registered_reference=names[reference_index],
                                 photo_index=reference_index, windows=registered['windows'],
                                 chart_corners=registered['chart_corners']))
        for index, name in enumerate(names):
            path = folder/name
            provenance.append(dict(device_id=device['id'], photo_index=index, name=name, sha256=file_hash(path)))
            pair = assignment.get(index)
            progress(f'{device["name"]} 사진 {index}/{len(names) - 1} 측정')
            base_row = dict(device_id=device['id'], device_name=device['name'], photo_index=index, photo_name=name,
                            assigned=pair is not None)

            def sample_for(offset, side):
                if pair and pair[offset] is not None:
                    return pair[offset]
                return dict(order=None, code=f'UNASSIGNED-P{index:02d}-{side[0].upper()}',
                            experiment='미배정 사진', group='미배정', group_key='UNASSIGNED')
            try:
                rows, qc, rgb, polygons = measure_frame(path, registered, target, roi_options, limit=limit,
                    statistic='mean', is_reference=(index == reference_index), basis='relative_photo')
                save_overlay(overlays/f'{device["id"]}_{index:02d}.png', rgb, qc, polygons)
                qc = {k: v for k, v in qc.items() if k != 'color_matrix'}
                qc['delta_e00_by_patch'] = json.dumps([round(float(v), 4) for v in qc['delta_e00_by_patch']])
                qc['patch_clipping_fraction'] = json.dumps(qc['patch_clipping_fraction'])
                frames.append(dict(base_row, available=True, self_reference_target=(path == target_path), **qc))
                for offset, row in enumerate(rows):
                    measurements.append(dict(base_row, **sample_for(offset, row['side']), **{k: row[k] for k in (
                        'side', 'R', 'G', 'B', 'X', 'Y', 'Z', 'u', 'v', 'L_star', 'a_star', 'b_star', 'log_RG',
                        'retained_pixels', 'removed_fraction', 'qc_pass')},
                        roi_xyxy=json.dumps([int(v) for v in row['roi_xyxy']]), available=True))
            except (InputError, ValueError, np.linalg.LinAlgError) as exc:
                frames.append(dict(base_row, available=False, chart_qc_pass=False, reason=str(exc)))
                for offset, side in enumerate(('left', 'right')):
                    measurements.append(dict(base_row, **sample_for(offset, side), side=side, available=False,
                                             qc_pass=False, reason=str(exc)))
    table = pd.DataFrame(measurements)
    table['assigned'] = table.order.notna()  # per tube: a '-' slot in an assigned photo stays unassigned
    hplc = read_hplc(resolve(plan['hplc_csv'])) if plan.get('hplc_csv') else None
    hplc_ids = set(hplc.hplc_id) if hplc is not None else set()
    controls = plan.get('controls', {})
    results = []
    progress('대조군 차분' + (' · 1단계 곡선 역산' if convert else ''))
    for record in table.to_dict('records'):
        out = dict(record)
        valid = bool(record['available']) and np.isfinite(record.get(metric, np.nan))
        key = controls.get(record.get('group_key'))
        if valid and key:
            # Same-device control mean over the available control tubes; each row keeps its own QC status.
            pool = table[table.device_id.eq(record['device_id']) & table.available.astype(bool)
                         & table.group_key.eq(key)]
            if len(pool):
                out.update(control_group=key, control_n=len(pool), control_mean=float(pool[metric].mean()),
                           delta_vs_control=record[metric] - float(pool[metric].mean()))
        entry = models.get(record['device_id'], {})
        if valid and convert and entry.get('status') == 'fit':
            out.update({f'direct_{k}': v for k, v in invert(entry, record[metric]).items()})
            out['stage1_zero_response'] = entry['zero_response']
            out['delta_vs_stage1_zero'] = record[metric] - entry['zero_response']
            if 'delta_vs_control' in out:
                out.update({f'controlled_{k}': v for k, v in anchored_inverse(entry, out['delta_vs_control']).items()})
        out['hplc_id'] = match_hplc(record['code'], hplc_ids) if record.get('order') else None
        results.append(out)
    result = pd.DataFrame(results)
    if hplc is not None:
        result = result.merge(hplc.rename(columns={c: 'hplc_' + c for c in hplc.columns if c != 'hplc_id'}),
                              on='hplc_id', how='left')
    result.to_csv(output/'tube_results.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(frames).to_csv(output/'frame_qc.csv', index=False, encoding='utf-8-sig')
    tubes = tube_means(result, metric, controls)
    tubes.to_csv(output/'tube_means.csv', index=False, encoding='utf-8-sig')
    summary = summarise(result, tubes, models, metric, plan, mode, limit)
    summary.update(target=target_info, geometry=geometry_log, inputs=dict(
        order_csv_sha256=file_hash(order_path), config_sha256=file_hash(config_path),
        hplc_csv_sha256=file_hash(resolve(plan['hplc_csv'])) if plan.get('hplc_csv') else None,
        # As written in the config (relative to it); no absolute server path in shared results.
        stage1_output=str(plan['stage1_output']),
        stage1_completion_sha256=file_hash(resolve(plan['stage1_output'])/'completion.json')),
        source_sha256={p.name: file_hash(p) for p in [Path(__file__), Path(__file__).with_name('stage1_measure.py')]})
    (output/'summary.json').write_text(json.dumps(json_safe(summary), ensure_ascii=False, indent=2, allow_nan=False),
                                       encoding='utf-8')
    (output/'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')
    (output/'stage2.used.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')
    (output/'completion.json').write_text(json.dumps(dict(complete=True, formal_quantitation_validated=False,
        artifacts={p.relative_to(output).as_posix(): file_hash(p) for p in sorted(output.rglob('*')) if p.is_file()}),
        ensure_ascii=False, indent=2), encoding='utf-8')
    return result, pd.DataFrame(frames), summary, models


def tube_means(result, metric, controls):
    """One row per physical tube: device mean of the metric (devices are repeat readings, not replicates)."""
    assigned = result[result.assigned.astype(bool) & result.available.astype(bool)]
    rows = []
    for scope, part in (('qc_pass_only', assigned[assigned.qc_pass.astype(bool)]),
                        ('diagnostic_all_available', assigned)):
        for code, g in part.groupby('code', sort=False):
            first = g.iloc[0]
            has_delta = 'delta_vs_control' in g and g.delta_vs_control.notna().any()
            row = dict(scope=scope, order=int(first['order']), code=code, experiment=first['experiment'],
                       group=first['group'], group_key=first['group_key'], n_devices=int(g.device_id.nunique()),
                       devices=','.join(sorted(g.device_id)), metric_mean=float(g[metric].mean()),
                       metric_device_sd=float(g[metric].std(ddof=1)) if len(g) > 1 else None,
                       delta_vs_control_mean=float(g.delta_vs_control.mean()) if has_delta else None,
                       control_group=controls.get(first['group_key']), hplc_id=first.get('hplc_id'))
            for col in ('hplc_tpa_uM', 'hplc_mhet_uM', 'hplc_bhet_uM', 'hplc_hplus_equivalent_uM', 'hplc_total_monomer_uM'):
                if col in g:
                    row[col] = first[col]
            for prefix in ('direct', 'controlled'):
                col = prefix + '_estimate_uM'
                if col in g:
                    values = g[col].dropna()
                    row[col + '_device_mean'] = float(values.mean()) if len(values) == len(g) else None
                    row[prefix + '_censored'] = '; '.join(sorted({str(v) for v in g[prefix + '_censored'].dropna()
                                                                  if str(v) and str(v) != 'nan'}))
            rows.append(row)
    if not rows:
        return pd.DataFrame(columns=['scope', 'order', 'code', 'group_key', 'metric_mean', 'control_group', 'hplc_id'])
    return pd.DataFrame(rows).sort_values(['scope', 'order']).reset_index(drop=True)


def group_tests(tubes):
    out = []
    for key, g in tubes.groupby('group_key', sort=False):
        control = g.control_group.iloc[0]
        row = dict(group=key, n_tubes=int(len(g)), mean=float(g.metric_mean.mean()),
                   sd=float(g.metric_mean.std(ddof=1)) if len(g) > 1 else None, control_group=control)
        ref = tubes[tubes.group_key.eq(control)] if isinstance(control, str) else tubes.iloc[:0]
        if len(ref) and control != key:
            row.update(control_n=int(len(ref)), delta_vs_control=float(g.metric_mean.mean() - ref.metric_mean.mean()))
            if len(g) > 1 and len(ref) > 1:
                test = stats.ttest_ind(g.metric_mean, ref.metric_mean, equal_var=False)
                row['welch_p'] = float(test.pvalue) if np.isfinite(test.pvalue) else None
        out.append(row)
    return out


def summarise(result, tubes, models, metric, plan, mode, limit):
    assigned = result[result.assigned.astype(bool)]
    devices = {}
    for device_id in sorted(assigned.device_id.unique()):
        part = assigned[assigned.device_id.eq(device_id)]
        info = dict(frames_assigned=int(part.photo_index.nunique()),
                    tubes_available=int(part.available.astype(bool).sum()),
                    tubes_qc_pass=int((part.available.astype(bool) & part.qc_pass.astype(bool)).sum()),
                    tubes_total=int(len(part)))
        entry = models.get(device_id, {})
        if entry.get('status') == 'fit':
            info.update(stage1_fit_scope=entry['fit_scope'], stage1_zero_response=entry['zero_response'],
                        stage1_max_response=entry['max_response'], stage1_no_acid_mean=entry['stage1_no_acid_mean'],
                        stage1_no_acid_sd=entry['stage1_no_acid_sd'], stage1_no_acid_n=entry['stage1_no_acid_n'],
                        stage1_lod_uM=entry['limits'].get('lod_uM'), stage1_loq_uM=entry['limits'].get('loq_uM'),
                        bootstrap_unidentified=entry['unidentified_draws'])
        devices[device_id] = info
    scopes = {}
    available = assigned[assigned.available.astype(bool)]
    for scope in ('qc_pass_only', 'diagnostic_all_available'):
        part = tubes[tubes.scope.eq(scope)] if len(tubes) else tubes
        rows = available[available.qc_pass.astype(bool)] if scope == 'qc_pass_only' else available
        pivot = rows.pivot_table(index='code', columns='device_id', values=metric).dropna() if len(rows) else pd.DataFrame()
        agreement = dict(status='unavailable', paired_tubes=int(len(pivot)))
        if pivot.shape[1] >= 2 and len(pivot) >= 4:
            agreement = dict(status='available', paired_tubes=int(len(pivot)), devices=list(pivot.columns),
                             icc_2_1=icc_2_1(pivot.to_numpy(float)))
        per_device = {}
        if 'hplc_hplus_equivalent_uM' in rows:
            for device_id, g in rows[rows.hplc_id.notna()].groupby('device_id'):
                per_device[device_id] = correlation(g, metric)
        mean_rows = part[part.hplc_id.notna()].rename(columns={'metric_mean': metric}) if len(part) else part
        scopes[scope] = dict(tubes=int(len(part)), device_agreement=agreement,
                             group_tests=group_tests(part) if len(part) else [],
                             hplc_correlation=dict(per_device=per_device,
                                                   device_mean=correlation(mean_rows, metric) if len(part) else
                                                   dict(status='unavailable', n=0)))
    warnings = [
        'EXPLORATORY: 2단계 탐색 결과이며 촬영/분석 동결·독립 Validation 통과를 대신하지 않습니다.',
        '세 기기는 같은 튜브를 반복 측정한 것이므로 튜브 단위 평균을 독립 단위로 사용합니다.',
        'HPLC 비교의 H+ 등가는 2·TPA + MHET + 0·BHET이며 자유 H+·pH·PET 질량 감소가 아닙니다.',
        '사진–튜브 배정은 사용자 확인 전까지 잠정입니다(photo_mapping.confirmed_by_user).',
    ]
    if mode == 'stage1_reference':
        warnings += ['1단계(다른 날) 명목 HCl 검량곡선을 적용한 값입니다. 색상표 QC 실패 사진의 값은 진단용입니다.',
                     '구간은 1단계 평균곡선 부트스트랩만 반영하며 개별 시료 95% 예측구간이 아닙니다.',
                     '검량 응답 범위 밖 값은 외삽하지 않고 경계 표시로 남깁니다.']
    else:
        warnings += ['2단계 공통 기준사진에 대한 상대 보정이며 농도(µM) 환산은 하지 않습니다.',
                     '기준사진 자체의 잔차 0은 독립적인 색 정확도 검증이 아닙니다.']
    return dict(workflow='stage2_exploratory', access='EXPLORATORY', synthetic=False, metric=metric,
                target_mode=mode, delta_e_limit=limit,
                concentration_unit='uM nominal HCl-equivalent acid (stage-one curve)' if mode == 'stage1_reference' else None,
                photo_mapping=dict(photo_map_csv=plan.get('photo_map_csv'),
                                   first_assigned_photo_index=plan.get('first_assigned_photo_index'),
                                   excluded_photo_indices=plan.get('excluded_photo_indices', []),
                                   rule='order 2k-1 = left, 2k = right of k-th assigned photo',
                                   basis=plan.get('photo_mapping_basis'),
                                   confirmed_by_user=bool(plan.get('photo_mapping_confirmed', False))),
                devices=devices, scopes=scopes,
                individual_prediction_intervals_available=False, formal_quantitation_validated=False,
                warnings=warnings)


def correlation(sub, metric):
    sub = sub.dropna(subset=[metric, 'hplc_hplus_equivalent_uM'])
    if len(sub) < 4 or sub.hplc_hplus_equivalent_uM.nunique() < 3:
        return dict(status='unavailable', n=int(len(sub)))
    rho = stats.spearmanr(sub[metric], sub.hplc_hplus_equivalent_uM)
    tau = stats.kendalltau(sub[metric], sub.hplc_hplus_equivalent_uM)
    r = stats.pearsonr(sub[metric], sub.hplc_hplus_equivalent_uM)
    return dict(status='available', n=int(len(sub)), spearman_rho=float(rho.statistic), spearman_p=float(rho.pvalue),
                kendall_tau=float(tau.statistic), kendall_p=float(tau.pvalue),
                pearson_r=float(r.statistic), pearson_p=float(r.pvalue),
                note='소표본 탐색 상관이며 방법 간 일치도(Bland-Altman) 검증이 아닙니다.')


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value
