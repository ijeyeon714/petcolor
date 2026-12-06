"""Owner-isolated web routes for the EXPLORATORY stage-two tube reading.

The routes only collect inputs and call ``stage2.run_stage2``; every number
shown in the browser comes from that engine's output files.  Rules kept here:

* a stage-two job must reference a *completed* stage-one job of the same
  visitor; the needed stage-one files are copied into the job and checked
  against that job's ``completion.json`` hashes, so later changes cannot alter
  the reference;
* the photo -> tube mapping (sorted file names, first assigned photo, excluded
  photos) is computed by the engine's ``assign_photos`` and returned for
  review; a job cannot be created without the explicit confirmation flag;
* ``session_reference`` (default) never converts to uM; ``stage1_reference``
  is a cross-session diagnostic whose curve values stay diagnostic-only;
* upload size, photo count, name and owner checks mirror the stage-one routes.
"""
import hashlib
import io
import json
from pathlib import Path
import secrets
import shutil
import time

import numpy as np
import pandas as pd
from fastapi import Depends, HTTPException, Request

from .config import InputError, file_hash
from .stage1_inputs import safe_name
from .stage2 import assign_photos, json_safe, match_hplc, read_hplc, read_order, read_photo_map, run_stage2

STAGE1_FILES = ('measurements.csv', 'curves.json', 'reference_target.json', 'stage1.used.json', 'completion.json')
METRICS = ('b_star', 'log_RG')
TARGET_MODES = ('session_reference', 'stage1_reference')
MAX_TABLE_BYTES = 256 * 1024
MAX_ORDER_ROWS = 400
MAX_DEVICE_PHOTOS = 100
MAX_JOB_PHOTOS = 200
RESULT_FILES = ('tube_means.csv', 'tube_results.csv', 'frame_qc.csv', 'summary.json', 'reference_target.json',
                'provenance.json', 'stage2.used.json', 'completion.json', 'web/tables.json', 'web/manifest.json')
DIAGNOSTIC_NOTICE = ('1단계 곡선 진단 모드: 다른 날 촬영한 1단계 기준사진·명목 HCl 곡선을 적용합니다. '
                     '세션 간 색상표 QC를 통과하지 못한 값은 진단용이며 농도로 보고하지 않습니다.')


def stage1_source(lookup, user, job_id):
    """A completed stage-one job of this visitor, with the files stage two reads."""
    if not isinstance(job_id, str):
        raise HTTPException(400, '참조할 1단계 작업을 선택하세요.')
    try:
        folder, data = lookup(job_id, user)
    except HTTPException:
        raise HTTPException(400, '같은 사용자의 완료된 1단계 작업만 참조할 수 있습니다.') from None
    if data.get('mode') != 'stage1' or data.get('state') != 'completed':
        raise HTTPException(400, '같은 사용자의 완료된 1단계 작업만 참조할 수 있습니다.')
    output = folder/'output'
    if any(not (output/name).is_file() for name in STAGE1_FILES):
        raise HTTPException(400, '1단계 결과에 2단계가 읽을 파일이 없습니다.')
    plan = json.loads((output/'stage1.used.json').read_text(encoding='utf-8'))
    target = json.loads((output/'reference_target.json').read_text(encoding='utf-8'))
    return output, plan, target


def read_table(raw, label):
    if len(raw) > MAX_TABLE_BYTES:
        raise InputError(f'{label} CSV는 256KB 이하여야 합니다.')
    return raw


def check_hplc(raw):
    try:
        table = pd.read_csv(io.BytesIO(raw), encoding='utf-8-sig')
    except (ValueError, UnicodeError) as exc:
        raise InputError('HPLC CSV를 읽을 수 없습니다. UTF-8 CSV인지 확인하세요.') from exc
    need = ['hplc_id', 'tpa_uM', 'mhet_uM', 'bhet_uM']
    if not set(need) <= set(table.columns):
        raise InputError('HPLC CSV 머리글에는 hplc_id, tpa_uM, mhet_uM, bhet_uM 열이 필요합니다.')
    if table.hplc_id.isna().any() or table.hplc_id.astype(str).str.strip().eq('').any():
        raise InputError('HPLC CSV의 hplc_id에 빈 칸이 있습니다.')
    if table.hplc_id.astype(str).duplicated().any():
        raise InputError('HPLC CSV의 hplc_id가 중복됩니다.')
    for column in need[1:]:
        values = pd.to_numeric(table[column], errors='coerce')
        if values.isna().any() or not np.isfinite(values).all():
            raise InputError(f'HPLC CSV의 {column} 열은 모든 행이 숫자여야 합니다. 측정하지 않은 값은 해당 행을 빼고 올리세요.')
    return read_hplc(io.BytesIO(raw))


def tube(entry):
    return dict(order=entry['order'], code=entry['code'], group=entry['group']) if entry else None


def build_plan(raw_plan, order, stage1_plan, stage1_target, hplc, *, require_confirmation, photo_map=None):
    """Validate the browser plan and produce the engine config plus a mapping preview.

    ``photo_map`` (raw CSV bytes) is the engine's explicit photo_index,left_code,right_code
    table; without it the engine's first-index rule is used.  Either way the preview is
    produced by the engine functions, not re-derived here.
    """
    if not isinstance(raw_plan, dict):
        raise InputError('2단계 설정 형식이 올바르지 않습니다.')
    mode = raw_plan.get('target_mode', 'session_reference')
    if mode not in TARGET_MODES:
        raise InputError('target_mode는 session_reference 또는 stage1_reference입니다.')
    metric = raw_plan.get('metric', 'b_star')
    if metric not in METRICS:
        raise InputError('2단계 색 지표는 b* 또는 log(R/G)만 지원합니다.')
    if mode == 'stage1_reference':
        if stage1_target.get('basis') != 'relative_photo':
            raise InputError('1단계 곡선 진단은 공통 기준사진(상대 보정) 1단계 결과에만 적용할 수 있습니다.')
        if stage1_plan.get('metric', 'b_star') != metric:
            raise InputError('1단계 곡선 진단에는 1단계 작업과 같은 색 지표를 사용해야 합니다.')
    known = {d['id']: d['name'] for d in stage1_plan.get('devices', [])}
    devices = raw_plan.get('devices')
    if not isinstance(devices, list) or not devices:
        raise InputError('사진을 올릴 기기를 하나 이상 선택하세요.')
    ids = [d.get('id') if isinstance(d, dict) else None for d in devices]
    if len(set(ids)) != len(ids) or any(i not in known for i in ids):
        raise InputError('2단계 기기는 참조한 1단계 작업의 기기 중에서 한 번씩만 선택하세요.')
    first = raw_plan.get('first_assigned_photo_index')
    if photo_map is not None:
        first = None  # the explicit map decides every photo; the first-index rule is not used
    elif not isinstance(first, int) or isinstance(first, bool) or first < 0:
        raise InputError('첫 배정 사진 번호(0부터)를 지정하거나 사진 배정 CSV를 올리세요.')
    excluded = raw_plan.get('excluded_photo_indices', []) if photo_map is None else []
    if (not isinstance(excluded, list) or len(set(excluded)) != len(excluded)
            or any(not isinstance(i, int) or isinstance(i, bool) or i < 0 for i in excluded)):
        raise InputError('제외할 사진 번호는 중복 없는 0 이상의 정수 목록이어야 합니다.')
    total, engine_devices, preview = 0, [], []
    for device in devices:
        names = device.get('photos')
        if not isinstance(names, list) or not names:
            raise InputError(f'{known[device["id"]]}: 원본 사진을 선택하세요.')
        names = [safe_name(n) for n in names]
        if len({n.casefold() for n in names}) != len(names):
            raise InputError(f'{known[device["id"]]}: 같은 이름(대소문자 무시)의 사진이 있습니다.')
        if len(names) > MAX_DEVICE_PHOTOS:
            raise InputError(f'기기마다 원본 사진은 최대 {MAX_DEVICE_PHOTOS}장입니다.')
        total += len(names)
        # Same ordering as the engine's directory listing (code-point sort of file names).
        ordered = sorted(names)
        if any(i >= len(ordered) for i in excluded):
            raise InputError(f'{known[device["id"]]}: 제외할 사진 번호가 사진 수({len(ordered)}장)를 넘습니다.')
        if photo_map is not None:
            assignment, unassigned = read_photo_map(photo_map, order, len(ordered))
        else:
            assignment, unassigned = assign_photos(order, ordered, first, excluded)
        frames = []
        for index, name in enumerate(ordered):
            pair = assignment.get(index)
            frames.append(dict(photo_index=index, name=name, assigned=pair is not None,
                               excluded=photo_map is None and index in excluded,
                               left=tube(pair[0]) if pair else None, right=tube(pair[1]) if pair else None))
        engine_devices.append(dict(id=device['id'], name=known[device['id']], folder=device['id']))
        preview.append(dict(id=device['id'], name=known[device['id']], photo_count=len(ordered),
                            unassigned=unassigned, frames=frames))
    if total > MAX_JOB_PHOTOS:
        raise InputError(f'한 작업에는 원본 사진 최대 {MAX_JOB_PHOTOS}장까지 등록할 수 있습니다.')
    groups = list(dict.fromkeys(r['group_key'] for r in order))
    controls = raw_plan.get('controls', {}) or {}
    if (not isinstance(controls, dict) or any(k not in groups or v not in groups for k, v in controls.items())):
        raise InputError('대조군 지정은 촬영순서의 처리군 키끼리만 연결할 수 있습니다.')
    reference = raw_plan.get('reference_device') or stage1_plan.get('reference_device')
    if reference not in ids:
        reference = ids[0]
    session_photo = raw_plan.get('session_reference_photo_index')
    if session_photo is not None:
        count = next(d['photo_count'] for d in preview if d['id'] == reference)
        if (mode != 'session_reference' or not isinstance(session_photo, int) or isinstance(session_photo, bool)
                or not 0 <= session_photo < count):
            raise InputError('세션 기준사진 번호는 세션 기준 모드에서 기준 기기의 사진 번호(0부터) 안이어야 합니다.')
    registration = raw_plan.get('registration_photo_index')
    if registration is not None and (not isinstance(registration, int) or isinstance(registration, bool)
                                     or not 0 <= registration < min(d['photo_count'] for d in preview)):
        raise InputError('좌표 등록 시작 사진 번호는 모든 기기의 사진 번호(0부터) 안이어야 합니다.')
    basis =raw_plan.get('photo_mapping_basis', '')
    if not isinstance(basis, str) or len(basis) > 1000:
        raise InputError('사진 배정 근거 메모는 1,000자 이하의 글이어야 합니다.')
    confirmed = raw_plan.get('photo_mapping_confirmed') is True
    if require_confirmation and not confirmed:
        raise InputError('사진–튜브 배정표를 확인하고 확인란을 선택해야 분석을 만들 수 있습니다.')
    config = dict(schema_version=1, dataset='Colorimetric-Exploratory-Stage2', metric=metric,
                  delta_e_limit=float(stage1_plan.get('delta_e_limit', 5.)), bootstrap_n=1000,
                  photo_root='photos', order_csv='order.csv', stage1_output='stage1',
                  excluded_photo_indices=sorted(excluded),
                  photo_mapping_confirmed=confirmed,
                  photo_mapping_basis=basis.strip() or 'web: 사용자가 배정표를 확인함',
                  controls=controls, devices=engine_devices, target_mode=mode, reference_device=reference)
    if hplc is not None:
        config['hplc_csv'] = 'hplc.csv'
    if photo_map is not None:
        config['photo_map_csv'] = 'photo_map.csv'
    else:
        config['first_assigned_photo_index'] = first
    if session_photo is not None:
        config['session_reference_photo_index'] = session_photo
    if registration is not None:
        config['registration_photo_index'] = registration
    hplc_ids = set(hplc.hplc_id.astype(str)) if hplc is not None else set()
    matches = {r['code']: match_hplc(r['code'], hplc_ids) for r in order} if hplc is not None else {}
    response = dict(target_mode=mode, metric=metric, reference_device=reference,
                    session_reference_photo_index=session_photo, registration_photo_index=registration,
                    first_assigned_photo_index=first, excluded_photo_indices=sorted(excluded),
                    order=[{k: r[k] for k in ('order', 'code', 'experiment', 'group', 'group_key')} for r in order],
                    groups=groups, controls=controls, devices=preview,
                    hplc=dict(provided=hplc is not None, rows=int(len(hplc)) if hplc is not None else 0,
                              matched={k: v for k, v in matches.items() if v},
                              unmatched_codes=[k for k, v in matches.items() if not v]),
                    photo_map_provided=photo_map is not None,
                    rule=('사진 배정 CSV(photo_index,left_code,right_code)를 그대로 적용; 사진 번호는 정렬된 파일명 기준 0부터'
                          if photo_map is not None else
                          '정렬된 파일명 기준 k번째 배정 사진: 왼쪽 = 촬영순서 2k-1, 오른쪽 = 2k'),
                    notices=['EXPLORATORY: 2단계 탐색 결과는 동결·독립 Validation을 대신하지 않습니다.',
                             '세션 기준 모드는 농도(µM)로 환산하지 않습니다.' if mode == 'session_reference'
                             else DIAGNOSTIC_NOTICE])
    return config, response


def render_figures(output, web, summary):
    """Server-side figures from the engine tables only (no new statistics)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    font = next((n for n in ('Malgun Gothic', 'Noto Sans CJK KR', 'AppleGothic') if n in fonts), 'DejaVu Sans')
    plt.rcParams.update({'font.family': font, 'font.size': 9.5, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.unicode_minus': False})
    metric = summary['metric']
    label = 'b*' if metric == 'b_star' else 'log(R/G)'
    colors = ['#2a78d6', '#eb6834', '#1baf7a', '#8a5cc2']
    tubes = pd.read_csv(output/'tube_means.csv', encoding='utf-8-sig')
    rows = pd.read_csv(output/'tube_results.csv', encoding='utf-8-sig')
    frames = pd.read_csv(output/'frame_qc.csv', encoding='utf-8-sig')
    devices = sorted(rows.device_id.dropna().unique())
    names = {d: (rows[rows.device_id.eq(d)].device_name.iloc[0] if font != 'DejaVu Sans' else d) for d in devices}
    made = []
    scope = 'qc_pass_only' if len(tubes) and tubes.scope.eq('qc_pass_only').any() else 'diagnostic_all_available'
    part = tubes[tubes.scope.eq(scope)].sort_values('order') if len(tubes) else tubes
    if len(part):
        fig, axes = plt.subplots(2, 1, figsize=(max(8, .34 * len(part) + 2), 7), sharex=True)
        x = np.arange(len(part))
        position = dict(zip(part.code, x))
        for color, device in zip(colors, devices):
            sub = rows[rows.device_id.eq(device) & rows.assigned.astype(bool) & rows.available.astype(bool)
                       & rows.code.isin(position)]
            if scope == 'qc_pass_only':
                sub = sub[sub.qc_pass.astype(bool)]
            axes[0].scatter(sub.code.map(position), sub[metric], s=14, alpha=.7, color=color, label=names[device])
        axes[0].scatter(x, part.metric_mean, marker='_', s=260, color='#111', label='튜브 평균 (기기 평균)')
        axes[0].set_ylabel(label)
        axes[0].legend(fontsize=7.5, frameon=False, ncol=4)
        delta = pd.to_numeric(part.delta_vs_control_mean, errors='coerce')
        axes[1].bar(x, delta.fillna(0), color=np.where(delta.isna(), '#ffffff', '#5b7fbd'),
                    edgecolor=np.where(delta.isna(), '#bbbbbb', '#5b7fbd'))
        axes[1].axhline(0, color='#555', lw=.8)
        axes[1].set_ylabel(f'Δ{label} vs 대조군')
        axes[1].set_xticks(x, [str(c) for c in part.code], rotation=90, fontsize=7)
        bounds = [i for i in range(1, len(part)) if part.group_key.iloc[i] != part.group_key.iloc[i - 1]]
        for ax in axes:
            ax.grid(alpha=.15)
            for b in bounds:
                ax.axvline(b - .5, color='#ccc', lw=.7)
        scope_text = 'QC 통과 관측만' if scope == 'qc_pass_only' else '진단: QC 실패 포함'
        fig.suptitle(f'2단계 튜브별 {label} · 대조군 차이 ({scope_text}) — EXPLORATORY, 농도 아님', fontsize=11)
        fig.tight_layout()
        fig.savefig(web/'tubes_and_controls.png', dpi=150)
        plt.close(fig)
        made.append(dict(path='web/tubes_and_controls.png', title=f'튜브별 {label}와 대조군 차이',
                         caption='점은 기기별 관측, 가로선은 튜브 평균(독립 단위)입니다. 빈 막대는 대조군 미지정입니다.'))
    if len(frames):
        fig, ax = plt.subplots(figsize=(8, 3.6))
        for color, device in zip(colors, devices):
            f = frames[frames.device_id.eq(device)].sort_values('photo_index')
            values = pd.to_numeric(f.get('delta_e00_mean'), errors='coerce') if 'delta_e00_mean' in f else f.photo_index * np.nan
            ax.plot(f.photo_index, values, 'o-', ms=3.5, lw=.8, color=color, label=names[device])
            failed = f[~f.available.astype(bool)]
            ax.scatter(failed.photo_index, np.zeros(len(failed)), marker='x', color=color)
        ax.axhline(summary['delta_e_limit'], color='#b44a42', ls='--', lw=1, label='QC 한계')
        ax.set(xlabel='사진 번호 (정렬된 파일명, 0부터)', ylabel='LOPO 평균 ΔE00',
               title='24패치 색상표 잔차 (기준사진 대비 상대값, x = 측정 실패)')
        ax.grid(alpha=.15)
        ax.legend(fontsize=7.5, frameon=False)
        fig.tight_layout()
        fig.savefig(web/'frame_qc.png', dpi=150)
        plt.close(fig)
        made.append(dict(path='web/frame_qc.png', title='사진별 색상표 QC',
                         caption='상대 보정 잔차입니다. 절대 색 정확도 검증이 아닙니다.'))
    if len(part) and 'hplc_hplus_equivalent_uM' in part and part.hplc_hplus_equivalent_uM.notna().sum() >= 2:
        fig, ax = plt.subplots(figsize=(5.4, 4.2))
        sub = part[part.hplc_hplus_equivalent_uM.notna()]
        ax.scatter(sub.hplc_hplus_equivalent_uM, sub.metric_mean, s=22, color='#2a78d6')
        for _, r in sub.iterrows():
            ax.annotate(str(r.code), (r.hplc_hplus_equivalent_uM, r.metric_mean), fontsize=6.5,
                        xytext=(3, 2), textcoords='offset points')
        ax.set(xlabel='HPLC 산 당량 2·TPA + MHET (µM)', ylabel=f'튜브 평균 {label}',
               title='HPLC 대비 순위 비교 (탐색, 일치도 검증 아님)')
        ax.grid(alpha=.15)
        fig.tight_layout()
        fig.savefig(web/'hplc_rank.png', dpi=150)
        plt.close(fig)
        made.append(dict(path='web/hplc_rank.png', title='HPLC 산 당량과 튜브 평균',
                         caption='2·TPA + MHET는 화학양론적 산 당량이며 자유 H⁺·pH·PET 질량 감소가 아닙니다.'))
    return made


def records(table, columns):
    present = [c for c in columns if c in table]
    return json.loads(table[present].to_json(orient='records', force_ascii=False))


def execute_stage2(folder, progress):
    """Worker body: run the engine, then add browser tables and figures beside its output."""
    def step(message):
        progress('measurement' if '측정' in message else 'analysis', message)
    output = folder/'output'
    _, _, summary, _ = run_stage2(folder/'input/stage2.json', output, progress=step)
    progress('figures', '결과 표·그림을 정리하는 중')
    web = output/'web'
    web.mkdir()
    tubes = pd.read_csv(output/'tube_means.csv', encoding='utf-8-sig')
    rows = pd.read_csv(output/'tube_results.csv', encoding='utf-8-sig')
    frames = pd.read_csv(output/'frame_qc.csv', encoding='utf-8-sig')
    sides = rows.pivot_table(index=['device_id', 'photo_index'], columns='side', values='code', aggfunc='first')
    frames = frames.merge(sides.rename(columns={'left': 'left_code', 'right': 'right_code'}).reset_index(),
                          on=['device_id', 'photo_index'], how='left')
    tube_columns = ['scope', 'order', 'code', 'experiment', 'group', 'group_key', 'n_devices', 'devices',
                    'metric_mean', 'metric_device_sd', 'delta_vs_control_mean', 'control_group', 'hplc_id',
                    'hplc_tpa_uM', 'hplc_mhet_uM', 'hplc_bhet_uM', 'hplc_hplus_equivalent_uM',
                    'direct_estimate_uM_device_mean', 'direct_censored',
                    'controlled_estimate_uM_device_mean', 'controlled_censored']
    frame_columns = ['device_id', 'device_name', 'photo_index', 'photo_name', 'assigned', 'available',
                     'chart_qc_pass', 'delta_e00_mean', 'delta_e00_max', 'self_reference_target', 'reason',
                     'left_code', 'right_code']
    tables = dict(tube_means=records(tubes, tube_columns), frames=records(frames, frame_columns))
    (web/'tables.json').write_text(json.dumps(tables, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    figures = render_figures(output, web, summary)
    # Exact input tables beside the results, so the confirmed photo map travels with the download.
    (web/'inputs').mkdir()
    for name in ('stage2.json', 'order.csv', 'photo_map.csv', 'hplc.csv'):
        if (folder/'input'/name).is_file():
            shutil.copyfile(folder/'input'/name, web/'inputs'/name)
    manifest = dict(note='브라우저 표시용 표·그림과 입력 표 사본. 엔진 출력(tube_means.csv 등)과 작업 입력에서만 만들었으며 '
                         'completion.json 해시 목록 밖에 있습니다.',
                    engine_completion_sha256=file_hash(output/'completion.json'),
                    files={p.relative_to(output).as_posix(): file_hash(p) for p in sorted(web.rglob('*')) if p.is_file()})
    (web/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    overlays = [p.relative_to(output).as_posix() for p in sorted((output/'overlays').glob('*.png'))]
    files = ([n for n in RESULT_FILES if (output/n).is_file()] + [f['path'] for f in figures]
             + [p.relative_to(output).as_posix() for p in sorted((web/'inputs').iterdir())])
    tube_count = int(tubes.scope.eq('qc_pass_only').sum()) if len(tubes) else 0
    return json_safe(dict(summary, workflow='stage2_exploratory', figures=figures, overlays=overlays, files=files,
                          frame_count=int(len(frames)), tube_count_qc_pass=tube_count,
                          stage1_job_id=json.loads((folder/'input/web.json').read_text(encoding='utf-8'))['stage1_job_id']))


def register_stage2_routes(app, *, owner, jobs, read_capped, lookup, write_status, active, lock, executor,
                           worker, maximum_bytes, min_free_bytes=0):
    async def read_request(request, user, *, require_confirmation):
        await read_capped(request)
        async with request.form(max_files=3, max_fields=1, max_part_size=1024**2) as form:
            order_file, hplc_file, map_file = form.get('order'), form.get('hplc'), form.get('photo_map')
            if order_file is None or not hasattr(order_file, 'read'):
                raise HTTPException(400, '촬영순서 CSV(촬영 순서, 코드, 실험, 처리군)를 선택하세요.')
            try:
                order_raw = read_table(await order_file.read(), '촬영순서')
                hplc_raw = (read_table(await hplc_file.read(), 'HPLC')
                            if hplc_file is not None and hasattr(hplc_file, 'read') else None)
                map_raw = (read_table(await map_file.read(), '사진 배정')
                           if map_file is not None and hasattr(map_file, 'read') else None)
                raw_plan = json.loads(str(form.get('plan', '')))
            except InputError as exc:
                raise HTTPException(413, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(400, '2단계 설정 JSON을 읽을 수 없습니다.') from exc
        if not isinstance(raw_plan, dict):
            raise HTTPException(400, '2단계 설정 형식이 올바르지 않습니다.')
        output, stage1_plan, stage1_target = stage1_source(lookup, user, raw_plan.get('stage1_job_id'))
        try:
            order = read_order(order_raw)
            if len(order) > MAX_ORDER_ROWS:
                raise InputError(f'촬영순서는 최대 {MAX_ORDER_ROWS}행입니다.')
            hplc = check_hplc(hplc_raw) if hplc_raw else None
            config, preview = build_plan(raw_plan, order, stage1_plan, stage1_target, hplc,
                                         require_confirmation=require_confirmation, photo_map=map_raw or None)
        except (InputError, KeyError, TypeError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return dict(order_raw=order_raw, hplc_raw=hplc_raw, map_raw=map_raw or None, raw_plan=raw_plan,
                    config=config, preview=preview,
                    stage1_output=output, stage1_job_id=raw_plan['stage1_job_id'])

    @app.get('/api/stage2/references')
    def references(user=Depends(owner)):
        """This visitor's completed stage-one jobs that stage two can reference."""
        found = []
        for path in jobs.glob('*/status.json'):
            try:
                data = json.loads(path.read_text(encoding='utf-8'))
            except (ValueError, OSError):
                continue
            if data.get('owner') != user or data.get('mode') != 'stage1' or data.get('state') != 'completed':
                continue
            output = path.parent/'output'
            try:
                plan = json.loads((output/'stage1.used.json').read_text(encoding='utf-8'))
                target = json.loads((output/'reference_target.json').read_text(encoding='utf-8'))
            except (ValueError, OSError):
                continue
            result = data.get('result', {})
            found.append(dict(job_id=data['job_id'], created_at=data['created_at'],
                              frame_count=result.get('frame_count'), sample_count=result.get('sample_count'),
                              metric=plan.get('metric', 'b_star'), reference_basis=target.get('basis'),
                              reference_device=plan.get('reference_device'),
                              devices=[dict(id=d['id'], name=d['name']) for d in plan.get('devices', [])]))
        return sorted(found, key=lambda r: r['created_at'], reverse=True)[:10]

    @app.get('/api/stage2/jobs')
    def recent(user=Depends(owner)):
        found = []
        for path in jobs.glob('*/status.json'):
            try:
                data = json.loads(path.read_text(encoding='utf-8'))
            except (ValueError, OSError):
                continue
            if data.get('owner') == user and data.get('mode') == 'stage2':
                found.append(dict(job_id=data['job_id'], state=data['state'], created_at=data['created_at'],
                                  target_mode=data.get('target_mode'), expected_photos=data.get('expected_photos'),
                                  stage1_job_id=data.get('stage1_job_id')))
        return sorted(found, key=lambda r: r['created_at'], reverse=True)[:10]

    @app.post('/api/stage2/preview')
    async def preview(request: Request, user=Depends(owner)):
        """Return the engine's photo -> tube assignment for review; nothing is stored."""
        parsed = await read_request(request, user, require_confirmation=False)
        return parsed['preview']

    @app.post('/api/stage2/jobs')
    async def create(request: Request, user=Depends(owner)):
        if shutil.disk_usage(jobs).free < min_free_bytes:
            raise HTTPException(507, '결과 저장 공간이 부족합니다.')
        parsed = await read_request(request, user, require_confirmation=True)
        source = parsed['stage1_output']
        completion = json.loads((source/'completion.json').read_text(encoding='utf-8')).get('artifacts', {})
        for name in STAGE1_FILES[:-1]:
            if completion.get(name) != file_hash(source/name):
                raise HTTPException(409, f'1단계 결과 파일({name})이 완료 기록의 해시와 다릅니다.')
        with lock:
            unfinished = 0
            for file in jobs.glob('*/status.json'):
                try:
                    previous = json.loads(file.read_text(encoding='utf-8'))
                    unfinished += previous.get('owner') == user and previous.get('state') == 'uploading'
                except (ValueError, OSError):
                    continue
            if unfinished >= 20:
                raise HTTPException(429, '완료하지 않은 업로드가 많습니다. 기존 작업을 완료하세요.')
            job = secrets.token_hex(16)
            folder = jobs/job
            inputs = folder/'input'
            (inputs/'stage1').mkdir(parents=True)
            for name in STAGE1_FILES:
                shutil.copyfile(source/name, inputs/'stage1'/name)
            (inputs/'order.csv').write_bytes(parsed['order_raw'])
            if parsed['hplc_raw']:
                (inputs/'hplc.csv').write_bytes(parsed['hplc_raw'])
            if parsed['map_raw']:
                (inputs/'photo_map.csv').write_bytes(parsed['map_raw'])
            (inputs/'stage2.json').write_text(json.dumps(parsed['config'], ensure_ascii=False, indent=2,
                                                         allow_nan=False), encoding='utf-8')
            declared = {d['id']: d['photos'] for d in parsed['raw_plan']['devices']}
            (inputs/'web.json').write_text(json.dumps(dict(stage1_job_id=parsed['stage1_job_id'], photos=declared,
                                                           mapping=parsed['preview']), ensure_ascii=False,
                                                      allow_nan=False), encoding='utf-8')
            data = dict(job_id=job, owner=user, mode='stage2', state='uploading', stage='uploading',
                        message='2단계 원본 사진을 나누어 업로드하는 중', received_photos=0,
                        expected_photos=sum(len(v) for v in declared.values()),
                        target_mode=parsed['config']['target_mode'], stage1_job_id=parsed['stage1_job_id'],
                        created_at=time.time(), updated_at=time.time())
            write_status(folder, data)
        return dict({k: v for k, v in data.items() if k != 'owner'}, mapping=parsed['preview'])

    @app.get('/api/stage2/jobs/{job_id}/mapping')
    def mapping(job_id: str, user=Depends(owner)):
        folder, data = lookup(job_id, user)
        if data.get('mode') != 'stage2':
            raise HTTPException(404, '2단계 작업을 찾을 수 없습니다.')
        return json.loads((folder/'input/web.json').read_text(encoding='utf-8'))['mapping']

    @app.post('/api/stage2/jobs/{job_id}/photos')
    async def upload(job_id: str, request: Request, user=Depends(owner)):
        folder, data = lookup(job_id, user)
        if data.get('mode') != 'stage2' or data['state'] != 'uploading':
            raise HTTPException(409, '사진 업로드 단계의 2단계 작업이 아닙니다.')
        await read_capped(request)
        async with request.form(max_files=16, max_fields=1, max_part_size=64*1024**2) as form:
            declared = json.loads((folder/'input/web.json').read_text(encoding='utf-8'))['photos']
            device_id = str(form.get('device_id', ''))
            if device_id not in declared:
                raise HTTPException(400, '등록된 기기를 선택하세요.')
            names = set(declared[device_id])
            incoming, seen = [], set()
            for photo in form.getlist('photos'):
                if not hasattr(photo, 'read') or photo.filename not in names or photo.filename in seen:
                    raise HTTPException(400, '등록하지 않은 사진 또는 중복된 파일입니다.')
                seen.add(photo.filename)
                incoming.append((photo.filename, await photo.read()))
            if not incoming:
                raise HTTPException(400, '업로드할 원본 사진을 선택하세요.')
            with lock:
                _, current = lookup(job_id, user)
                if current['state'] != 'uploading':
                    raise HTTPException(409, '이미 분석을 시작한 작업입니다.')
                target = folder/'input/photos'/device_id
                target.mkdir(parents=True, exist_ok=True)
                existing = sum(p.stat().st_size for p in (folder/'input').rglob('*') if p.is_file())
                additional = sum(len(raw) for name, raw in incoming if not (target/name).exists())
                if existing + additional > maximum_bytes:
                    raise HTTPException(413, '한 작업의 전체 원본·설정은 160MB 이하여야 합니다.')
                if shutil.disk_usage(jobs).free - additional < min_free_bytes:
                    raise HTTPException(507, '원본을 보관할 여유 공간이 부족합니다.')
                for name, raw in incoming:
                    path = target/name
                    if path.exists() and hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(raw).digest():
                        raise HTTPException(409, '같은 파일명의 원본 내용이 다릅니다.')
                for name, raw in incoming:
                    if not (target/name).exists():
                        (target/name).write_bytes(raw)
                received = len(list((folder/'input/photos').glob('*/*')))
                current.update(received_photos=received, updated_at=time.time(),
                               message=f'2단계 원본 {received}/{current["expected_photos"]}장 업로드')
                write_status(folder, current)
        return dict(received_photos=received, expected_photos=current['expected_photos'])

    @app.post('/api/stage2/jobs/{job_id}/run')
    async def run(job_id: str, user=Depends(owner)):
        folder, data = lookup(job_id, user)
        with lock:
            if data.get('mode') != 'stage2' or data['state'] != 'uploading':
                raise HTTPException(409, '원본 업로드 중인 2단계 작업만 시작할 수 있습니다.')
            declared = json.loads((folder/'input/web.json').read_text(encoding='utf-8'))['photos']
            for device_id, names in declared.items():
                if any(not (folder/'input/photos'/device_id/n).is_file() for n in names):
                    raise HTTPException(400, '원본 사진 업로드가 아직 완료되지 않았습니다.')
            if len(active) >= 6:
                raise HTTPException(429, '분석 대기열이 가득 찼습니다.')
            active.add(job_id)
            data.update(state='queued', stage='queued', message='2단계 탐색 분석 대기 중', updated_at=time.time())
            write_status(folder, data)
            executor.submit(worker, folder, data)
        return dict(job_id=job_id, state='queued')
