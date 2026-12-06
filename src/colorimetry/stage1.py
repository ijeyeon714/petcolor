"""Stage-one, user-visible CC exploration, isolated from the frozen workflow."""
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from .config import InputError, file_hash, load_reference, load_settings
from .image_io import decode_image
from .stage1_inputs import read_worktable, validate_plan
from .stage1_measure import patch_measurements, nominal_xyz_d50, measure_frame, save_overlay
from .stage1_statistics import curve_report, compare_devices

ROOT = Path(__file__).resolve().parents[2]


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    table = pd.DataFrame(rows)
    for col in table:
        table[col] = table[col].map(lambda v: json.dumps(json_safe(v), ensure_ascii=False) if isinstance(v, (dict, list)) else v)
        if table[col].dtype == object:
            table[col] = table[col].map(lambda v: "'" + v if isinstance(v, str) and v.startswith(('=', '+', '@', '-')) else v)
    table.to_csv(path, index=False, encoding='utf-8-sig')


def render_figures(output, measurements, frames, curves, plan):
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    font = next((name for name in ('Malgun Gothic', 'Noto Sans CJK KR', 'AppleGothic') if name in fonts), 'DejaVu Sans')
    plt.rcParams.update({'font.family': font, 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    colors = ['#365fd5', '#d78026', '#219586']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    for device, color in zip(plan['devices'], colors):
        name, key = device['name'] if font != 'DejaVu Sans' else device['id'], device['id']
        group = measurements[measurements.device_id.eq(key) & measurements.available & measurements.role.eq('standard')]
        if len(group):
            g = group.groupby('nominal_uM')[plan['metric']].agg(['mean', 'std'])
            axes[0].errorbar(g.index, g['mean'], yerr=g['std'], fmt='o', ms=4, capsize=2, color=color)
        curve = curves[key]
        if curve.get('status') == 'fit':
            r = pd.DataFrame(curve['response'])
            axes[0].plot(r.concentration_uM, r['mean'], color=color, label=name)
            finite = pd.to_numeric(r.lower, errors='coerce').notna() & pd.to_numeric(r.upper, errors='coerce').notna()
            axes[0].fill_between(r.concentration_uM, pd.to_numeric(r.lower), pd.to_numeric(r.upper), where=finite, alpha=.09, color=color)
        f = pd.DataFrame([r for r in frames if r['device_id'] == key and 'delta_e00_mean' in r])
        if len(f):
            axes[1].plot(f.sequence, f.delta_e00_mean, 'o-', ms=3, lw=.7, color=color, label=name)
    axes[0].set(xlabel='Nominal HCl addition (uM, before indicator)', ylabel=plan['metric'], title='Device-specific 4PL: mean-response intervals')
    axes[1].axhline(plan.get('delta_e_limit', 5), color='#b44a42', ls='--', label='QC threshold')
    axes[1].set(xlabel='Photo sequence', ylabel='LOPO mean delta E 00', title='24-patch residuals: relative to reference photo' if plan['reference_basis'] == 'relative_photo' else '24-patch measured-reference residuals')
    for ax in axes:
        ax.grid(alpha=.15)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle('Stage 1 CC exploration — not independently validated concentrations', fontsize=13)
    fig.tight_layout()
    fig.savefig(output/'curves_and_qc.png', dpi=160)
    plt.close(fig)


def run_stage1(inputs, output, progress=lambda *args: None):
    inputs, output = Path(inputs), Path(output)
    if output.exists() and any(output.iterdir()):
        raise InputError('재실행에는 새 빈 출력 폴더를 사용하세요.')
    output.mkdir(parents=True, exist_ok=True)
    plan = json.loads((inputs/'stage1.json').read_text(encoding='utf-8'))
    recipe = plan.get('recipe', {})
    samples = read_worktable((inputs/'worksheet.csv').read_bytes(), **recipe)
    validate_plan(plan, len(samples))
    plan.setdefault('metric', 'b_star'); plan.setdefault('reference_basis', 'relative_photo')
    plan.setdefault('delta_e_limit', 5.); plan.setdefault('qc_statistic', 'mean')
    source_by_number = {s['sample_number']: s for s in samples}
    reference_device = next(d for d in plan['devices'] if d['id'] == plan.get('reference_device', plan['devices'][0]['id']))
    reference_path = inputs/'photos'/reference_device['id']/reference_device['geometry']['reference_name']
    if plan['reference_basis'] == 'measured_xyz':
        reference = load_reference(inputs/'reference.csv', False, 24)
        target = reference[['X', 'Y', 'Z']].to_numpy()
    else:
        frame = decode_image(reference_path)
        patches, _, _, _ = patch_measurements(frame, reference_device['geometry']['chart_corners'])
        target = nominal_xyz_d50(patches, frame.color_space)
    write_json(output/'reference_target.json', dict(basis=plan['reference_basis'], target_xyz_d50=target,
        source_photo_sha256=file_hash(reference_path), physical_color_accuracy_validated=False))
    config = load_settings(ROOT/'config/photometry.yaml').values
    measurements, frames, provenance = [], [], []
    overlays = output/'overlays'; overlays.mkdir()
    total = sum(len(d['photos']) for d in plan['devices'])
    counter = 0
    for device in plan['devices']:
        for photo in device['photos']:
            sequence = photo['sequence']
            path = inputs/'photos'/device['id']/photo['name']
            if not path.is_file():
                raise InputError('업로드되지 않은 원본이 있습니다: ' + photo['name'])
            provenance.append(dict(device_id=device['id'], name=photo['name'], sha256=file_hash(path)))
            counter += 1
            progress('measurement', f'{device["name"]} 원본 {sequence}/{len(device["photos"])} 보정·QC ({counter}/{total})')
            base = dict(device_id=device['id'], device_name=device['name'], sequence=sequence, photo_name=photo['name'])
            try:
                is_reference = photo['name'] == device['geometry']['reference_name']
                rows, qc, rgb, polygons = measure_frame(path, device['geometry'], target, config['roi'],
                    limit=plan['delta_e_limit'], statistic=plan['qc_statistic'], is_reference=is_reference,
                    basis=plan['reference_basis'])
                qc.update(base, available=True, self_reference_target=(path == reference_path))
                frames.append(qc)
                save_overlay(overlays/f'{device["id"]}_{sequence:03d}.png', rgb, qc, polygons)
                for offset, row in enumerate(rows):
                    sample = source_by_number[sequence * 2 - 1 + offset]
                    measurements.append(dict(base, **sample, **row, available=True))
            except (InputError, ValueError, np.linalg.LinAlgError) as exc:
                frames.append(dict(base, available=False, chart_qc_pass=False, reason=str(exc)))
                for offset, side in enumerate(('left', 'right')):
                    measurements.append(dict(base, **source_by_number[sequence * 2 - 1 + offset], side=side,
                        available=False, qc_pass=False, reason=str(exc)))
    table = pd.DataFrame(measurements)
    # ΔA uses the device's 20 declared no-HCl controls, not the other tube in an image.
    for device in plan['devices']:
        mask = table.device_id.eq(device['id']) & table.available
        blank = table.loc[mask & table.no_hcl_control]
        if len(blank) and 'G' in blank:
            reference_g = float(blank.G.mean())
            table.loc[mask, 'deltaA_G'] = -np.log10(table.loc[mask, 'G'] / reference_g)
    write_csv(output/'measurements.csv', table.to_dict('records'))
    write_csv(output/'frame_qc.csv', frames)
    write_json(output/'frame_qc.json', frames)
    write_json(output/'stage1.used.json', plan)
    shutil.copyfile(inputs/'worksheet.csv', output/'worksheet.source.csv')
    curves = {}
    for index, device in enumerate(plan['devices']):
        group = table[table.device_id.eq(device['id']) & table.available].copy()
        accepted = group[group.qc_pass]
        counts = accepted[accepted.role.eq('standard')].groupby('nominal_uM').size()
        qualified = len(counts) >= 4 and (counts >= 2).all() and 0 in counts.index
        selected = accepted if qualified else group
        try:
            curve, draws = curve_report(selected, plan['metric'], plan.get('bootstrap_n', 1000), progress, 1105 + index)
            curve.update(device_id=device['id'], device_name=device['name'], metric=plan['metric'],
                fit_scope='qc_pass_only' if qualified else 'diagnostic_all_includes_qc_fail',
                accepted_curve_available=bool(qualified))
            if not qualified:
                curve['limits']['qualification'] = 'diagnostic_includes_qc_failed_photos_not_accepted'
            write_json(output/f'{device["id"]}_bootstrap.json', draws)
            write_csv(output/f'{device["id"]}_cross_validation.csv', curve['group_cv'])
        except (InputError, ValueError, np.linalg.LinAlgError) as exc:
            curve = dict(status='unavailable', device_id=device['id'], device_name=device['name'], reason=str(exc),
                         accepted_curve_available=False)
        curves[device['id']] = curve
    qualified_table = table[table.available & table.qc_pass]
    try:
        agreement, permutations = compare_devices(qualified_table, plan['metric'], plan.get('permutation_n', 1000), progress=progress)
        agreement['scope'] = 'common_qc_pass_physical_samples'
    except (InputError, ValueError, np.linalg.LinAlgError) as exc:
        agreement, permutations = dict(status='unavailable', reason=str(exc)), []
    write_json(output/'device_agreement.json', agreement)
    write_json(output/'device_permutations.json', permutations)
    diagnostic_agreement = None
    if agreement.get('curve_test_p') is None and len(plan['devices']) > 1:
        try:
            diagnostic_agreement, diagnostic_draws = compare_devices(table[table.available], plan['metric'],
                plan.get('permutation_n', 1000), progress=progress)
            diagnostic_agreement['scope'] = 'diagnostic_all_available_includes_QC_fail_not_accepted'
            write_json(output/'device_agreement_diagnostic.json', diagnostic_agreement)
            write_json(output/'device_permutations_diagnostic.json', diagnostic_draws)
        except (InputError, ValueError, np.linalg.LinAlgError) as exc:
            diagnostic_agreement = dict(status='unavailable', reason=str(exc))
    write_json(output/'curves.json', curves)
    render_figures(output, table, frames, curves, plan)
    warnings = [
        'EXPLORATORY: Colorimetric-CC 자료의 탐색이며 촬영/분석 동결·독립 Validation 통과를 대신하지 않습니다.',
        '공통 기준사진에 대한 상대 보정은 인쇄물의 실측 XYZ에 대한 절대 색 정확도 검증이 아닙니다.' if plan['reference_basis'] == 'relative_photo' else '입력된 실측 기준값에 조건부인 색 보정입니다.',
        '기준사진 자체의 잔차는 독립적인 색 정확도 검증으로 세지 않습니다.',
        '무첨가 대조군 20개에는 검량 0점 3개가 포함될 수 있습니다. 별도 blank 수와 공유 여부를 결과에 보존합니다.',
        '구간은 평균 검량곡선의 부트스트랩 구간입니다. 독립 재배치 SD가 없어 개별 시료의 95% 예측구간은 산출하지 않습니다.',
        '명목 HCl 첨가 산 당량은 자유 H+ 농도·pH·실측 TPA 농도·PET 질량 감소율과 다릅니다.',
        '상단 수준의 비유의한 차이는 포화나 동등성의 증명이 아닙니다. 작동 상한 확정에는 허용오차와 독립 평가가 필요합니다.',
    ]
    summary = dict(workflow='stage1', access='EXPLORATORY', synthetic=False, reference_basis=plan['reference_basis'],
        metric=plan['metric'], concentration_unit='uM nominal added HCl (before indicator)',
        sample_count=len(samples), observation_count=len(table), frame_count=len(frames),
        qc_pass_frames=sum(bool(f.get('chart_qc_pass')) for f in frames),
        qc_failed_frames=sum(not bool(f.get('chart_qc_pass')) for f in frames),
        unavailable_observations=int((~table.available).sum()), curves=curves, agreement=agreement,
        agreement_diagnostic=diagnostic_agreement,
        warnings=warnings, physical_color_accuracy_validated=False, individual_prediction_intervals_available=False,
        confirmed_operating_upper_uM=None, chart='curves_and_qc.png',
        overlays=[p.relative_to(output).as_posix() for p in sorted(overlays.glob('*.png'))])
    write_json(output/'summary.json', summary)
    write_json(output/'provenance.json', dict(worksheet_sha256=file_hash(inputs/'worksheet.csv'), photos=provenance,
        plan_sha256=file_hash(inputs/'stage1.json'), source_sha256={p.name:file_hash(p) for p in
            [Path(__file__), Path(__file__).with_name('stage1_inputs.py'), Path(__file__).with_name('stage1_measure.py'),
             Path(__file__).with_name('stage1_statistics.py')]}))
    (output/'REPORT.txt').write_text('\n'.join(['1단계 HCl 검량·기기 비교 탐색', f'원본 {len(frames)}장 / 시료 {len(samples)}개',
        f'ΔE00 {plan["qc_statistic"]} < {plan["delta_e_limit"]}: {summary["qc_pass_frames"]}/{len(frames)}장', *warnings]), encoding='utf-8')
    write_json(output/'completion.json', dict(complete=True, formal_quantitation_validated=False,
        artifacts={p.relative_to(output).as_posix():file_hash(p) for p in sorted(output.rglob('*')) if p.is_file()}))
    return json_safe(summary)
