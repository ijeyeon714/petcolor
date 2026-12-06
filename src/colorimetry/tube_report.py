"""Tube extraction, acquisition logs and pairwise M5 metrics with retained failures."""
import json
from itertools import combinations
from pathlib import Path
import shutil

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from .colormodel import ColorModel, xyz_to_uv, de00, validate_model_stage
from .config import InputError, file_hash
from .preprocess_report import run_preprocess
from .roi import extract_roi, fit_profile
from .tubes import detect_tube
from .linear_values import nonnegative, propagated_noise
from .metrics import representative_metrics, frame_differences, absorbance, RGB, XYZ
from .slots import validate_log
from .qc import limit_rule
from .pipeline import _save_overlay


def load_tube_layout(path, session, fixture, options, burst_n):
    path = Path(path)
    table = pd.read_csv(path,dtype={'sample_id':str,'direction':str,'container_id':str,'label':str,'burst_id':str})
    if 'burst_id' not in table:
        table['burst_id'] = '0'
    required = ['image','slot','sample_id','direction']
    if not set(required).issubset(table) or table[required].isna().any().any():
        raise InputError('Tube layout needs image, slot, sample_id, direction')
    if (table.sample_id.str.strip().eq('').any() or table.direction.str.strip().eq('').any()
            or table.burst_id.isna().any() or table.burst_id.str.strip().eq('').any()):
        raise InputError('Empty sample/direction')
    table['image'] = table.image.map(lambda p: str((path.parent/p).resolve()))
    expected = {(str(p),s['id']) for p in session.images for s in fixture['slots']}
    if table.duplicated(['image','slot']).any() or set(zip(table.image,table.slot)) != expected:
        raise InputError('Layout must map every frame/slot exactly once')
    if table.duplicated(['image','sample_id']).any():
        raise InputError('Sample occurs twice in one frame')
    for _,group in table.groupby(['sample_id','burst_id']):
        if group.direction.nunique() != (3 if options['rotation_enabled'] else 1):
            raise InputError('Expected three rotation directions, or one when disabled')
        if not group.groupby('direction').size().eq(burst_n).all():
            raise InputError('Every sample/direction requires burst_n frames')
    return table


def summarize_tubes(observations, burst_n, rotations):
    """Never average rejected/partial bursts or transform per-pixel chromaticity."""
    directions, differences = [],[]
    observations = observations.copy()
    if 'burst_id' not in observations:
        observations['burst_id'] = '0'
    for (sample,direction,burst),group in observations.groupby(['sample_id','direction','burst_id'],sort=False):
        row = dict(sample_id=sample,direction=direction,n_frames=len(group),qc_status='reject')
        row.update(burst_id=burst, qc_reason='INCOMPLETE_OR_REJECTED_BURST',
                   image=json.dumps(sorted(group.image.tolist())) if 'image' in group else '',
                   flags=';'.join(sorted({f for v in group.get('flags', []) for f in str(v).split(';') if f})))
        for key in ('role','container_id','slot','slot_x','slot_y'):
            if key in group:
                row[key] = group[key].iloc[0] if group[key].nunique() == 1 else json.dumps(group[key].tolist())
        if len(group) == burst_n and not group.qc_status.eq('reject').any():
            rgb = group[['R','G','B']].to_numpy(float)
            xyz = group[['X','Y','Z']].to_numpy(float)
            mean = xyz.mean(0)
            row.update(qc_status='flag' if group.qc_status.eq('flag').any() else 'pass',
                       qc_reason='', **representative_metrics(rgb.mean(0),mean))
            for names,array in ((['R','G','B'],rgb),(['X','Y','Z'],xyz)):
                for name,value in zip(names,array.std(0,ddof=1) if len(array)>1 else [np.nan]*3):
                    row[name+'_burst_sd'] = value
        directions.append(row)
    table = pd.DataFrame(directions)
    if rotations:
        for (sample,burst),group in table.groupby(['sample_id','burst_id'],sort=False):
            for a,b in combinations(group.to_dict('records'),2):
                row = dict(sample_id=sample,direction_a=a['direction'],direction_b=b['direction'],qc_status='reject')
                if a['qc_status'] != 'reject' and b['qc_status'] != 'reject':
                    xa,xb = [np.array([v[k] for k in ['X','Y','Z']]) for v in (a,b)]
                    row.update(qc_status='descriptive',de00=float(de00(xa,xb)),
                               uv_distance=float(np.linalg.norm(xyz_to_uv(xa)-xyz_to_uv(xb))))
                differences.append(row)
    return table,pd.DataFrame(differences,columns=['sample_id','direction_a','direction_b','qc_status','de00','uv_distance'])


def run_tubes(session, settings, fixture_settings, layout_path, output, gate):
    config,fixture = settings.values,fixture_settings.values
    validate_model_stage(config['colormodel'],config['input']['dataset'],measurement=True)
    options = config.get('tubes')
    if options is None:
        raise InputError('tubes settings are required')
    layout = load_tube_layout(layout_path,session,fixture,options,config['burst_n'])
    layout = validate_log(layout, config.get('capture_log', {}))
    if 'dataset' in layout and not layout.dataset.astype(str).str.lower().eq(str(config['input']['dataset']).lower()).all():
        raise InputError('Capture log dataset differs from the configured access gate')
    if 'synthetic' in layout and not layout.synthetic.astype(str).str.lower().eq(str(config['input']['synthetic']).lower()).all():
        raise InputError('Capture log synthetic/real status differs from the configured access gate')
    for _, group in layout.groupby('sample_id'):
        if group.container_id.nunique() != 1:
            raise InputError('SAMPLE_CONTAINER_CHANGED: use independent sample IDs')
    output.mkdir(parents=True,exist_ok=True)
    frames = run_preprocess(session,settings,fixture_settings,output/'preprocess',gate,require_burst=False)
    rows, backgrounds = [], []
    for index,frame in frames.iterrows():
        overlay = np.asarray(Image.open(output/'preprocess'/f'{index:03d}_overlay.png').convert('RGB')).copy()
        records = layout[layout.image == frame.image]
        masks = {}
        arrays = None
        if frame.qc_status != 'reject':
            with np.load(output/'preprocess'/f'{index:03d}_linear.npz') as data:
                arrays = tuple(data[k] for k in ('rgb','valid','saturated','noise_floor'))
        background = None
        window = config['metrics'].get('background_window')
        if window is not None:
            background = dict(image=frame.image, qc_status='reject', qc_reason='FRAME_REJECTED')
            try:
                if arrays is not None:
                    rgb,valid,saturated,noise = arrays
                    x0,y0,x1,y1 = window
                    if not (0 <= x0 < x1 <= rgb.shape[1] and 0 <= y0 < y1 <= rgb.shape[0]):
                        raise InputError('BACKGROUND_WINDOW_OUT_OF_FRAME')
                    roi = np.zeros(valid.shape,bool); roi[y0:y1,x0:x1] = True
                    estimate = extract_roi(rgb,saturated,valid,roi,config['roi'],noise,allow_signed=True)
                    mask_qc = limit_rule(estimate.mask_fraction, config['qc']['mask_fraction_max'])
                    if mask_qc.status == 'reject' or saturated[roi].any():
                        raise InputError('BACKGROUND_ROI_REJECTED')
                    model = ColorModel(np.asarray(frame.color_matrix),np.array([]),frame.color_model)
                    linear, flag = nonnegative(estimate.rgb, frame.patch_noise_rgb, config.get('linear_values'))
                    xyz, xyz_flag = nonnegative(model.predict(linear), propagated_noise(model,linear,frame.patch_noise_rgb),config.get('linear_values'))
                    background.update(representative_metrics(linear,xyz),qc_status='pass',qc_reason='',flags=';'.join(filter(None,(flag,xyz_flag))))
                    if mask_qc.status == 'flag':
                        background.update(qc_status='flag', flags=background['flags']+';MASK_THRESHOLD_UNRESOLVED')
            except (InputError,ValueError) as exc:
                background['qc_reason'] = str(exc)
            backgrounds.append(background)
        for record in records.to_dict('records'):
            slot = next(s for s in fixture['slots'] if s['id'] == record['slot'])
            x0,y0,x1,y1 = slot['window']
            row = {**record,'qc_status':'reject','qc_reason':'',
                   'slot_x':(x0+x1)/2,'slot_y':(y0+y1)/2,'slot_window':json.dumps(slot['window']),
                   'flags':';'.join(filter(None,(str(frame.get('flags','') or ''),record['log_flags']))),
                   'm2_status':frame.m2_status, 'model_fit_error':frame.model_fit_error,
                   **{k:frame[k] for k in ['config_hash','fixture_hash','reference_hash','session_hash','code_commit','code_source_hash','image_hash']},
                   'layout_hash':file_hash(layout_path)}
            try:
                if frame.qc_status == 'reject':
                    raise InputError('FRAME_REJECTED: '+str(frame.qc_reason))
                if frame.geometry_scope != 'fixture':
                    raise InputError('TUBE_REQUIRES_FIXTURE_GEOMETRY')
                rgb,valid,saturated,noise = arrays
                tube = detect_tube(rgb,valid,slot['window'],options)
                masks[str(record['slot'])+'_roi'] = tube.roi
                # Draw the detection even if subsequent pixel estimation fails.
                canvas = np.zeros((*valid.shape,3),np.uint8)
                canvas[tube.roi] = (255,180,0)
                for xs in (tube.left,tube.right,tube.center):
                    points = np.column_stack([xs,tube.rows]).round().astype(np.int32)
                    cv2.polylines(canvas,[points],False,(0,255,255),1)
                for y in (tube.top,tube.bottom):
                    cv2.line(canvas,(slot['window'][0],y),(slot['window'][2]-1,y),(255,0,255),1)
                warped = cv2.warpPerspective(canvas,np.asarray(frame.homography),(overlay.shape[1],overlay.shape[0]),flags=cv2.INTER_NEAREST)
                painted = warped.any(2); overlay[painted] = warped[painted]
                estimate = extract_roi(rgb,saturated,valid,tube.roi,config['roi'],noise,allow_signed=True)
                masks[str(record['slot'])+'_removed'] = estimate.labels
                model = ColorModel(np.asarray(frame.color_matrix),np.array([]),frame.color_model)
                row.update(**dict(zip(['R_unadjusted','G_unadjusted','B_unadjusted'],estimate.rgb)),
                           **dict(zip(['R_patch_noise_sd','G_patch_noise_sd','B_patch_noise_sd'],frame.patch_noise_rgb)))
                linear, flag = nonnegative(estimate.rgb,frame.patch_noise_rgb,config.get('linear_values'))
                row['flags'] += ';'+flag if flag else ''
                xyz_original = model.predict(linear)
                xyz_noise = propagated_noise(model,linear,frame.patch_noise_rgb)
                row.update(**dict(zip(['X_unadjusted','Y_unadjusted','Z_unadjusted'],xyz_original)),
                           **dict(zip(['X_patch_noise_sd','Y_patch_noise_sd','Z_patch_noise_sd'],xyz_noise)))
                xyz, flag = nonnegative(xyz_original,xyz_noise,config.get('linear_values'))
                row['flags'] += ';'+flag if flag else ''
                row.update(**representative_metrics(linear,xyz),
                           **dict(zip(['R_se','G_se','B_se'],estimate.standard_error)),
                           mask_fraction=estimate.mask_fraction,n_pixels=estimate.n_pixels,
                           bubble_components=estimate.bubble_components,diameter=tube.diameter,
                           slope=tube.slope,meniscus_y=tube.top,cone_transition_y=tube.bottom)
                if options['profile_enabled']:
                    profile = fit_profile(rgb, valid & (estimate.labels == 0), saturated, tube, options['profile_incident_rgb'])
                    row['profile'] = json.dumps(profile)
                    for key, value in representative_metrics(linear,xyz).items():
                        row['central_strip_'+key] = value
                    if options.get('roi_method', 'central_strip') == 'profile':
                        profile_rgb = np.asarray(profile['central_rgb'])
                        profile_xyz, profile_flag = nonnegative(model.predict(profile_rgb),
                            propagated_noise(model,profile_rgb,frame.patch_noise_rgb),config.get('linear_values'))
                        row.update(representative_metrics(profile_rgb,profile_xyz))
                        row['standard_error_source'] = 'central strip only; profile SE not estimated'
                        row['flags'] += ';EXPERIMENTAL_PROFILE_MODEL'+(';' + profile_flag if profile_flag else '')
                if background is not None:
                    if background['qc_status'] == 'reject':
                        row['flags'] += ';BACKGROUND_UNAVAILABLE'
                    else:
                        row['flags'] += ';'+background['flags'] if background['flags'] else ''
                        for space,names in [('rgb',RGB),('xyz',XYZ)]:
                            values, flag = absorbance([row[k] for k in names],[background[k] for k in names])
                            row.update({f'deltaA_paper_{space}_{k}':v for k,v in zip(names,values)})
                            row[f'deltaA_paper_{space}_status'] = flag or 'available'
                            if flag:
                                row['flags'] += ';'+flag
                sides = [[],[]]
                for y,c in zip(tube.rows,tube.center):
                    x = np.flatnonzero(tube.roi[y] & (estimate.labels[y] == 0))
                    for i,keep in enumerate((x < c,x > c)):
                        sides[i].extend(rgb[y,x[keep]])
                if all(len(side) for side in sides):
                    row['horizontal_asymmetry_rgb'] = float(np.linalg.norm(np.median(sides[0],axis=0)-np.median(sides[1],axis=0)))
                for code,name in ((1,'saturation'),(2,'invalid'),(3,'highlight'),(4,'particle')):
                    row[name+'_fraction'] = float(np.mean(estimate.labels[tube.roi] == code))
                reasons = []
                mask_qc = limit_rule(estimate.mask_fraction, config['qc']['mask_fraction_max'])
                if mask_qc.status == 'reject':
                    reasons.append('MASK_FRACTION')
                elif mask_qc.status == 'flag':
                    row['flags'] += ';MASK_THRESHOLD_UNRESOLVED'
                if saturated[tube.roi].any():
                    reasons.append('ROI_SATURATION')
                flags = str(row['flags'])
                if not options['thresholds_validated']:
                    flags += ';TUBE_THRESHOLDS_UNVALIDATED'
                row.update(flags=flags,qc_status='reject' if reasons else 'flag' if flags else 'pass',qc_reason=';'.join(reasons))
                canvas = np.zeros((*valid.shape,3),np.uint8)
                canvas[tube.roi] = (255,180,0)
                canvas[estimate.labels > 0] = (255,0,0)
                for xs in (tube.left,tube.right,tube.center):
                    points = np.column_stack([xs,tube.rows]).round().astype(np.int32)
                    cv2.polylines(canvas,[points],False,(0,255,255),1)
                for y in (tube.top,tube.bottom):
                    cv2.line(canvas,(slot['window'][0],y),(slot['window'][2]-1,y),(255,0,255),1)
                warped = cv2.warpPerspective(canvas,np.asarray(frame.homography),(overlay.shape[1],overlay.shape[0]),flags=cv2.INTER_NEAREST)
                painted = warped.any(2); overlay[painted] = warped[painted]
            except (InputError,ValueError,OSError) as exc:
                row.update(qc_status='reject',qc_reason=str(exc))
            cv2.putText(overlay,f"slot {record['slot']}: {row['qc_status']}",
                        (15,55+22*len(masks)),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,0,0),1)
            rows.append(row)
        _save_overlay(output/f'{index:03d}_tube_overlay.png',overlay,frame.to_dict())
        np.savez_compressed(output/f'{index:03d}_tube_masks.npz',**masks)
    observations = pd.DataFrame(rows)
    pairs = frame_differences(observations, config.get('differencing', {}))
    # A missing/rejected primary control invalidates that sample's primary result,
    # while the linear measurements and all auxiliary pairs remain inspectable.
    bad_primary = pairs[pairs.primary & pairs.qc_status.eq('reject')]
    for pair in bad_primary.to_dict('records'):
        mask = observations.image.eq(pair['image']) & observations.sample_id.eq(pair['active_sample_id'])
        observations.loc[mask,'qc_status'] = 'reject'
        observations.loc[mask,'qc_reason'] = observations.loc[mask,'qc_reason'].map(
            lambda reason: ';'.join(filter(None,(reason,'PRIMARY_DIFFERENCE_UNAVAILABLE'))))
    directions,differences = summarize_tubes(observations,config['burst_n'],options['rotation_enabled'])
    burst_pairs = frame_differences(directions, config.get('differencing', {}))
    for table in (observations,directions,differences,pairs,burst_pairs):
        table['config_hash'] = settings.sha256
        table['layout_hash'] = file_hash(layout_path)
        table['white_point'] = config['metrics']['white_point']
        table['observer'] = config['metrics']['observer']
    observations.to_csv(output/'tubes.csv',index=False)
    observations[['image','slot','qc_status','qc_reason','flags','m2_status','model_fit_error']].to_csv(output/'qc_log.csv',index=False)
    layout.to_csv(output/'capture_log.csv',index=False)
    pairs.to_csv(output/'pair_differences.csv',index=False)
    burst_pairs.to_csv(output/'burst_pair_differences.csv',index=False)
    pd.DataFrame(backgrounds,columns=list(dict.fromkeys(['image','qc_status','qc_reason',*[k for r in backgrounds for k in r]]))).to_csv(output/'background.csv',index=False)
    directions.to_csv(output/'directions.csv',index=False)
    differences.to_csv(output/'rotation_differences.csv',index=False)
    provenance = json.loads((output/'preprocess'/'provenance.json').read_text(encoding='utf-8'))
    provenance.update(stage='MILESTONE_5_METRICS',layout_hash=file_hash(layout_path),
                      rotation_enabled=options['rotation_enabled'],measurement_performed=True,
                      metrics=config['metrics'], differencing=config.get('differencing',{}),
                      linear_values=config.get('linear_values',{}),capture_log=config.get('capture_log',{}),
                      multichannel_order=['deltaA_rgb_R','deltaA_rgb_G','deltaA_rgb_B','deltaA_xyz_X','deltaA_xyz_Y','deltaA_xyz_Z'],
                      reaction_start='later of enzyme_added_at and buffer_added_at',
                      reaction_end='aliquot_at',evaporation_correction_applied=False)
    (output/'provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
    if layout_path.resolve() != (output/'layout.used.csv').resolve():
        shutil.copyfile(layout_path,output/'layout.used.csv')
    report = f"# 마일스톤 5 튜브 지표\n\n상태: {gate['status']}\n\n슬롯 관측 {len(rows)}개, 기각 {observations.qc_status.eq('reject').sum()}개.\n\n"
    report += f"쌍별 차분 {len(pairs)}개. 1차 대조군: {config.get('differencing',{}).get('frame_control','neg')}. 위치 보간 없음.\n\n"
    report += 'u′v′, D50/2° Lab*/ΔE00, 보정 전 선형 RGB 및 보정 후 XYZ ΔA를 저장합니다. 다채널은 RGB/XYZ·ΔA 6채널 벡터와 ΔA 벡터의 L2 크기이며 학습된 검량값이 아닙니다.\n\n'
    report += '촬영 로그의 실제 반응 시간은 두 성분이 모두 들어간 뒤 채취까지입니다. 증발률은 열만 출력하며 농도 보정은 하지 않습니다. control_reused는 같은 용기가 서로 다른 이미지에 대조군으로 등장할 때 기록하며 burst 이미지도 포함합니다.\n\n'
    report += '음수 정책은 선형 대표값에 적용하며 처리 전 값·패치 노이즈·플래그를 저장합니다. 0이 포함된 로그 비율은 ABSORBANCE_NONPOSITIVE로 해당 채널을 미산출합니다. burst 차분은 선형 평균 이후 계산합니다.\n\n'
    report += '튜브 벽·중심선 청록색, 상하 전환 후보 자홍색, 중앙 띠 주황색, 제거 화소 빨강. 상세 사유는 tubes.csv에 보존합니다.\n\n'
    report += '대표값은 선형 RGB에서 계산하고 프레임별 모델로 XYZ 변환합니다. 방향별 XYZ 평균 이후 u′v′를 계산합니다. 기각·불완전 burst는 평균하지 않습니다.\n\n'
    report += '표준오차는 독립 화소 가정의 근사값(절사평균: winsorized variance, 중앙값: 정규 근사)입니다. 화소 상관·재배치 불확도를 포함하지 않습니다.\n\n'
    report += '검출 상하 경계는 광학적 전환 후보이며 실물 메니스커스·원뿔 분류 성능은 미검증입니다. 프로파일 계수 단위는 fixture 화소의 역수입니다. 검량·농도·예측구간은 미산출입니다.\n'
    (output/'report.md').write_text(report,encoding='utf-8')
    return observations
