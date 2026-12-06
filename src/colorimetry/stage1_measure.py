"""Registered 24-patch / two-window measurements for explicit CC exploration.

Relative-photo targets are never represented as traceable physical XYZ values.
No synthetic fixture or manufacturer ColorChecker values are used here.
"""
from pathlib import Path

import colour
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

from .colormodel import fit_m1, fit_model, white_xyz
from .config import InputError
from .image_io import decode_image
from .linearize import inverse_eotf, saturation_mask, fit_tone, apply_tone
from .metrics import representative_metrics
from .roi import extract_roi


def ordered_corners(points):
    points = np.asarray(points, np.float32).reshape(4, 2)
    center = points.mean(0)
    points = points[np.argsort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))]
    points = np.roll(points, -np.argmin(points.sum(1)), axis=0)
    if cv2.contourArea(points) < 20:
        raise InputError('색상표 모서리 면적이 너무 작습니다.')
    return points


def find_chart(rgb):
    h, w = rgb.shape[:2]
    scale = min(1., 1500 / max(h, w))
    small = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    mask = (gray < 105).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    options = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not .015 * gray.size < area < .65 * gray.size:
            continue
        quad = cv2.approxPolyDP(contour, .025 * cv2.arcLength(contour, True), True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        q = ordered_corners(quad)
        width = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
        height = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
        if not 1.15 < width / height < 2.2:
            continue
        # Rank geometry, not resemblance to any manufacturer colour values.
        options.append((area / (1 + abs(width / height - 1.5)), q / scale))
    if not options:
        raise InputError('색상표 테두리를 찾지 못했습니다. 기준 원본의 네 모서리를 지정하세요.')
    return max(options, key=lambda item: item[0])[1]


def find_windows(rgb, chart=None, expected_centers=None):
    h, w = rgb.shape[:2]
    scale = min(1., 1500 / max(h, w))
    small = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array([20, 55, 35]), np.array([90, 255, 245]))
    top = max(.40 * sh, (float(np.max(chart[:, 1])) * scale + 6) if chart is not None else .48 * sh)
    mask[:round(top)] = 0
    mask[round(.86 * sh):] = 0
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    found = []
    for x, y, cw, ch, area in stats[1:]:
        if (.012 * sw <= cw <= .075 * sw and .02 * max(sh, sw) <= ch <= .085 * max(sh, sw)
                and 1.05 <= ch / cw <= 3 and area / (cw * ch) >= .52):
            found.append(np.array([x, y, x + cw, y + ch], float) / scale)
    found.sort(key=lambda box: box[0])
    if len(found) > 2 and expected_centers is not None:
        centers = np.array([(box[:2] + box[2:]) / 2 for box in found])
        distance = np.linalg.norm(np.asarray(expected_centers)[:, None] - centers[None], axis=2)
        assigned_rows, assigned_columns = linear_sum_assignment(distance)
        if len(assigned_rows) == 2 and np.all(distance[assigned_rows, assigned_columns] < max(h, w) * .18):
            found = [found[i] for i in assigned_columns]
            found.sort(key=lambda box: box[0])
    if len(found) != 2:
        raise InputError(f'관찰 창 후보가 {len(found)}개입니다. 원본 오버레이와 좌표를 확인하세요.')
    return np.array(found)


def check_dimensions(path):
    if Path(path).suffix.lower() in ('.heif', '.heic'):
        from pillow_heif import register_heif_opener
        register_heif_opener()
    with Image.open(path) as source:
        if source.width * source.height > 25_000_000:
            raise InputError('원본은 한 장당 2,500만 화소 이하여야 합니다.')


def preview_geometry(path):
    check_dimensions(path)
    frame = decode_image(Path(path))
    chart = find_chart(frame.rgb)
    windows = find_windows(frame.rgb, chart)
    return dict(image_size=[frame.rgb.shape[1], frame.rgb.shape[0]],
                chart_corners=chart.tolist(), windows=windows.tolist(),
                color_space=frame.color_space, flags=list(frame.flags))


def geometry_for_frame(frame, registered, is_reference=False):
    if is_reference:
        return np.array(registered['chart_corners'], float), np.array(registered['windows'], float), 'registered_reference'
    chart = find_chart(frame.rgb)
    reference = np.asarray(registered['chart_corners'], np.float32)
    h = cv2.getPerspectiveTransform(reference, chart.astype(np.float32))
    ref_windows = np.asarray(registered['windows'], float)
    centers = (ref_windows[:, :2] + ref_windows[:, 2:]) / 2
    predicted = cv2.perspectiveTransform(centers.astype(np.float32)[None], h)[0]
    windows = find_windows(frame.rgb, chart, predicted)
    observed = (windows[:, :2] + windows[:, 2:]) / 2
    # A chart and liquid windows occupy different planes. Refine each window
    # independently and record the geometric discrepancy instead of resampling it.
    error = np.linalg.norm(predicted - observed, axis=1)
    tolerance = max(frame.rgb.shape[:2]) * .18
    if np.any(error > tolerance):
        raise InputError('기준사진과 관찰 창 대응이 너무 멉니다. 기기·원본 순서를 확인하세요.')
    return chart, windows, 'chart_homography_and_window_refinement'


def patch_measurements(frame, corners):
    canonical = np.array([[0, 0], [600, 0], [600, 400], [0, 400]], np.float32)
    homography = cv2.getPerspectiveTransform(canonical, np.asarray(corners, np.float32))
    h, w = frame.rgb.shape[:2]
    values, noise, boxes, clipped = [], [], [], []
    for row in range(4):
        for col in range(6):
            cx, cy = (0.10 + col * .16) * 600, (.14 + row * .225) * 400
            rect = np.array([[cx - 20, cy - 21], [cx + 20, cy - 21], [cx + 20, cy + 21], [cx - 20, cy + 21]], np.float32)
            polygon = cv2.perspectiveTransform(rect[None], homography)[0]
            if np.any(polygon < 0) or np.any(polygon[:, 0] >= w) or np.any(polygon[:, 1] >= h):
                raise InputError('색상표 샘플링 패치가 원본 밖입니다.')
            x0, y0 = np.floor(polygon.min(0)).astype(int)
            x1, y1 = np.ceil(polygon.max(0)).astype(int) + 1
            local = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillConvexPoly(local, np.rint(polygon - [x0, y0]).astype(np.int32), 1)
            encoded = frame.rgb[y0:y1, x0:x1][local.astype(bool)]
            linear = inverse_eotf(encoded, frame.color_space)
            values.append(np.median(linear, axis=0))
            noise.append(np.std(linear, axis=0, ddof=1))
            boxes.append(polygon)
            clipped.append(float(np.any((encoded <= 5) | (encoded >= 250), axis=1).mean()))
    return np.asarray(values), np.asarray(noise), boxes, clipped


def nominal_xyz_d50(rgb, color_space):
    space = colour.RGB_COLOURSPACES[color_space]
    xyz = np.asarray(rgb) @ space.matrix_RGB_to_XYZ.T
    d65 = colour.xy_to_XYZ(space.whitepoint)
    return colour.adaptation.chromatic_adaptation_VonKries(xyz, d65, white_xyz(), transform='Bradford')


def measure_frame(path, registered, target_xyz, roi_options, *, limit=5., statistic='mean', is_reference=False, basis='relative_photo'):
    check_dimensions(path)
    frame = decode_image(Path(path))
    corners, windows, method = geometry_for_frame(frame, registered, is_reference)
    patches, noise, polygons, clipped = patch_measurements(frame, corners)
    weights = np.ones(24); weights[18:] = 2
    tone = None
    if basis == 'measured_xyz':
        tone = fit_tone(patches[18:], np.asarray(target_xyz)[18:, 1])
        patches = apply_tone(patches, tone)
        model = fit_m1(patches, target_xyz, weights)
    else:
        # Explicit relative-photo harmonisation. This does not relax the strict
        # six-neutral physical calibration path above or the old pipeline gate.
        model = fit_model(patches, target_xyz, weights, 'M2')
    errors = np.asarray(model.cv_de00)
    selected = float(errors.max() if statistic == 'max' else errors.mean())
    chart_pass = selected < limit and max(clipped) == 0
    qc = dict(delta_e00_mean=float(errors.mean()), delta_e00_max=float(errors.max()),
              delta_e00_by_patch=errors.tolist(), delta_e00_statistic=statistic,
              delta_e00_limit=limit, patch_clipping_fraction=clipped, chart_qc_pass=chart_pass,
              geometry_method=method, chart_corners=corners.tolist(), windows=windows.tolist(),
              tone_neutral_leave_one_out_y_rmse=tone.residual if tone else None,
              reference_basis=basis, color_model=model.name,
              color_matrix=model.matrix.tolist(), color_space=frame.color_space,
              flags=[*frame.flags, 'EXPLORATORY', 'MEASURED_REFERENCE_TONE' if tone else 'RELATIVE_PHOTO_NO_PHYSICAL_TONE_CALIBRATION'])
    rows = []
    for side, box in zip(('left', 'right'), windows):
        x0, y0, x1, y1 = np.rint(box).astype(int)
        dx, dy = round((x1 - x0) * .25), round((y1 - y0) * .25)
        x0, y0, x1, y1 = x0 + dx, y0 + dy, x1 - dx, y1 - dy
        if not 0 <= x0 < x1 <= frame.rgb.shape[1] or not 0 <= y0 < y1 <= frame.rgb.shape[0]:
            raise InputError('관찰 창 중앙 ROI가 원본 밖입니다.')
        encoded = frame.rgb[y0:y1, x0:x1]
        linear = inverse_eotf(encoded, frame.color_space)
        if tone is not None:
            linear = apply_tone(linear, tone)
        roi = np.ones(encoded.shape[:2], bool)
        estimate = extract_roi(linear, saturation_mask(encoded, dict(sat_lo=5, sat_hi=250)), roi, roi, roi_options)
        xyz = model.predict(estimate.rgb)
        flags = list(qc['flags'])
        if np.any(xyz < 0):
            raise InputError('보정 XYZ가 음수입니다. 기준 색상표와 ROI를 확인하세요.')
        metrics = representative_metrics(estimate.rgb, xyz)
        rows.append(dict(side=side, **metrics, retained_pixels=estimate.n_pixels,
                         removed_fraction=estimate.mask_fraction, roi_xyxy=[x0, y0, x1, y1],
                         log_RG=float(np.log10(estimate.rgb[0] / estimate.rgb[1])),
                         qc_pass=chart_pass, flags=flags))
    return rows, qc, frame.rgb, polygons


def save_overlay(path, rgb, qc, polygons):
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    width = max(2, round(max(image.size) / 500))
    draw.line([tuple(p) for p in qc['chart_corners']] + [tuple(qc['chart_corners'][0])], fill='#28c7ab', width=width)
    for polygon in polygons:
        draw.line([tuple(p) for p in polygon] + [tuple(polygon[0])], fill='#61ba68', width=width)
    for box in qc['windows']:
        draw.rectangle(tuple(np.rint(box).astype(int)), outline='#ff7a3b', width=width)
    image.thumbnail((1400, 1400))
    image.save(path)
