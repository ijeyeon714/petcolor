"""ArUco template registration without silent manual-coordinate fallback."""

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from .config import InputError


@dataclass(frozen=True)
class Geometry:
    """Homography mapping canonical fixture coordinates to image pixels."""

    homography: NDArray[np.float64]
    marker_centers: NDArray[np.float64]
    method: str = 'aruco'
    scope: str = 'fixture'
    reprojection_error: float = 0.0


def dictionary(config: dict[str, Any]) -> Any:
    """Read an OpenCV dictionary name from the fixture."""
    name = config["dictionary"]
    if not name.startswith("DICT_") or not hasattr(cv2.aruco, name):
        raise InputError(f"잘못된 ArUco 사전: {name}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def register(rgb: NDArray[np.uint8], fixture: dict[str, Any]) -> Geometry:
    """Locate all four required markers and solve template registration."""
    conf = fixture["aruco"]
    detector = cv2.aruco.ArucoDetector(dictionary(conf), cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    if ids is None:
        raise InputError("ArUco 검출 실패: 오버레이를 확인하고 재촬영하세요.")
    found: dict[int, Any] = {}
    for marker, marker_id in zip(corners, ids.ravel()):
        if int(marker_id) in found:
            raise InputError("중복 ArUco ID가 있습니다.")
        found[int(marker_id)] = marker[0]
    if not all(i in found for i in conf["ids"]):
        raise InputError("거치대의 필수 ArUco 마커 4개를 모두 검출해야 합니다.")
    centers = np.array([found[i].mean(axis=0) for i in conf["ids"]], dtype=np.float64)
    if abs(cv2.contourArea(centers.astype(np.float32))) < 1:
        raise InputError("ArUco 기하가 퇴화했습니다.")
    half = conf["marker_size"]/2
    offsets = np.array([[-half,-half],[half-1,-half],[half-1,half-1],[-half,half-1]])
    source = np.concatenate([np.asarray(center)+offsets for center in conf["centers"]])
    target = np.concatenate([found[i] for i in conf["ids"]]).astype(float)
    h, _ = cv2.findHomography(source, target, 0)
    if h is None or not np.isfinite(h).all():
        raise InputError("호모그래피 계산 실패.")
    projected = cv2.perspectiveTransform(source[None],h)[0]
    error = np.linalg.norm(projected-target,axis=1).max()
    if error > conf["max_reprojection_px"]:
        raise InputError(f"ArUco 재투영 오차 초과: {error:.3g}px")
    return Geometry(h, centers, reprojection_error=float(error))


def map_points(points: NDArray[np.float64], geometry: Geometry) -> NDArray[np.float64]:
    """Project canonical points into the source image."""
    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float64)[None],
                                    geometry.homography)[0]


def rectify(values: NDArray, geometry: Geometry, fixture: dict[str, Any],
            nearest: bool = False) -> NDArray:
    """Resample only linear values or masks into fixture coordinates."""
    size = (fixture["canvas"]["width"], fixture["canvas"]["height"])
    return cv2.warpPerspective(values, geometry.homography, size,
                               flags=cv2.WARP_INVERSE_MAP | (cv2.INTER_NEAREST if nearest
                                                             else cv2.INTER_LINEAR))


def chart_boxes(fixture: dict[str, Any], area_fraction: float) -> list[tuple[int, int, int, int]]:
    """Return patch-center rectangles with the requested area fraction."""
    conf = fixture["chart"]
    if not 0 < area_fraction <= 1:
        raise InputError("patch_area_frac는 0 초과 1 이하여야 합니다.")
    width, height = np.asarray(conf["patch_size"]) * np.sqrt(area_fraction)
    boxes = []
    for row in range(conf["rows"]):
        for col in range(conf["cols"]):
            x, y = np.asarray(conf["origin_center"]) + np.asarray(conf["pitch"]) * [col, row]
            boxes.append((round(x-width/2), round(y-height/2), round(x+width/2), round(y+height/2)))
    return boxes


def register_chart_fallback(rgb: NDArray[np.uint8], fixture: dict[str, Any],
                            reference_rgb: np.ndarray) -> Geometry:
    """Recover a chart-only transform using the optional segmentation detector."""
    try:
        from colour_checker_detection import detect_colour_checkers_segmentation
    except ImportError as exc:
        raise InputError('colour-checker-detection 설치가 필요합니다.') from exc
    if (fixture['chart']['rows'], fixture['chart']['cols']) != (4, 6):
        raise InputError('보조 색상표 검출은 Classic 24 배열만 지원합니다.')
    portrait = rgb.shape[0] > rgb.shape[1]
    detection = cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE) if portrait else rgb
    width = detection.shape[1]
    results = detect_colour_checkers_segmentation(
        detection.astype(np.float32)/255, additional_data=True,
        apply_cctf_decoding=False, reference_values=reference_rgb,
        segmenter_kwargs={'apply_cctf_encoding': False},
        working_width=width, working_height=round(width*4/6))
    if len(results) != 1:
        raise InputError(f'보조 색상표 검출 결과 {len(results)}개: 단일 판을 확정할 수 없습니다.')
    target = np.asarray(results[0].quadrilateral, dtype=np.float64)
    if portrait:
        target = np.column_stack((target[:,1], rgb.shape[0]-1-target[:,0]))
    conf = fixture['chart']
    center, pitch = np.asarray(conf['origin_center']), np.asarray(conf['pitch'])
    left, top = center-pitch/2
    right, bottom = center+pitch*(np.array([conf['cols'],conf['rows']])-.5)
    source = np.array([[right,top],[right,bottom],[left,bottom],[left,top]], dtype=np.float32)
    h = cv2.getPerspectiveTransform(source, target.astype(np.float32))
    if not np.isfinite(h).all() or abs(np.linalg.det(h)) < np.finfo(float).eps:
        raise InputError('보조 색상표 기하가 퇴화했습니다.')
    return Geometry(h, np.empty((0,2)), 'colour_checker_segmentation', 'chart')


def rectify_mask(mask: np.ndarray, geometry: Geometry, fixture: dict[str, Any]) -> np.ndarray:
    """Mark every destination touched by an invalid bilinear source contributor."""
    return rectify(mask.astype(np.float32), geometry, fixture) > 0
