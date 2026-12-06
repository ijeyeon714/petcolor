"""Frame/burst analysis with per-well QC, failure preservation and overlays."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from .colormodel import select_model, model_audit, xyz_to_uv, empty_model_audit, fit_failure_audit, validate_model_stage
from .config import InputError, Settings, file_hash, git_commit, load_reference
from .geometry import chart_boxes, map_points
from .image_io import decode_image
from .plate import extract_well, well_center


@dataclass(frozen=True)
class Analysis:
    """Burst-representative well table, individual observations and frame QC."""

    wells: pd.DataFrame
    observations: pd.DataFrame
    frames: pd.DataFrame


def load_layout(path: Path, fixture: dict[str, Any], blank: bool = False) -> pd.DataFrame:
    """Validate explicit physical well-to-sample mappings."""
    table = pd.read_csv(path, dtype={"well": str, "composition": str})
    required = {"well", "composition", "pH", "repeat"}
    if not required.issubset(table) or table.empty:
        raise InputError(f"레이아웃은 {sorted(required)} 열과 데이터 행이 필요합니다.")
    if table[list(required)].isna().any().any() or table.well.duplicated().any():
        raise InputError("레이아웃에 빈 값 또는 중복 웰이 있습니다.")
    table.pH = pd.to_numeric(table.pH, errors="raise")
    table["repeat"] = pd.to_numeric(table["repeat"], errors="raise")
    if not np.isfinite(table[["pH", "repeat"]].to_numpy()).all():
        raise InputError("레이아웃 pH/반복 번호는 유한해야 합니다.")
    if ((table["repeat"] < 1) | (table["repeat"] % 1 != 0)).any():
        raise InputError("반복 번호는 1 이상의 정수여야 합니다.")
    if table.duplicated(["composition", "pH", "repeat"]).any():
        raise InputError("같은 조성/pH/반복의 중복 매핑이 있습니다.")
    for well in table.well:
        well_center(well, fixture)
    expected_role = "blank" if blank else "standard"
    if "role" in table and not table.role.eq(expected_role).all():
        raise InputError(f"이 레이아웃의 role은 {expected_role}여야 합니다.")
    table["role"] = expected_role
    if blank and (table.groupby("composition").pH.nunique() != 1).any():
        raise InputError("조성별 blank는 같은 pH에서 반복해야 합니다.")
    return table


def _save_overlay(path: Path, rgb: np.ndarray, metadata: dict[str, Any]) -> None:
    """Embed exact analysis provenance in every overlay PNG."""
    info = PngInfo()
    for key in ["config_hash", "code_commit", "image_hash", "qc_reason", "flags",
                "session_hash", "reference_hash", "darkflat_key", "geometry_method", "geometry_scope"]:
        info.add_text(key,str(metadata.get(key,"")))
    Image.fromarray(rgb).save(path,pnginfo=info)


def _failure_overlay(path: Path, rgb: np.ndarray | None, metadata: dict[str, Any]) -> None:
    """Save a visible failure artifact even when registration fails."""
    canvas = rgb.copy() if rgb is not None else np.full((200, 900, 3), 255, np.uint8)
    cv2.putText(canvas, "REJECTED - see frames.csv for reason", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 0, 0), 2)
    _save_overlay(path,canvas,metadata)


def analyze(images: list[Path], layout: pd.DataFrame, settings: Settings,
            fixture: dict[str, Any], output: Path, prefix: str = "plate", session=None) -> Analysis:
    """Analyze a single registered burst; retain every rejected well and frame."""
    config = settings.values
    validate_model_stage(config['colormodel'],config['input']['dataset'])
    from .preprocess import prepare_frame
    if config['input']['format'] != 'jpeg_heif':
        raise InputError('composition-select는 JPEG/HEIF 전용입니다.')
    if session is not None and session.input_format != 'jpeg_heif':
        raise InputError('composition-select는 JPEG/HEIF 전용입니다. RAW는 preprocess를 사용하세요.')
    if config["input"].get("dataset") not in {"composition", "synthetic"}:
        raise InputError("마일스톤 0은 composition 데이터만 처리합니다. Validation/시계열 접근 금지.")
    if not config["input"]["synthetic"] and fixture.get("synthetic_geometry") is not False:
        raise InputError("실제 사진에는 실제 거치대 치수를 입력하고 synthetic_geometry: false로 확인해야 합니다.")
    if not images or len({p.resolve() for p in images}) != len(images):
        raise InputError("서로 다른 원본 이미지가 한 장 이상 필요합니다.")
    reference_path = (settings.path.parent / config["chart"]["reference_csv"]).resolve()
    reference = load_reference(reference_path, config["input"]["synthetic"],
                               fixture["chart"]["rows"]*fixture["chart"]["cols"])
    output.mkdir(parents=True, exist_ok=True)
    boxes = chart_boxes(fixture, config["chart"]["patch_area_frac"])
    observations: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    commit = git_commit(Path(__file__).resolve().parents[2])
    baseline = None
    for index, path in enumerate(images):
        rgb = None
        overlay_path = output / f"{prefix}_{index:03d}_{path.stem}_overlay.png"
        row: dict[str, Any] = dict(**empty_model_audit(), image=str(path.resolve()), image_hash=file_hash(path),
                                   config_hash=settings.sha256, code_commit=commit,
                                   input_format=path.suffix.lower(), source_bit_depth=8)
        try:
            frame = decode_image(path)
            rgb = frame.rgb
            flags = list(frame.flags)
            if len(images) != config["burst_n"]:
                flags.append("INCOMPLETE_BURST")
            if not config["input"]["synthetic"]:
                flags += ["EXPLORATORY", "ACQUISITION_NOT_FULLY_VERIFIED"]
            if config["illumination"]["mode"] == "backlight" and config["illumination"].get(
                    "separate_chart_frontlight") is not True:
                flags.append("BACKLIGHT_CHART_FRONTLIGHT_UNVERIFIED")
            for field, exif_key in (("phone", "Model"), ("iso", "ISOSpeedRatings"),
                                    ("shutter", "ExposureTime")):
                expected = config["acquisition"][field]
                actual = frame.exif.get(exif_key)
                if expected != "TBD" and actual is not None and str(expected) != actual:
                    flags.append(f"EXIF_MISMATCH_{field.upper()}")
            prepared = prepare_frame(path, settings, fixture, reference, session,
                                     output/'darkflat_cache', allow_chart_only=False)
            geometry, clipped, linear, valid = (prepared.geometry, prepared.saturated,
                                                prepared.pre_tone, prepared.valid)
            flags = list(dict.fromkeys(flags + list(prepared.flags)))
            neutral = reference.neutral.to_numpy()
            tone, corrected = prepared.tone, prepared.rgb
            noise_floor, patches = prepared.noise_floor, prepared.patches
            model, candidates = select_model(patches.rgb, reference, config['colormodel'],dataset=config['input']['dataset'])
            if index == 0:
                baseline = model
            elif baseline is None:
                flags.append('SESSION_START_MODEL_UNAVAILABLE')
            row.update(model_audit(model, candidates, patches.rgb, baseline))
            row.update(color_space=frame.color_space, exif=str(frame.exif),
                       tonecurve_resid=tone.residual, chart_mean_de00=model.cv_de00.mean(),
                       chart_neutral_de00=model.cv_de00[neutral].mean(),
                       chart_cv_max=patches.cv.max(), reference_hash=file_hash(reference_path),
                       m1_matrix=candidates['M1'].matrix.tolist() if candidates['M1'] else None, darkflat_key=prepared.darkflat_key,
                       geometry_method=geometry.method, reprojection_error_px=geometry.reprojection_error)
            reject_reasons = []
            for value, threshold, reason in (
                (row["chart_mean_de00"], config["qc"]["chart_mean_de00_max"], "CHART_MEAN_DE00"),
                (row["chart_neutral_de00"], config["qc"]["chart_neutral_de00_max"], "CHART_NEUTRAL_DE00"),
                (tone.residual, config["linearize"]["tonecurve_resid_max"], "TONECURVE_RESID"),
            ):
                if threshold == "TBD":
                    flags.append(f"{reason}_THRESHOLD_UNVALIDATED")
                elif value > threshold:
                    reject_reasons.append(reason)
            drift_limit = config['colormodel'].get('session_start_de00_max', 'TBD')
            if drift_limit == 'TBD':
                flags.append('SESSION_DRIFT_THRESHOLD_UNVALIDATED')
            elif baseline is not None and row['session_start_de00_max'] > drift_limit:
                flags.append('SESSION_MODEL_DRIFT')
            if index == 0 and reject_reasons:
                baseline = None
            cv_threshold = config["chart"]["patch_cv_flag"]
            if cv_threshold == "TBD":
                flags.append("PATCH_CV_THRESHOLD_UNVALIDATED")
            elif patches.cv.max() > cv_threshold:
                flags.append("PATCH_CV_HIGH")
            # Persist per-patch QC and fitted transforms for audit.
            pd.DataFrame(dict(patch_id=reference.patch_id, patch_cv=patches.cv,
                              saturation=patches.saturation, lopo_de00=model.cv_de00,
                              config_hash=settings.sha256, reference_hash=file_hash(reference_path),
                              code_commit=commit)).to_csv(
                                  output / f"{prefix}_{index:03d}_patch_qc.csv", index=False)
            canvas = frame.rgb.copy()
            frame_observation_start = len(observations)
            frame_roi_saturation = False
            for box in boxes:
                x0, y0, x1, y1 = box
                polygon = map_points(np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]], float), geometry)
                cv2.polylines(canvas, [np.rint(polygon).astype(np.int32)], True, (0,255,0), 2)
            for marker in geometry.marker_centers:
                cv2.circle(canvas, tuple(np.rint(marker).astype(int)), 8, (0,255,255), 2)
            for record in layout.to_dict("records"):
                observation = dict(record, image=str(path.resolve()), **{
                    f"rgb_{c}": np.nan for c in "RGB"}, **{c: np.nan for c in ["X","Y","Z"]},
                    qc_status="reject", qc_reason=";".join(reject_reasons), flags=";".join(flags))
                try:
                    x,y = well_center(record["well"], fixture)
                    radius = fixture["plate"]["well_diameter"]*config["plate"]["well_roi_diameter_frac"]/2
                    yy,xx = np.ogrid[:clipped.shape[0],:clipped.shape[1]]
                    roi_pixels = (xx-x)**2+(yy-y)**2 <= radius**2
                    if clipped[roi_pixels].any():
                        frame_roi_saturation = True
                    well = extract_well(corrected, clipped, valid, record["well"], fixture, config, noise_floor)
                    xyz = model.predict(well.rgb)
                    xyz_to_uv(xyz)  # Validate physical output; do not average chromaticities.
                    local_reasons = reject_reasons.copy()
                    if well.saturated_fraction > 0:
                        local_reasons.append("ROI_SATURATION")
                    if well.mask_fraction > config["qc"]["mask_fraction_max"]:
                        local_reasons.append("MASK_FRACTION_HIGH")
                    local_flags = flags.copy()
                    roi_linear = linear[well.roi]
                    outside = ((roi_linear < tone.bounds[:,0]) | (roi_linear > tone.bounds[:,1])).any(axis=1)
                    observation["tonecurve_outside_support_fraction"] = float(outside.mean())
                    if outside.any():
                        local_flags.append("TONECURVE_EXTRAPOLATION")
                    observation.update(dict(zip(["rgb_R","rgb_G","rgb_B"], well.rgb)))
                    observation.update(dict(zip(["X","Y","Z"], xyz)))
                    observation.update(dict(zip(["se_R","se_G","se_B"], well.standard_error)))
                    observation.update(mask_fraction=well.mask_fraction,
                                       saturation_fraction=well.saturated_fraction, n_pixels=well.n_pixels,
                                       qc_status="reject" if local_reasons else "flag" if local_flags else "pass",
                                       qc_reason=";".join(local_reasons), flags=";".join(local_flags))
                    removed = cv2.warpPerspective(well.removed.astype(np.uint8), geometry.homography,
                                                  (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_NEAREST)
                    canvas[removed > 0] = (255,0,0)
                    contours, _ = cv2.findContours(well.roi.astype(np.uint8), cv2.RETR_EXTERNAL,
                                                   cv2.CHAIN_APPROX_SIMPLE)
                    for contour in contours:
                        mapped = map_points(contour[:,0,:].astype(float), geometry)
                        cv2.polylines(canvas, [np.rint(mapped).astype(np.int32)], True, (255,180,0), 1)
                except InputError as exc:
                    observation["qc_reason"] = ";".join(reject_reasons+[str(exc)])
                center = map_points(np.array([well_center(record["well"], fixture)]), geometry)[0]
                cv2.putText(canvas, record["well"], tuple(np.rint(center).astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255,255,255), 1)
                observations.append(observation)
            if frame_roi_saturation:
                reject_reasons.append("FRAME_ROI_SATURATION")
                for observation in observations[frame_observation_start:]:
                    observation["qc_status"] = "reject"
                    observation["qc_reason"] = ";".join(filter(None,[observation["qc_reason"],
                                                                     "FRAME_ROI_SATURATION"]))
            if index == 0 and reject_reasons:
                baseline = None
            row.update(qc_status="reject" if reject_reasons else "flag" if flags else "pass",
                       qc_reason=";".join(reject_reasons), flags=";".join(flags))
            _save_overlay(overlay_path,canvas,row)
        except (InputError, OSError, ValueError) as exc:
            if index == 0:
                baseline = None
            row.update(qc_status="reject", qc_reason=str(exc))
            row.update(fit_failure_audit(exc))
            _failure_overlay(overlay_path, rgb, row)
            for record in layout.to_dict("records"):
                observations.append(dict(record, image=str(path.resolve()), qc_status="reject",
                                         qc_reason=str(exc), flags="", **{c: np.nan for c in
                                         ["rgb_R","rgb_G","rgb_B","X","Y","Z"]}))
        frames.append(row)
    obs = pd.DataFrame(observations)
    representatives = []
    for well_id, group in obs.groupby("well", sort=False):
        first = group.iloc[0]
        rejected = group.qc_status.eq("reject").any()
        means = group[["rgb_R","rgb_G","rgb_B","X","Y","Z"]].mean()
        # One bad frame invalidates the burst: never silently select the surviving images.
        if rejected:
            means[:] = np.nan
        uv = xyz_to_uv(means[["X","Y","Z"]].to_numpy()) if not rejected else [np.nan,np.nan]
        reason = ";".join(sorted({r for r in group.qc_reason if r}))
        flags = ";".join(sorted({f for item in group["flags"] for f in item.split(";") if f}))
        representatives.append(dict(well=well_id, composition=first.composition, pH=first.pH,
                                    repeat=first["repeat"], role=first.role, **means.to_dict(),
                                    u=uv[0], v=uv[1], burst_n=len(group),
                                    mask_fraction_max=group["mask_fraction"].max() if "mask_fraction" in group else np.nan,
                                    saturation_fraction_max=group["saturation_fraction"].max() if "saturation_fraction" in group else np.nan,
                                    n_pixels_min=group["n_pixels"].min() if "n_pixels" in group else np.nan,
                                    burst_xyz_sd=float(np.linalg.norm(group[["X","Y","Z"]].std(ddof=1)))
                                    if len(group)>1 and not rejected else np.nan,
                                    qc_status="reject" if rejected else "flag" if flags else "pass",
                                    qc_reason=reason, flags=flags, config_hash=settings.sha256,
                                    code_commit=commit, reference_hash=file_hash(reference_path),
                                    white_point="D50", observer="2deg", input_format="jpeg_heif",
                                    source_bit_depth=8))
    return Analysis(pd.DataFrame(representatives), obs, pd.DataFrame(frames))
