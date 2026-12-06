"""Configuration, reference validation and provenance."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pandas as pd
import yaml


class InputError(ValueError):
    """An input cannot safely be analyzed."""


@dataclass(frozen=True)
class Settings:
    """Loaded configuration and exact source hash."""

    values: dict[str, Any]
    path: Path
    sha256: str


def file_hash(path: Path) -> str:
    """Hash the exact file bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_settings(path: Path) -> Settings:
    """Read settings without resolving TBD values by guessing."""
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise InputError(f"설정이 YAML 매핑이 아닙니다: {path}")
    if "input" in values:
        validate_photometry(values)
    return Settings(values, path.resolve(), file_hash(path))


def validate_photometry(values: dict[str, Any]) -> None:
    """Refuse unsupported analysis choices rather than silently ignoring them."""
    expected = [("linearize", "eotf", "from_icc_or_srgb"),
                ("linearize", "tonecurve_fit", "pchip_monotone_neutral6"),
                ("colormodel", "target", "XYZ_D50"),
                ("metrics", "observer", "2deg"), ("metrics", "white_point", "D50"),
                ("selection", "ranking", "total_uv_length"),
                ("selection", "monotonicity", "pca_reverse_fraction")]
    try:
        from .qc import validate_options
        validate_options(values.get('qc', {}))
        if values.get('calibration',{}).get('model','trajectory_pchip') not in ('trajectory_pchip','four_pl','pls','gp'):
            raise InputError('Unknown calibration.model')
        if str(values['metrics'].get('primary','uv')).lower() not in ('uv','lab','deltaa','da','multichannel','multi','tbd'):
            raise InputError('Unknown metrics.primary')
        differencing = values.get('differencing', {})
        if differencing.get('mode', 'pairwise') != 'pairwise':
            raise InputError('Only pairwise differencing is supported; no position interpolation')
        if differencing.get('frame_control', 'neg') not in ('neg', 'heat', 'background'):
            raise InputError('frame_control must be neg, heat or background')
        policy = values.get('linear_values', {})
        if policy.get('negative_policy', 'reject') not in ('reject', 'zero_within_patch_noise'):
            raise InputError('Invalid negative_policy')
        multiplier = policy.get('noise_sigma_multiplier', 0)
        if isinstance(multiplier, bool) or not isinstance(multiplier, (int,float)) or not np.isfinite(multiplier) or multiplier < 0:
            raise InputError('noise_sigma_multiplier must be finite and nonnegative')
        log = values.get('capture_log', {})
        for key in ('experiment_codes', 'condition_codes'):
            codes = log.get(key, {})
            if not isinstance(codes, dict) or any(not isinstance(k, str) or not isinstance(v, str) or not k or not v for k,v in codes.items()):
                raise InputError('Label code tables must map explicit strings to descriptions')
        if log.get('apply_evaporation_correction', False) is not False:
            raise InputError('M5 reports evaporation only; concentration correction is not implemented')
        background = values['metrics'].get('background_window')
        if background is not None and (not isinstance(background, list) or len(background) != 4 or any(type(x) is not int for x in background)):
            raise InputError('background_window must be four integer fixture coordinates')
        if values['roi']['estimator'] not in ('trimmed_mean_20', 'median'):
            raise InputError('ROI estimator must be trimmed_mean_20 or median')
        if values['roi']['estimator'] == 'trimmed_mean_20' and values['roi']['trim_fraction_each_tail'] != .2:
            raise InputError('trimmed_mean_20 requires 20% in each tail')
        if 'tubes' in values:
            tube = values['tubes']
            smoothing = np.asarray(tube['wall_smoothing_sigma'],float)
            if smoothing.shape != (2,) or not np.isfinite(smoothing).all() or (smoothing <= 0).any():
                raise InputError('Invalid wall smoothing')
            for key in ('width_fraction','end_margin_diameter_frac','edge_min',
                        'width_tolerance_frac','center_residual_frac','max_slope','max_wall_gap_diameter_frac'):
                if not isinstance(tube[key],(int,float)) or not np.isfinite(tube[key]) or not 0 < tube[key] < 1:
                    raise InputError(f'Invalid tubes.{key}')
            if not isinstance(tube['min_rows'],int) or tube['min_rows'] < 3:
                raise InputError('Invalid tubes.min_rows')
            for key in ('profile_enabled','rotation_enabled','thresholds_validated'):
                if not isinstance(tube[key],bool):
                    raise InputError(f'tubes.{key} must be boolean')
            if tube.get('roi_method','central_strip') not in ('central_strip','profile'):
                raise InputError('tubes.roi_method must be central_strip or profile')
            if tube.get('roi_method') == 'profile' and not tube['profile_enabled']:
                raise InputError('Profile ROI method requires profile_enabled and measured incident RGB')
            if tube['profile_enabled']:
                incident = np.asarray(tube['profile_incident_rgb'],float)
                if incident.shape != (3,) or not np.isfinite(incident).all() or (incident <= 0).any():
                    raise InputError('Profile needs measured incident RGB')
        if values['colormodel']['model'] not in ('M1', 'M2', 'M3', 'auto'):
            raise InputError('Supported color models: M1/M2/M3(140 patches)/auto')
        if values['colormodel']['model'] == 'auto' and str(values['input']['dataset']).lower() != 'colorimetric-cc':
            raise InputError('AUTO_MODEL_REQUIRES_COLORIMETRIC_CC')
        model_options = values['colormodel']
        margin = model_options.get('simplicity_margin_dE00', .3)
        if type(margin) not in (int,float) or not np.isfinite(margin) or margin < 0:
            raise InputError('simplicity_margin_dE00 must be nonnegative and finite')
        if not isinstance(model_options.get('nonlinear_de00', False), bool):
            raise InputError('nonlinear_de00 must be boolean')
        drift = model_options.get('session_start_de00_max', 'TBD')
        if drift != 'TBD' and (not isinstance(drift, (int,float)) or not np.isfinite(drift) or drift < 0):
            raise InputError('session_start_de00_max must be nonnegative or TBD')
        input_format = values['input']['format']
        if input_format not in ('jpeg_heif', 'raw'):
            raise InputError('input.format은 jpeg_heif 또는 raw입니다.')
        if values['input']['bit_depth'] != (8 if input_format == 'jpeg_heif' else 'from_metadata'):
            raise InputError('JPEG bit_depth은 8, RAW는 from_metadata여야 합니다.')
        for section, key, supported in expected:
            if values[section][key] != supported:
                raise InputError(f"현재 지원 설정: {section}.{key}={supported}")
        if not isinstance(values["input"]["synthetic"], bool):
            raise InputError("input.synthetic은 true/false여야 합니다.")
        if not isinstance(values['darkflat']['enabled'], bool):
            raise InputError('darkflat.enabled는 true/false여야 합니다.')
        sigma = values['darkflat']['flat_blur_sigma_px']
        if values['darkflat']['enabled'] and (not isinstance(sigma, (int, float))
                                              or not np.isfinite(sigma) or sigma < 0):
            raise InputError('flat_blur_sigma_px를 비음수로 확정하세요.')
        if not 0 < values['raw']['saturation_fraction'] <= 1:
            raise InputError('RAW 포화 비율이 잘못됐습니다.')
        if not isinstance(values['geometry']['chart_fallback'], bool):
            raise InputError('geometry.chart_fallback은 true/false여야 합니다.')
        if not isinstance(values["burst_n"], int) or values["burst_n"] < 1:
            raise InputError("burst_n은 양의 정수여야 합니다.")
        if not 0 < values["plate"]["well_roi_diameter_frac"] <= 1:
            raise InputError("웰 ROI 지름 비율은 0 초과 1 이하여야 합니다.")
        if not 0 <= values["roi"]["trim_fraction_each_tail"] < 0.5:
            raise InputError("절사 비율은 각 꼬리에서 0 이상 0.5 미만이어야 합니다.")
        if not 0 <= values["linearize"]["sat_lo"] < values["linearize"]["sat_hi"] <= 255:
            raise InputError("8-bit 포화 임계값 순서가 잘못됐습니다.")
        for section,key in [("linearize","tonecurve_resid_max"),("chart","patch_cv_flag")]:
            item = values[section][key]
            if item != "TBD" and (not isinstance(item,(int,float)) or not np.isfinite(item) or item < 0):
                raise InputError(f"{section}.{key}는 비음수 또는 TBD여야 합니다.")
    except KeyError as exc:
        raise InputError(f"필수 설정 항목 누락: {exc}") from exc


def git_commit(root: Path) -> str:
    """Return a commit identifier or an explicit unavailable status."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8",
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNCOMMITTED"


def source_provenance() -> dict[str, Any]:
    """Fingerprint executable source even before a commit or in a dirty checkout."""
    source = Path(__file__).resolve().parent
    root = source.parents[1]
    files = {p.relative_to(root).as_posix():file_hash(p) for p in sorted(source.glob("*.py"))}
    for name in ('pyproject.toml', 'requirements.lock.txt'):
        if (root/name).exists():
            files[name] = file_hash(root/name)
    payload = "\n".join(f"{name}:{digest}" for name,digest in sorted(files.items()))
    try:
        dirty = bool(subprocess.check_output(["git","status","--porcelain"],cwd=root,
                                            stderr=subprocess.DEVNULL,text=True).strip())
    except (OSError,subprocess.CalledProcessError):
        dirty = True
    return {"code_source_hash":hashlib.sha256(payload.encode()).hexdigest(),
            "code_dirty":dirty, "source_files":files}


REFERENCE_COLUMNS = ["patch_id", "X", "Y", "Z", "neutral", "source", "edition",
                     "white_point", "observer", "synthetic"]


def load_reference(path: Path, synthetic: bool, count: int) -> pd.DataFrame:
    """Require traceable XYZ reference values; never substitute remembered values."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=REFERENCE_COLUMNS).to_csv(path, index=False)
        raise InputError(f"TODO: 색상표 기준값과 출처·판 버전을 채우세요: {path}")
    table = pd.read_csv(path)
    if not set(REFERENCE_COLUMNS).issubset(table.columns) or len(table) != count:
        raise InputError(f"TODO: {count}패치 기준값·출처·판 버전이 필요합니다: {path}")
    if table[REFERENCE_COLUMNS].isna().any().any():
        raise InputError("색상표 기준값에 빈 항목이 있습니다.")
    for field in ("source", "edition"):
        if table[field].astype(str).str.strip().isin(["", "TBD", "TODO"]).any():
            raise InputError(f"색상표 {field}가 미정입니다.")
    for field in ("neutral", "synthetic"):
        parsed = table[field].astype(str).str.lower().map({"true": True, "false": False,
                                                        "1": True, "0": False})
        if parsed.isna().any():
            raise InputError(f"{field}는 true/false여야 합니다.")
        table[field] = parsed.astype(bool)
    if not synthetic and table.synthetic.any():
        raise InputError("합성 기준값으로 실제 사진을 보정할 수 없습니다.")
    if not (table.white_point.eq("D50").all() and table.observer.eq("2deg").all()):
        raise InputError("기준값은 XYZ D50 / 2deg여야 합니다.")
    xyz = table[["X", "Y", "Z"]].to_numpy(dtype=float)
    if not np.isfinite(xyz).all() or (xyz < 0).any() or (xyz > 1.5).any():
        raise InputError("XYZ 기준값은 유한한 상대값(Y 백색=1)이어야 합니다.")
    if table.patch_id.duplicated().any() or list(table.patch_id) != list(range(count)):
        raise InputError("patch_id는 템플릿 행 우선 순서의 0부터 연속 번호여야 합니다.")
    if table.neutral.sum() != 6:
        raise InputError("톤커브 보정에 무채색 패치 6개가 필요합니다.")
    return table
