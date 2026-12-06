"""Known-truth JPEG/HEIF plate scenes, explicitly separate from real chart data."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Any

import colour
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageCms
import yaml

from .colormodel import white_xyz, xyz_to_uv
from .config import InputError, Settings
from .geometry import chart_boxes, dictionary
from .plate import well_center


@dataclass(frozen=True)
class SyntheticDataset:
    """Paths for an explicit synthetic burst and its ground truth."""

    images: tuple[Path, ...]
    config: Path
    fixture: Path
    layout: Path
    blanks: Path
    truth: Path


def camera_matrix(space: str) -> np.ndarray:
    """Derive an RGB-to-D50 matrix from the colour library, not memorized constants."""
    cs = colour.RGB_COLOURSPACES[space]
    adaptation = colour.adaptation.matrix_chromatic_adaptation_VonKries(
        colour.xy_to_XYZ(cs.whitepoint), white_xyz(), transform="Bradford")
    primary_matrix = colour.normalised_primary_matrix(cs.primaries, cs.whitepoint)
    return (adaptation @ primary_matrix).T


def embedded_profile(space: str) -> bytes:
    """Build a valid matrix Display-P3 ICC using a standard sRGB transfer curve."""
    original = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    if space == "sRGB":
        return original
    if space != "Display P3":
        raise InputError("합성 색공간은 sRGB 또는 Display P3입니다.")
    tags: dict[bytes, bytes] = {}
    count = struct.unpack_from(">I", original, 128)[0]
    for i in range(count):
        signature, offset, size = struct.unpack_from(">4sII", original, 132+12*i)
        tags[signature] = original[offset:offset+size]
    name = "Display P3".encode("utf-16-be")
    tags[b"desc"] = b"mluc"+bytes(4)+struct.pack(">II", 1, 12)+b"enUS"+struct.pack(">II", len(name), 28)+name
    matrix = camera_matrix(space)
    for i, tag in enumerate([b"rXYZ", b"gXYZ", b"bXYZ"]):
        tags[tag] = b"XYZ "+bytes(4)+struct.pack(">iii", *np.rint(matrix[i]*65536).astype(int))
    start = 132+12*len(tags)
    payload, entries = bytearray(), bytearray()
    for tag, data in tags.items():
        entries.extend(struct.pack(">4sII", tag, start+len(payload), len(data)))
        payload.extend(data)
        payload.extend(bytes((-len(data)) % 4))
    header = bytearray(original[:128])
    header[0:4] = struct.pack(">I", start+len(payload))
    header[84:100] = bytes(16)
    return bytes(header)+struct.pack(">I", len(tags))+bytes(entries)+bytes(payload)


def generate(output: Path, settings: Settings, fixture: dict[str, Any],
             format: str = "jpeg") -> SyntheticDataset:
    """Generate an independent-well scene with five noisy exposures and truth CSV."""
    output.mkdir(parents=True, exist_ok=True)
    config = deepcopy(settings.values)
    config['frozen'] = False
    conf = config["synth"]
    rng = np.random.default_rng(conf["seed"])
    config["input"]["synthetic"] = True
    config["input"]["dataset"] = "synthetic"
    config["chart"]["reference_csv"] = "reference.csv"
    height, width = fixture["canvas"]["height"], fixture["canvas"]["width"]
    scene = np.full((height,width,3), 0.7, dtype=float)
    count = fixture["chart"]["rows"]*fixture["chart"]["cols"]
    patch_rgb = rng.uniform(conf["color_rgb_min"], conf["color_rgb_max"], (count,3))
    neutral = np.zeros(count, bool)
    neutral[-6:] = True
    patch_rgb[-6:] = np.asarray(conf["neutral_y"])[:,None]
    matrix = camera_matrix(conf["color_space"])
    patch_xyz = patch_rgb @ matrix
    reference = pd.DataFrame(dict(patch_id=range(count), X=patch_xyz[:,0], Y=patch_xyz[:,1],
                                  Z=patch_xyz[:,2], neutral=neutral,
                                  source="synthetic generator; colour-science "+colour.__version__,
                                  edition="SYNTHETIC_V0_NOT_COLORCHECKER", white_point="D50",
                                  observer="2deg", synthetic=True))
    reference.to_csv(output / "reference.csv", index=False)
    for color, (x0,y0,x1,y1) in zip(patch_rgb, chart_boxes(fixture, 1.0)):
        scene[y0:y1,x0:x1] = color
    records, blank_records, truth = [], [], []
    well_conf = fixture["plate"]
    all_wells = [f"{chr(ord('A')+r)}{c+1}" for r in range(well_conf["rows"])
                 for c in range(well_conf["cols"])]
    needed = len(conf["composition_scales"])*(len(conf["ph_values"])*conf["repeats"]+conf["blank_repeats"])
    if needed > len(all_wells):
        raise InputError("합성 조성/blank 웰 수가 설정 플레이트 용량보다 큽니다.")
    position = 0
    yy, xx = np.ogrid[:height,:width]
    base, direction = np.array(conf["base_rgb"]), np.array(conf["direction_rgb"])
    for name, scale in conf["composition_scales"].items():
        for ph in conf["ph_values"]:
            t = (ph-min(conf["ph_values"]))/np.ptp(conf["ph_values"])
            for repeat in range(1, conf["repeats"]+1):
                well_id = all_wells[position]
                position += 1
                color = base+scale*t*direction
                x,y = well_center(well_id, fixture)
                mask = (xx-x)**2+(yy-y)**2 <= (well_conf["well_diameter"]/2)**2
                scene[mask] = color
                records.append(dict(well=well_id, composition=name, pH=ph, repeat=repeat, role="standard"))
                xyz = color @ matrix
                uv = xyz_to_uv(xyz)
                truth.append(dict(well=well_id, X=xyz[0],Y=xyz[1],Z=xyz[2],u=uv[0],v=uv[1]))
        for repeat in range(1,conf["blank_repeats"]+1):
            well_id = all_wells[position]
            position += 1
            x,y = well_center(well_id, fixture)
            color = base+scale*direction
            scene[(xx-x)**2+(yy-y)**2 <= (well_conf["well_diameter"]/2)**2] = color
            blank_records.append(dict(well=well_id, composition=name, pH=max(conf["ph_values"]),
                                      repeat=repeat, role="blank"))
    pd.DataFrame(records).to_csv(output / "layout.csv", index=False)
    pd.DataFrame(blank_records).to_csv(output / "blanks.csv", index=False)
    pd.DataFrame(truth).to_csv(output / "truth.csv", index=False)
    (output / "photometry.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (output / "fixture.yaml").write_text(yaml.safe_dump(fixture, sort_keys=False), encoding="utf-8")
    images = []
    profile = embedded_profile(conf["color_space"])
    for frame_number in range(config["burst_n"]):
        noisy = scene+rng.normal(0, conf["noise_sd"], scene.shape)
        # Tone and saturation are camera-side processing; their true scene remains above.
        processed = np.power(np.clip(noisy*conf["exposure"],0,1), conf["tone_power"])
        gray = processed.mean(axis=-1,keepdims=True)
        processed = gray+conf["saturation_gain"]*(processed-gray)
        encoded = colour.models.eotf_inverse_sRGB(np.clip(processed,0,1))
        pixels = np.rint(encoded*255).clip(0,255).astype(np.uint8)
        if conf["artifact_fraction"] > 0:
            for record in records:
                x,y = well_center(record["well"], fixture)
                central_radius = well_conf["well_diameter"]*config["plate"]["well_roi_diameter_frac"]/2
                # A connected highlight/bubble, rather than scattered sub-pixel defects.
                artifact_radius = central_radius*np.sqrt(conf["artifact_fraction"])
                artifact = (xx-x)**2+(yy-y)**2 <= artifact_radius**2
                pixels[artifact] = conf["artifact_encoded_rgb"]
        marker_size = fixture["aruco"]["marker_size"]
        aruco_dict = dictionary(fixture["aruco"])
        for marker_id, (x,y) in zip(fixture["aruco"]["ids"], fixture["aruco"]["centers"]):
            marker = cv2.aruco.generateImageMarker(aruco_dict, marker_id, marker_size)
            x0,y0 = x-marker_size//2,y-marker_size//2
            pixels[y0:y0+marker_size,x0:x0+marker_size] = marker[:,:,None]
        image = Image.fromarray(pixels)
        if format == "heif":
            import pillow_heif
            path = output / f"20261013_S00_F001_{frame_number+1}.heic"
            pillow_heif.from_pillow(image).save(path, quality=conf["jpeg_quality"], icc_profile=profile)
        elif format == "jpeg":
            path = output / f"20261013_S00_F001_{frame_number+1}.jpg"
            image.save(path, quality=conf["jpeg_quality"], subsampling=0, icc_profile=profile)
        else:
            raise InputError("합성 입력 포맷은 jpeg 또는 heif여야 합니다.")
        images.append(path)
    return SyntheticDataset(tuple(images), output/"photometry.yaml",output/"fixture.yaml",
                            output/"layout.csv",output/"blanks.csv",output/"truth.csv")
