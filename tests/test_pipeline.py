"""End-to-end truth, geometry failure, input guards and CLI artifacts."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest
from typer.testing import CliRunner
import yaml

from colorimetry.cli import app
from colorimetry.config import InputError, Settings, load_reference, load_settings
from colorimetry.geometry import register
from colorimetry.image_io import decode_image
from colorimetry.pipeline import analyze, load_layout
from colorimetry.selection import summarize
from colorimetry.synth import generate


def test_jpeg_pipeline_truth_and_rank(dataset,tmp_path):
    settings, fixture = load_settings(dataset.config),load_settings(dataset.fixture).values
    layout = load_layout(dataset.layout,fixture)
    result = analyze(list(dataset.images),layout,settings,fixture,tmp_path)
    assert not result.wells.qc_status.eq("reject").any(), result.frames.to_string()
    truth = pd.read_csv(dataset.truth).set_index("well")
    actual = result.wells.set_index("well")
    np.testing.assert_allclose(actual[["X","Y","Z"]],truth.loc[actual.index,["X","Y","Z"]],
                               atol=settings.values["synth"]["quantization_xyz_tolerance"])
    summary = summarize(result.wells,None,settings.values["selection"])
    assert list(summary.composition) == ["A","B","C"]
    assert summary.reverse_fraction.max() < 0.01
    assert len(list(tmp_path.glob("*overlay.png"))) == len(dataset.images)
    assert result.wells.config_hash.eq(settings.sha256).all()


def test_geometry_failure_retains_rejected_rows(dataset,tmp_path):
    fixture, settings = load_settings(dataset.fixture).values,load_settings(dataset.config)
    path = tmp_path/"missing_markers.jpg"
    Image.new("RGB",(1200,900),(130,140,150)).save(path)
    result = analyze([path],load_layout(dataset.layout,fixture),settings,fixture,tmp_path/"result")
    assert len(result.wells) == 72
    assert result.wells.qc_status.eq("reject").all()
    assert result.wells.X.isna().all()
    assert list((tmp_path/"result").glob("*overlay.png"))
    with Image.open(next((tmp_path/"result").glob("*overlay.png"))) as image:
        assert image.info["config_hash"] == settings.sha256
        assert image.info["qc_reason"]
    with pytest.raises(InputError):
        register(np.full((900,1200,3),130,np.uint8),fixture)


def test_reference_guard_and_empty_template(dataset,tmp_path):
    missing = tmp_path/"reference.csv"
    with pytest.raises(InputError,match="TODO"):
        load_reference(missing,False,24)
    assert missing.exists()
    with pytest.raises(InputError,match="TODO"):
        load_reference(missing,False,24)
    with pytest.raises(InputError,match="합성 기준값"):
        load_reference(dataset.config.parent/"reference.csv",False,24)
    table = pd.read_csv(dataset.config.parent/"reference.csv")
    table["source"] = ""
    table.to_csv(missing,index=False)
    with pytest.raises(InputError):
        load_reference(missing,True,24)


def test_validation_guard_and_layout_errors(dataset,tmp_path):
    settings = load_settings(dataset.config)
    fixture = load_settings(dataset.fixture).values
    config = deepcopy(settings.values)
    config["input"]["dataset"] = "validation"
    with pytest.raises(InputError,match="Validation"):
        analyze(list(dataset.images),load_layout(dataset.layout,fixture),
                Settings(config,settings.path,settings.sha256),fixture,tmp_path)
    duplicated = pd.read_csv(dataset.layout).iloc[:2].copy()
    duplicated.loc[1,"well"] = duplicated.loc[0,"well"]
    path = tmp_path/"duplicate.csv"
    duplicated.to_csv(path,index=False)
    with pytest.raises(InputError,match="중복"):
        load_layout(path,fixture)


def test_one_clipped_well_rejects_entire_burst(dataset,tmp_path):
    settings = load_settings(dataset.config)
    fixture = load_settings(dataset.fixture).values
    path = tmp_path/"clipped.jpg"
    with Image.open(dataset.images[0]) as image:
        pixels = np.array(image)
        # A1 center from this fixture: contaminate the central ROI with white clipping.
        x,y = fixture["plate"]["origin_center"]
        pixels[y-4:y+4,x-4:x+4] = 255
        Image.fromarray(pixels).save(path,quality=100,subsampling=0,icc_profile=image.info["icc_profile"])
    result = analyze([path,*dataset.images[1:]],load_layout(dataset.layout,fixture),settings,fixture,tmp_path/"out")
    assert result.wells.qc_status.eq("reject").all()
    assert result.wells.X.isna().all()
    assert result.wells.qc_reason.str.contains("FRAME_ROI_SATURATION").all()


@pytest.mark.parametrize("exposure",[0.8,1.2])
def test_exposure_variation_and_artifacts(config,fixture,tmp_path,exposure):
    config["burst_n"] = 1
    config["synth"]["exposure"] = exposure
    config["synth"]["artifact_fraction"] = 0.08
    # Keep the high neutral patch inside the acquisition range at increased exposure.
    config["synth"]["neutral_y"][0] = 0.72
    config["synth"]["neutral_y"][1] = 0.58
    config["synth"]["color_rgb_max"] = 0.68
    config_path = tmp_path/"source.yaml"
    config_path.write_text(yaml.safe_dump(config),encoding="utf-8")
    dataset = generate(tmp_path/"input",load_settings(config_path),fixture)
    settings = load_settings(dataset.config)
    result = analyze(list(dataset.images),load_layout(dataset.layout,fixture),settings,fixture,tmp_path/"out")
    # Compression spreads a connected artifact. Preserve the 20% rejection threshold.
    rejected = result.observations[result.observations.qc_status.eq("reject")]
    if not rejected.empty:
        assert rejected.qc_reason.eq("MASK_FRACTION_HIGH").all()
        assert (rejected.mask_fraction > config["qc"]["mask_fraction_max"]).all()
    assert result.observations.mask_fraction.min() >= 0.07
    truth = pd.read_csv(dataset.truth).set_index("well")
    actual = result.wells[result.wells.qc_status != "reject"].set_index("well")
    assert not actual.empty
    np.testing.assert_allclose(actual[["X","Y","Z"]],truth.loc[actual.index,["X","Y","Z"]],
                               atol=config["synth"]["quantization_xyz_tolerance"])


def test_quantization_floor_prevents_false_outliers(config):
    from colorimetry.plate import estimate_pixels
    pixels = np.repeat([[0.3,0.4,0.5]],1000,axis=0)
    pixels[:300,0] += 0.004
    _,_,bad = estimate_pixels(pixels,np.zeros(1000,bool),config["roi"],np.full(3,0.004))
    assert not bad.any()


def test_unsupported_model_is_not_silently_ignored(config,tmp_path):
    config["colormodel"]["model"] = "M4"  # M3 is now supported with a 140-patch fit guard.
    path = tmp_path/"unsupported.yaml"
    path.write_text(yaml.safe_dump(config),encoding="utf-8")
    with pytest.raises(InputError,match="M1"):
        load_settings(path)


def test_cli_full_report_and_separate_blanks(dataset,tmp_path):
    args = ["composition-select","--config",str(dataset.config),"--fixture",str(dataset.fixture),
            "--layout",str(dataset.layout),"--blank-layout",str(dataset.blanks),"--output",str(tmp_path)]
    for path in dataset.images:
        args += ["--image",str(path)]
    result = CliRunner().invoke(app,args)
    assert result.exit_code == 0, result.output
    for name in ["wells.csv","frames.csv","observations.csv","compositions.csv","blank_wells.csv",
                 "report.md","provenance.json","selection_rule.json","photometry.used.yaml"]:
        assert (tmp_path/name).exists()
    table = pd.read_csv(tmp_path/"compositions.csv")
    assert table.blank_n.eq(8).all()
    assert table.length_over_noise.notna().any()
    # Repeated quantized medians can be identical: zero-noise does not mean infinite SNR.
    assert table.loc[table.length_over_noise.isna(),"blank_status"].eq("ZERO_NOISE_UNRESOLVED").all()
    assert "최종 조성은 사람이 확정" in (tmp_path/"report.md").read_text(encoding="utf-8")
    with Image.open(next(tmp_path.glob("plate_*overlay.png"))) as image:
        assert image.info["config_hash"] == load_settings(dataset.config).sha256


@pytest.mark.parametrize("space",["sRGB","Display P3"])
def test_heif_roundtrip_and_truth(config,fixture,tmp_path,space):
    config["burst_n"] = 1
    config["synth"]["color_space"] = space
    config["synth"]["noise_sd"] = 0
    config_path = tmp_path/"source.yaml"
    config_path.write_text(yaml.safe_dump(config),encoding="utf-8")
    dataset = generate(tmp_path/"input",load_settings(config_path),fixture,"heif")
    assert decode_image(dataset.images[0]).color_space == space
    settings = load_settings(dataset.config)
    result = analyze(list(dataset.images),load_layout(dataset.layout,fixture),settings,fixture,tmp_path/"output")
    assert not result.wells.qc_status.eq("reject").any(),result.frames.to_string()
    truth = pd.read_csv(dataset.truth).set_index("well")
    actual = result.wells.set_index("well")
    np.testing.assert_allclose(actual[["X","Y","Z"]],truth.loc[actual.index,["X","Y","Z"]],
                               atol=config["synth"]["quantization_xyz_tolerance"])
