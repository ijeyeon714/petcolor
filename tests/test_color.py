"""Numerical invariants that guard linear-space and color-calibration errors."""

import numpy as np
import pytest
from PIL import Image, ImageCms

from colorimetry.colormodel import fit_m1, white_xyz, xyz_to_uv
from colorimetry.config import InputError
from colorimetry.image_io import decode_image
from colorimetry.linearize import apply_tone, fit_tone, inverse_eotf, saturation_mask
from colorimetry.plate import estimate_pixels
from colorimetry.synth import camera_matrix, embedded_profile


def test_exact_linear_matrix_and_neutral_constraint():
    rng = np.random.default_rng(5)
    rgb = rng.uniform(0.05,0.8,(24,3))
    matrix = camera_matrix("sRGB")
    result = fit_m1(rgb,rgb@matrix,np.ones(24))
    np.testing.assert_allclose(result.matrix, matrix, atol=1e-12)
    np.testing.assert_allclose(np.ones(3)@result.matrix, white_xyz(), atol=1e-12)
    assert result.cv_de00.max() < 1e-9


def test_zero_distortion_tone_and_shared_eotf(config):
    y = np.array(config["synth"]["neutral_y"])
    model = fit_tone(np.repeat(y[:,None],3,axis=1),y)
    pixels = np.array([[0.15,0.34,0.5],[0.28,0.45,0.65]])
    np.testing.assert_allclose(apply_tone(pixels,model),pixels,atol=1e-12)
    encoded = np.array([[30,90,150]],np.uint8)
    np.testing.assert_array_equal(inverse_eotf(encoded,"sRGB"),inverse_eotf(encoded,"Display P3"))
    assert model.residual < 1e-12


def test_tone_invalid_order_and_clipping(config):
    y = np.array(config["synth"]["neutral_y"])
    rgb = np.repeat(y[:,None],3,axis=1)
    rgb[1] = rgb[0]
    with pytest.raises(InputError):
        fit_tone(rgb,y)
    pixels = np.array([[5,100,100],[100,250,100],[100,100,100]],np.uint8)
    np.testing.assert_array_equal(saturation_mask(pixels, config["linearize"]),[True,True,False])


def test_robust_estimate_rejects_artifacts(config):
    rng = np.random.default_rng(1)
    truth = np.array([0.3,0.4,0.5])
    pixels = truth+rng.normal(0,0.001,(1000,3))
    pixels[:50] = 0.95
    pixels[50:70] = [0.8,0.2,0.1]
    result, _, bad = estimate_pixels(pixels,np.zeros(1000,bool),config["roi"])
    np.testing.assert_allclose(result,truth,atol=0.0002)
    assert bad[:70].all()
    assert bad.mean() >= 0.07


def test_uv_after_average_is_distinct_from_average_uv():
    xyz = np.array([[0.1,0.2,0.3],[0.6,0.8,0.1]])
    assert not np.allclose(xyz_to_uv(xyz.mean(axis=0)), xyz_to_uv(xyz).mean(axis=0))
    with pytest.raises(InputError):
        xyz_to_uv(np.zeros(3))


@pytest.mark.parametrize("space",["sRGB","Display P3"])
def test_embedded_profile_decode(tmp_path,space):
    path = tmp_path / "profile.jpg"
    Image.new("RGB",(100,100),(100,120,140)).save(path,icc_profile=embedded_profile(space))
    frame = decode_image(path)
    assert frame.color_space == space
    assert not frame.flags


def test_missing_and_unsupported_icc(tmp_path):
    path = tmp_path / "profile.jpg"
    Image.new("RGB",(50,50),(100,120,140)).save(path)
    assert "ASSUMED_SRGB" in decode_image(path).flags
    Image.new("RGB",(50,50),(100,120,140)).save(path,icc_profile=b"invalid")
    with pytest.raises(InputError):
        decode_image(path)
    lab = ImageCms.ImageCmsProfile(ImageCms.createProfile("LAB")).tobytes()
    Image.new("RGB",(50,50),(100,120,140)).save(path,icc_profile=lab)
    with pytest.raises(InputError):
        decode_image(path)
