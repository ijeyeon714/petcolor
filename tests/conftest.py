"""Shared reproducible milestone-zero fixtures."""

from copy import deepcopy
from pathlib import Path

import pytest

from colorimetry.config import load_settings
from colorimetry.synth import generate

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return deepcopy(load_settings(ROOT / "config/photometry.yaml").values)


@pytest.fixture
def fixture():
    return deepcopy(load_settings(ROOT / "config/fixture.yaml").values)


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    return generate(tmp_path_factory.mktemp("plate"), load_settings(ROOT/"config/photometry.yaml"),
                    load_settings(ROOT/"config/fixture.yaml").values)
