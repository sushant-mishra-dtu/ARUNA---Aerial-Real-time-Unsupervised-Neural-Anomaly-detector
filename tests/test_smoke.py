"""Phase 0 smoke tests: package imports and config loads."""

from pathlib import Path

import yaml

import aegis_uav

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def test_package_imports():
    assert aegis_uav.__version__


def test_config_loads():
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    assert cfg["telemetry"]["udp_port"] == 14550
    assert cfg["features"]["window_size"] == 30
    assert len(cfg["features"]["columns"]) == 15
