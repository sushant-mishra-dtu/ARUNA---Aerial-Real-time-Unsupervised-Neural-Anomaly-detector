"""Feature extraction, scaling, and dataset utilities."""

from aegis_uav.data.dataset import TelemetryWindows
from aegis_uav.data.features import add_derived_features, make_windows, prepare_windows
from aegis_uav.data.scaler import fit_scaler, load_scaler, save_scaler, transform_windows

__all__ = [
    "add_derived_features",
    "make_windows",
    "prepare_windows",
    "fit_scaler",
    "transform_windows",
    "save_scaler",
    "load_scaler",
    "TelemetryWindows",
]
