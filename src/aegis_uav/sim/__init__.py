"""Telemetry simulation: generator, attacks, UDP publisher, SITL bridge."""

from aegis_uav.sim.attacks import (
    inject_all_attacks,
    inject_gps_spoofing,
    inject_packet_flood,
    inject_replay,
)
from aegis_uav.sim.control import normalize_attack, read_control, write_control
from aegis_uav.sim.live_attacks import StreamAttacker
from aegis_uav.sim.telemetry_generator import generate_datasets, generate_telemetry

__all__ = [
    "generate_telemetry",
    "generate_datasets",
    "inject_gps_spoofing",
    "inject_packet_flood",
    "inject_replay",
    "inject_all_attacks",
    "StreamAttacker",
    "normalize_attack",
    "read_control",
    "write_control",
]
