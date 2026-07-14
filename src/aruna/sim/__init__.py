"""Telemetry simulation: generator, attacks, UDP publisher, SITL bridge."""

from aruna.sim.attacks import (
    inject_all_attacks,
    inject_gps_spoofing,
    inject_packet_flood,
    inject_replay,
)
from aruna.sim.control import normalize_attack, read_control, write_control
from aruna.sim.live_attacks import StreamAttacker
from aruna.sim.telemetry_generator import generate_datasets, generate_telemetry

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
