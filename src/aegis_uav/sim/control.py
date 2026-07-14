"""Live attack-toggle control channel.

The publisher polls a tiny JSON control file each tick to decide which attack
(if any) is currently active.  Decoupling the toggle into a file means the
same mechanism works for the terminal demo (this module's CLI) and the
Phase 4 dashboard (button writes the file) without either knowing about the
other.

Attack names are normalized so ``gps``, ``spoof``, ``gps_spoof`` all map to
the same canonical value.

CLI:
    python -m aegis_uav.sim.control gps_spoof
    python -m aegis_uav.sim.control flood
    python -m aegis_uav.sim.control replay
    python -m aegis_uav.sim.control clear
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

# Canonical attack identifiers used across the pipeline.
GPS_SPOOF = "gps_spoof"
PACKET_FLOOD = "packet_flood"
REPLAY = "replay"
ATTACKS = (GPS_SPOOF, PACKET_FLOOD, REPLAY)

_ALIASES = {
    "gps": GPS_SPOOF,
    "spoof": GPS_SPOOF,
    "gps_spoof": GPS_SPOOF,
    "gpsspoof": GPS_SPOOF,
    "flood": PACKET_FLOOD,
    "inject": PACKET_FLOOD,
    "injection": PACKET_FLOOD,
    "packet": PACKET_FLOOD,
    "packet_flood": PACKET_FLOOD,
    "replay": REPLAY,
    "none": None,
    "clear": None,
    "off": None,
    "normal": None,
}


def normalize_attack(name: str | None) -> str | None:
    """Map a user/dashboard string to a canonical attack id or None."""
    if name is None:
        return None
    key = name.strip().lower().replace("-", "_")
    if key in _ALIASES:
        return _ALIASES[key]
    if key in ATTACKS:
        return key
    raise ValueError(f"Unknown attack '{name}' (expected one of {ATTACKS} / clear)")


def write_control(path: Path, attack: str | None) -> None:
    """Atomically write the active attack to the control file.

    Retries ``os.replace`` on Windows sharing violations (the publisher polls
    this file while a button/CLI writes it — the same transient PermissionError
    the detector's state writer handles).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"attack": normalize_attack(attack)})
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(payload)
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 4:
                    raise  # a control command must land — surface the failure
                time.sleep(0.02)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def read_control(path: Path) -> str | None:
    """Return the active attack from the control file, or None.

    Tolerant of a missing file or a transient partial read (returns None).
    """
    try:
        with open(path) as fh:
            return normalize_attack(json.load(fh).get("attack"))
    except (FileNotFoundError, json.JSONDecodeError, ValueError):
        return None


def _main() -> None:
    import sys

    from aegis_uav.data.features import REPO_ROOT, load_config

    cfg = load_config()
    path = REPO_ROOT / cfg["paths"]["publisher_control"]
    arg = sys.argv[1] if len(sys.argv) > 1 else "clear"
    attack = normalize_attack(arg)
    write_control(path, attack)
    print(f"control set: attack = {attack or 'clear'}  ({path})")


if __name__ == "__main__":
    _main()
