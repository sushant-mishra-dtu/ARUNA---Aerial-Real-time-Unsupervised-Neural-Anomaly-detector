"""Deterministic scripted demo — the hands-free fallback for a live pitch.

Launches the detector and publisher as subprocesses, then drives a fixed, timed
attack scenario (NOMINAL -> GPS spoof -> clear -> packet flood -> clear -> replay
-> clear) so the whole demo runs without a single button click.  Everything is
seeded from the config, so the run is byte-identical every time and depends on
nothing but localhost — no projector, Wi-Fi, or hand-eye timing to go wrong.

Open the dashboard alongside it (``scripts/run_dashboard.ps1``) to watch, or just
watch the detector console.

Run:
    python -m aegis_uav.demo                 # one pass through the scenario
    python -m aegis_uav.demo --loop          # repeat until Ctrl+C
    python -m aegis_uav.demo --dwell 0.5     # speed up dwell times (testing)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from loguru import logger

from aegis_uav.data.features import REPO_ROOT, load_config
from aegis_uav.sim.control import write_control

# (attack id | None, dwell seconds, narration cue for the presenter)
SCHEDULE: list[tuple[str | None, float, str]] = [
    (None, 8, "NOMINAL — clean waypoint flight, all channels within the trained envelope"),
    ("gps_spoof", 12, "GPS SPOOF — reported path peels off true path; alarm -> GPS channel ~0.1 s"),
    (None, 6, "CLEAR — score falls, banner back to green (no false-alarm lock-up)"),
    ("packet_flood", 12, "PACKET FLOOD — msg-rate spikes; alarm -> LINK channel (new fingerprint)"),
    (None, 6, "CLEAR — recovers"),
    ("replay", 10, "REPLAY — frozen/looped telemetry; alarm fires on the stale stream"),
    (None, 5, "CLEAR — scenario complete"),
]


def _spawn(module: str, log_path: Path) -> subprocess.Popen:
    """Launch a pipeline module as a subprocess, logging to *log_path*."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log_path, "w")
    return subprocess.Popen(
        [sys.executable, "-m", module],
        stdout=fh,
        stderr=subprocess.STDOUT,
        cwd=str(REPO_ROOT),
    )


def run_scenario(control: Path, *, dwell: float) -> None:
    """Drive one pass of the scripted attack schedule."""
    for attack, secs, narration in SCHEDULE:
        write_control(control, attack)
        tag = attack or "clear"
        logger.info(f"[{tag:>12}] {narration}")
        time.sleep(secs * dwell)


def main() -> None:
    parser = argparse.ArgumentParser(description="AEGIS-UAV deterministic demo")
    parser.add_argument("--loop", action="store_true", help="repeat the scenario until Ctrl+C")
    parser.add_argument("--dwell", type=float, default=1.0, help="dwell-time multiplier")
    parser.add_argument("--no-spawn", action="store_true",
                        help="assume detector/publisher already running; just drive schedule")
    args = parser.parse_args()

    cfg = load_config()
    control = REPO_ROOT / cfg["paths"]["publisher_control"]
    write_control(control, None)

    detector = publisher = None
    try:
        if not args.no_spawn:
            logger.info("starting detector…")
            det_log = REPO_ROOT / "artifacts" / "demo_detector.log"
            pub_log = REPO_ROOT / "artifacts" / "demo_publisher.log"
            detector = _spawn("aegis_uav.detect", det_log)
            time.sleep(2.0)  # let the detector bind the UDP port before the publisher streams
            logger.info("starting publisher…")
            publisher = _spawn("aegis_uav.sim.publisher", pub_log)
            time.sleep(3.5)  # warm up past the window_size+1 sample warmup
            logger.info("pipeline up — open dashboard: scripts/run_dashboard.ps1")

        logger.info("=== scripted demo starting ===")
        run_scenario(control, dwell=args.dwell)
        while args.loop:
            logger.info("=== looping scenario (Ctrl+C to stop) ===")
            run_scenario(control, dwell=args.dwell)
        logger.info("=== demo complete ===")
    except KeyboardInterrupt:
        logger.info("demo interrupted")
    finally:
        write_control(control, None)
        for proc in (publisher, detector):
            if proc is not None:
                proc.terminate()
        logger.info("stopped detector + publisher")


if __name__ == "__main__":
    main()
