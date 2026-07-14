"""Telemetry publisher: streams a flight over UDP like a real radio link.

Generates a normal flight once, then streams it row-by-row over UDP at the
configured rate, looping indefinitely.  Each tick it polls the control file to
decide which attack (if any) is active and applies it live via
:class:`~aegis_uav.sim.live_attacks.StreamAttacker`.

Monotonic ``seq`` and ``timestamp`` are assigned here (not taken from the
looped flight) so they never reset at the loop boundary — the detector's
sequence/timestamp consistency features stay clean until an attack breaks them.

Run:
    python -m aegis_uav.sim.publisher                 # stream, no attack
    python -m aegis_uav.sim.publisher --attack gps_spoof
Then toggle live from another terminal:
    python -m aegis_uav.sim.control gps_spoof | flood | replay | clear
"""

from __future__ import annotations

import argparse
import json
import socket
import time
from itertools import cycle

from loguru import logger

from aegis_uav.data.features import REPO_ROOT, load_config
from aegis_uav.sim.control import normalize_attack, read_control, write_control
from aegis_uav.sim.live_attacks import StreamAttacker
from aegis_uav.sim.telemetry_generator import generate_telemetry


def build_flight(cfg: dict) -> list[dict]:
    """Generate one normal flight as a list of per-sample dicts."""
    df = generate_telemetry(rate_hz=cfg["telemetry"]["rate_hz"], seed=cfg["seed"])
    return df.to_dict("records")


def main() -> None:
    parser = argparse.ArgumentParser(description="AEGIS-UAV telemetry publisher")
    parser.add_argument(
        "--attack", default=None,
        help="attack active at startup (gps_spoof|flood|replay|clear)",
    )
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument(
        "--no-loop", action="store_true", help="stop after one pass instead of looping"
    )
    args = parser.parse_args()

    cfg = load_config()
    host = args.host or cfg["telemetry"]["udp_host"]
    port = args.port or cfg["telemetry"]["udp_port"]
    rate_hz = cfg["telemetry"]["rate_hz"]
    dt = 1.0 / rate_hz
    stream_cfg = cfg["stream"]
    control_path = REPO_ROOT / cfg["paths"]["publisher_control"]

    # Seed the control file so startup state is well-defined.
    write_control(control_path, normalize_attack(args.attack))

    attacker = StreamAttacker(
        rate_hz=rate_hz,
        seed=cfg["seed"],
        spoof_drift_up_m=stream_cfg["spoof_drift_up_m"],
        spoof_drift_down_m=stream_cfg["spoof_drift_down_m"],
        spoof_max_offset_m=stream_cfg["spoof_max_offset_m"],
        flood_rate_multiplier=stream_cfg["flood_rate_multiplier"],
        replay_buffer_s=stream_cfg["replay_buffer_s"],
    )

    flight = build_flight(cfg)
    rows = cycle(flight) if not args.no_loop else iter(flight)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    logger.info(
        f"publisher streaming to {host}:{port} at {rate_hz} Hz "
        f"({len(flight)} samples/flight, loop={not args.no_loop})"
    )

    mono_seq = 0
    mono_t = 0.0
    next_tick = time.perf_counter()
    last_control: str | None = "__init__"
    try:
        for row in rows:
            # Poll the live attack toggle.
            active = read_control(control_path)
            if active != last_control:
                attacker.set_attack(active)
                logger.info(f"attack → {active or 'clear'}")
                last_control = active

            mono_seq += 1
            mono_t += dt
            sample = dict(row)
            sample["seq"] = mono_seq
            sample["timestamp"] = round(mono_t, 4)

            corrupted, meta = attacker.apply(sample)
            packet = {**corrupted, **meta, "send_time": time.time()}
            sock.sendto(json.dumps(packet).encode(), (host, port))

            next_tick += dt
            time.sleep(max(0.0, next_tick - time.perf_counter()))
    except KeyboardInterrupt:
        logger.info("publisher stopped")
    finally:
        sock.close()


if __name__ == "__main__":
    main()
