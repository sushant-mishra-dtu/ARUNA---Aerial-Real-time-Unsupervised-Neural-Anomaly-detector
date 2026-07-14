"""Edge footprint: quantize the model, export to ONNX, benchmark size & latency.

This does NOT deploy to hardware — it measures the *footprint* the model would
carry to an MCU/FPGA, done honestly:

1. Dynamic int8 quantization of the LSTM/Linear layers → float32 vs int8 size.
2. ONNX export + onnxruntime inference → latency per window (ms) and throughput.
3. Compare latency against the 100 ms telemetry budget (10 Hz) to show the
   real-time headroom.

Writes ``artifacts/edge_footprint.json`` (read by the dashboard's Edge Footprint
panel) and ``artifacts/model.onnx``.

Run: ``python -m aegis_uav.quantize``
"""

from __future__ import annotations

import io
import json
import time

import numpy as np
import torch
from loguru import logger

from aegis_uav.data.features import REPO_ROOT, load_config
from aegis_uav.models.lstm_ae import load_model

try:  # torch>=2 keeps the modern path under torch.ao.quantization
    from torch.ao.quantization import quantize_dynamic
except ImportError:  # pragma: no cover
    from torch.quantization import quantize_dynamic


def _state_dict_bytes(model: torch.nn.Module) -> int:
    """Serialized size of a model's parameters, in bytes."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def _bench(fn, x, *, warmup: int = 20, n: int = 500) -> dict:
    """Time ``fn(x)`` and return mean/p50/p95 latency in ms."""
    for _ in range(warmup):
        fn(x)
    samples = np.empty(n)
    for i in range(n):
        t0 = time.perf_counter()
        fn(x)
        samples[i] = (time.perf_counter() - t0) * 1000.0
    return {
        "mean": round(float(samples.mean()), 3),
        "p50": round(float(np.percentile(samples, 50)), 3),
        "p95": round(float(np.percentile(samples, 95)), 3),
    }


def main() -> None:
    cfg = load_config()
    window_size = cfg["features"]["window_size"]
    with open(REPO_ROOT / cfg["paths"]["threshold_file"]) as f:
        info = json.load(f)
    n_features = len(info["feature_cols"])

    model = load_model(REPO_ROOT / cfg["paths"]["model"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    # --- Size: float32 vs dynamic int8 -------------------------------------
    f32_bytes = _state_dict_bytes(model)
    quant = quantize_dynamic(model, {torch.nn.LSTM, torch.nn.Linear}, dtype=torch.qint8)
    int8_bytes = _state_dict_bytes(quant)
    logger.info(
        f"size: float32={f32_bytes / 1024:.1f} KB, int8={int8_bytes / 1024:.1f} KB "
        f"({100 * (1 - int8_bytes / f32_bytes):.0f}% smaller)"
    )

    # --- ONNX export (float32) ---------------------------------------------
    onnx_path = REPO_ROOT / "artifacts" / "model.onnx"
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, window_size, n_features)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["window"],
        output_names=["reconstruction"],
        dynamic_axes={"window": {0: "batch"}, "reconstruction": {0: "batch"}},
        opset_version=17,
        dynamo=False,  # legacy TorchScript exporter — avoids the onnxscript dependency
    )
    logger.info(f"ONNX exported → {onnx_path}")

    # --- Latency: onnxruntime (float32) and torch (int8) -------------------
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x_np = dummy.numpy()
    onnx_lat = _bench(lambda x: sess.run(None, {"window": x}), x_np)

    with torch.no_grad():
        int8_lat = _bench(lambda x: quant(x), dummy)

    budget_ms = 1000.0 / cfg["telemetry"]["rate_hz"]
    throughput = round(1000.0 / onnx_lat["mean"])
    headroom = round(budget_ms / onnx_lat["mean"], 1)

    report = {
        "note": (
            "Measured on this laptop CPU. This is the model FOOTPRINT, not a hardware "
            "deployment — FPGA/MCU implementation is future work. int8 size is the "
            "on-device memory budget; ONNX latency is realistic inference cost."
        ),
        "n_params": int(n_params),
        "window_shape": [window_size, n_features],
        "float32_size_kb": round(f32_bytes / 1024, 1),
        "int8_size_kb": round(int8_bytes / 1024, 1),
        "size_reduction_pct": round(100 * (1 - int8_bytes / f32_bytes), 1),
        "onnx_latency_ms": onnx_lat,
        "int8_torch_latency_ms": int8_lat,
        "throughput_windows_per_s": throughput,
        "telemetry_budget_ms": budget_ms,
        "realtime_headroom_x": headroom,
    }
    report_path = REPO_ROOT / "artifacts" / "edge_footprint.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"edge footprint saved → {report_path}")

    print("\n=== AEGIS-UAV edge footprint (measured on laptop CPU) ===")
    print(f"  params            : {n_params:,}")
    print(f"  float32 size      : {report['float32_size_kb']} KB")
    print(f"  int8 size         : {report['int8_size_kb']} KB "
          f"({report['size_reduction_pct']}% smaller)")
    print(f"  ONNX latency      : {onnx_lat['mean']} ms/window (p95 {onnx_lat['p95']} ms)")
    print(f"  throughput        : {throughput} windows/s")
    print(f"  telemetry budget  : {budget_ms:.0f} ms/sample -> {headroom}x real-time headroom")
    print("  FPGA/MCU deploy   : future work (not running on hardware)")


if __name__ == "__main__":
    main()
