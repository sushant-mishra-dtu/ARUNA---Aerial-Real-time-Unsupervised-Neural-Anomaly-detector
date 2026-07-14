"""Tests for the edge-footprint quantization helpers."""

from __future__ import annotations

import torch

from aegis_uav.models.lstm_ae import LSTMAutoencoder
from aegis_uav.quantize import _bench, _state_dict_bytes

try:
    from torch.ao.quantization import quantize_dynamic
except ImportError:  # pragma: no cover
    from torch.quantization import quantize_dynamic


def _model() -> LSTMAutoencoder:
    torch.manual_seed(0)
    m = LSTMAutoencoder(n_features=19, hidden_dim=64, latent_dim=16)
    m.eval()
    return m


def test_int8_quantization_shrinks_model():
    model = _model()
    f32 = _state_dict_bytes(model)
    quant = quantize_dynamic(model, {torch.nn.LSTM, torch.nn.Linear}, dtype=torch.qint8)
    int8 = _state_dict_bytes(quant)
    assert int8 < f32, "int8 quantization should reduce serialized size"


def test_quantized_model_preserves_output_shape():
    model = _model()
    quant = quantize_dynamic(model, {torch.nn.LSTM, torch.nn.Linear}, dtype=torch.qint8)
    x = torch.randn(1, 30, 19)
    with torch.no_grad():
        out = quant(x)
    assert out.shape == x.shape


def test_bench_returns_percentiles():
    stats = _bench(lambda a: a + 1, torch.zeros(4), warmup=2, n=10)
    assert set(stats) == {"mean", "p50", "p95"}
    assert all(v >= 0 for v in stats.values())
