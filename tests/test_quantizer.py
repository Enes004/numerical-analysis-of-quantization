"""src/quantizer.py için temel matematik ve uç durum birim testleri."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.quantizer import (
    clipped_code_rate,
    error_metrics,
    maxabs_scale,
    objective,
    quantize,
    reconstruct,
)


def test_known_hand_calculated_example() -> None:
    # Plandaki elle hesaplanan örneği doğruluyoruz: 0.03782 / 0.01 -> q=4, w_hat=0.04.
    w = np.array([0.03782], dtype=np.float32)
    q = quantize(w, bits=4, scale=0.01)
    w_hat = reconstruct(q, scale=0.01)
    metrics = error_metrics(w, w_hat, bits=4, scale=0.01)

    assert q.dtype == np.int8
    assert q.tolist() == [4]
    assert math.isclose(w_hat[0], 0.04, rel_tol=1e-12)
    assert math.isclose(metrics["mae"], 0.00218, abs_tol=1e-7)
    assert metrics["clipped_code_rate"] == 0.0


def test_real_five_weight_guide_example() -> None:
    # Uygulama rehberindeki ilk 5 gerçek seed0 ağırlığıyla ortak sonuç çıktığını kontrol ediyoruz.
    w = np.array([-2.2324495, -0.41129425, 2.572878, -5.7669353, -0.51165956], dtype=np.float64)
    s0 = maxabs_scale(w, bits=4)
    q = quantize(w, bits=4, scale=s0)
    mse = objective(w, bits=4, scale=s0)

    assert math.isclose(s0, 0.8238479, rel_tol=1e-6)
    assert q.tolist() == [-3, 0, 3, -7, -1]
    assert math.isclose(mse, 0.066812, abs_tol=1e-5)


def test_exact_grid_values_zero_error() -> None:
    # Tam scale katı olan sayılar hatasız geri kurulmalı ve SQNR +sonsuz dönmeli.
    s = 0.05
    w = np.array([-7, -3, 0, 2, 7], dtype=np.float64) * s
    q = quantize(w, bits=4, scale=s)
    w_hat = reconstruct(q, scale=s)
    metrics = error_metrics(w, w_hat, bits=4, scale=s)

    assert q.tolist() == [-7, -3, 0, 2, 7]
    assert metrics["mse"] == 0.0
    assert metrics["mae"] == 0.0
    assert metrics["rmse"] == 0.0
    assert metrics["relative_L2"] == 0.0
    assert math.isinf(metrics["sqnr_db"]) and metrics["sqnr_db"] > 0
    assert metrics["clipped_code_rate"] == 0.0


def test_ties_to_even_rounding() -> None:
    # np.rint tam yarım (.5) değerleri en yakın çift tam sayıya yuvarlar.
    w = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], dtype=np.float64)
    q = quantize(w, bits=4, scale=1.0)
    assert q.tolist() == [-2, -2, 0, 0, 2, 2]


def test_clipping_and_bit_ranges() -> None:
    # 4-bit [-7, 7] ve 8-bit [-127, 127] dışına taşan değerler sınıra kırpılmalı.
    w = np.array([-200.0, -10.0, 0.0, 10.0, 200.0], dtype=np.float64)

    q4 = quantize(w, bits=4, scale=1.0)
    assert q4.tolist() == [-7, -7, 0, 7, 7]
    assert math.isclose(clipped_code_rate(w, bits=4, scale=1.0), 4 / 5)

    q8 = quantize(w, bits=8, scale=1.0)
    assert q8.tolist() == [-127, -10, 0, 10, 127]
    assert math.isclose(clipped_code_rate(w, bits=8, scale=1.0), 2 / 5)


def test_no_clipping_error_bound() -> None:
    # Kırpma olmadığında her örneğin yuvarlama hatası |e| <= s/2 sınırında kalmalı.
    rng = np.random.default_rng(0)
    s = 0.01
    w = rng.uniform(-6.5 * s, 6.5 * s, size=10_000)

    for bits in (4, 8):
        q = quantize(w, bits=bits, scale=s)
        w_hat = reconstruct(q, scale=s)
        max_err = float(np.max(np.abs(w_hat - w)))
        assert max_err <= s / 2 + 1e-15
        assert clipped_code_rate(w, bits=bits, scale=s) == 0.0


def test_all_zero_tensor_special_case() -> None:
    # Tümü sıfır tensörde pozitif varsayılan scale dönmeli, oransal metrikler NaN olmalı.
    w = np.zeros((4, 4), dtype=np.float32)
    s0 = maxabs_scale(w, bits=4)
    q = quantize(w, bits=4, scale=s0)
    w_hat = reconstruct(q, scale=s0)
    metrics = error_metrics(w, w_hat, bits=4, scale=s0)

    assert s0 > 0.0
    assert np.all(q == 0)
    assert metrics["mse"] == 0.0
    assert metrics["mae"] == 0.0
    assert metrics["rmse"] == 0.0
    assert math.isnan(metrics["relative_L2"])
    assert math.isnan(metrics["sqnr_db"])
    assert metrics["clipped_code_rate"] == 0.0


def test_negative_only_weights_and_shape_preservation() -> None:
    # Yalnızca negatif ağırlıklarda ve çok boyutlu tensörde şekil korunmalı, MSE aynı kalmalı.
    w = np.array([[-0.5, -1.2], [-3.4, -0.1]], dtype=np.float32)
    s0 = maxabs_scale(w, bits=8)
    q = quantize(w, bits=8, scale=s0)
    w_hat = reconstruct(q, scale=s0)

    assert q.shape == w.shape
    assert w_hat.shape == w.shape
    assert np.all(q <= 0)
    assert math.isclose(objective(w, 8, s0), objective(w.ravel(), 8, s0), rel_tol=1e-12)


@pytest.mark.parametrize("bad_scale", [0.0, -0.01, float("nan"), float("inf"), float("-inf")])
def test_invalid_scale_raises(bad_scale: float) -> None:
    # Sıfır, negatif veya sonlu olmayan scale değerleri hata fırlatmalı.
    w = np.array([0.1, -0.2], dtype=np.float64)
    with pytest.raises(ValueError):
        quantize(w, bits=4, scale=bad_scale)
    with pytest.raises(ValueError):
        reconstruct(np.array([1, -2], dtype=np.int8), scale=bad_scale)


@pytest.mark.parametrize("bad_bits", [0, 1, 2, 3, 16, True])
def test_invalid_bits_raises(bad_bits: object) -> None:
    # 4 ve 8 dışındaki bit genişlikleri kabul edilmemeli.
    w = np.array([0.1, -0.2], dtype=np.float64)
    with pytest.raises(ValueError):
        quantize(w, bits=bad_bits, scale=0.01)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        maxabs_scale(w, bits=bad_bits)  # type: ignore[arg-type]
