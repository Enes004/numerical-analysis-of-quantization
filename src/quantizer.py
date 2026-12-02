"""Simetrik per-tensor nicemleme (quantization) ve FP64 hata metrikleri."""

from __future__ import annotations

import math

import numpy as np


def _validate_bits(bits: int) -> int:
    # Bu projede yalnızca 4-bit ve 8-bit simetrik temsili inceliyoruz.
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits!r}")
    return bits


def _validate_scale(scale: float) -> float:
    # Bölme hatası veya anlamsız ölçek olmasın diye scale pozitif ve sonlu olmalı.
    s = float(scale)
    if not math.isfinite(s) or s <= 0.0:
        raise ValueError(f"scale must be finite and > 0, got {scale!r}")
    return s


def _to_fp64_array(values: np.ndarray) -> np.ndarray:
    # Ağırlıklar FP32 kaynaklı olsa da yuvarlama birikmesin diye FP64'te hesaplıyoruz.
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("weights array must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("weights array must contain only finite values")
    return arr


def max_int_code(bits: int) -> int:
    # Sıfırın etrafı simetrik kalsın diye Q = 2^(b-1) - 1 alıyoruz (4-bit: 7, 8-bit: 127).
    b = _validate_bits(bits)
    return (1 << (b - 1)) - 1


def quantize(weights: np.ndarray, bits: int, scale: float) -> np.ndarray:
    # q = clip(rint(w / s), -Q, Q). np.rint tam yarım değerleri çift tam sayıya yuvarlar.
    # 4-bit kodları da simülasyon amaçlı int8 dizisinde tutuyoruz, gerçek 4-bit paketleme değil.
    w = _to_fp64_array(weights)
    q_max = max_int_code(bits)
    s = _validate_scale(scale)

    raw_codes = np.rint(w / s)
    clipped = np.clip(raw_codes, -q_max, q_max)
    return clipped.astype(np.int8)


def reconstruct(codes: np.ndarray, scale: float) -> np.ndarray:
    # Tam sayı kodları scale ile geri çarparak yaklaşık ağırlıkları elde ediyoruz (w_hat = s * q).
    s = _validate_scale(scale)
    q = np.asarray(codes, dtype=np.float64)
    if q.size == 0:
        raise ValueError("codes array must not be empty")
    if not np.all(np.isfinite(q)):
        raise ValueError("codes array must contain only finite values")
    return q * s


def maxabs_scale(weights: np.ndarray, bits: int, default_scale: float = 1.0) -> float:
    # En büyük ağırlığı tam Q sınırına oturtan standart başlangıç ölçeği: s0 = max(|w|) / Q.
    # Tüm ağırlıklar sıfırsa sıfıra bölme hatası olmasın diye pozitif varsayılan ölçek dönüyoruz.
    w = _to_fp64_array(weights)
    q_max = max_int_code(bits)
    _validate_scale(default_scale)

    max_abs = float(np.max(np.abs(w)))
    if max_abs == 0.0:
        return float(default_scale)
    return max_abs / q_max


def clipped_code_rate(weights: np.ndarray, bits: int, scale: float) -> float:
    # Kırpma (clip) öncesi yuvarlanmış tam sayı kodların [-Q, Q] dışına taşma oranı.
    w = _to_fp64_array(weights)
    q_max = max_int_code(bits)
    s = _validate_scale(scale)

    raw_codes = np.rint(w / s)
    return float(np.mean(np.abs(raw_codes) > q_max))


def error_metrics(
    weights: np.ndarray,
    reconstructed: np.ndarray,
    bits: int | None = None,
    scale: float | None = None,
) -> dict[str, float]:
    # İşaretli hata e = w_hat - w üzerinden MSE, MAE, RMSE, göreli L2 ve SQNR hesaplıyoruz.
    w = _to_fp64_array(weights)
    w_hat = _to_fp64_array(reconstructed)
    if w.shape != w_hat.shape:
        raise ValueError(f"shape mismatch: weights {w.shape} vs reconstructed {w_hat.shape}")

    err = w_hat - w
    mse = float(np.mean(err ** 2))
    mae = float(np.mean(np.abs(err)))
    rmse = float(math.sqrt(mse))
    max_abs_error = float(np.max(np.abs(err)))

    signal_energy = float(np.sum(w ** 2))
    error_energy = float(np.sum(err ** 2))

    # Tümü sıfır tensörde sinyal enerjisi 0 olduğundan oransal metrikler tanımsız (NaN).
    # Hata sıfırsa SQNR teorik olarak sonsuz (+inf) olur.
    if signal_energy == 0.0:
        relative_l2 = float("nan")
        sqnr_db = float("nan")
    else:
        relative_l2 = float(math.sqrt(error_energy) / math.sqrt(signal_energy))
        sqnr_db = float("inf") if error_energy == 0.0 else float(10.0 * math.log10(signal_energy / error_energy))

    metrics: dict[str, float] = {
        "mse": mse,
        "mae": mae,
        "rmse": rmse,
        "max_abs_error": max_abs_error,
        "relative_L2": relative_l2,
        "sqnr_db": sqnr_db,
    }

    if bits is not None and scale is not None:
        metrics["clipped_code_rate"] = clipped_code_rate(w, bits, scale)

    return metrics


def objective(weights: np.ndarray, bits: int, scale: float) -> float:
    # Optimizasyonda küçültmek istediğimiz amaç fonksiyonu: J(s) = mean((s*q - w)^2).
    w = _to_fp64_array(weights)
    codes = quantize(w, bits, scale)
    w_hat = reconstruct(codes, scale)
    return float(np.mean((w_hat - w) ** 2))
