"""Signed symmetric per-tensor uniform quantization and FP64 error metrics.

Shared core module for MAT353 Experiment A (Monte Carlo & YOLO26n baseline)
and Experiment B (scale optimization).
"""

from __future__ import annotations

import math

import numpy as np


def _validate_bits(bits: int) -> int:
    """Validate bit-width (4-bit or 8-bit simulation stored in int8)."""
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits!r}")
    return bits


def _validate_scale(scale: float) -> float:
    """Validate that quantization scale s is finite and strictly positive."""
    s = float(scale)
    if not math.isfinite(s) or s <= 0.0:
        raise ValueError(f"scale must be finite and > 0, got {scale!r}")
    return s


def _to_fp64_array(values: np.ndarray) -> np.ndarray:
    """Convert input to a non-empty finite float64 NumPy array."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("weights array must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("weights array must contain only finite values")
    return arr


def max_int_code(bits: int) -> int:
    """Return symmetric integer bound Q = 2^(b-1) - 1 (7 for 4-bit, 127 for 8-bit)."""
    b = _validate_bits(bits)
    return (1 << (b - 1)) - 1


def quantize(weights: np.ndarray, bits: int, scale: float) -> np.ndarray:
    """Map weights to signed symmetric integer codes in [-Q, Q].

    Formula: q = clip(rint(w / s), -Q, Q), using nearest ties-to-even rounding.
    4-bit codes are stored in int8 as a floating-point simulation (not INT4 packing).
    """
    w = _to_fp64_array(weights)
    q_max = max_int_code(bits)
    s = _validate_scale(scale)

    raw_codes = np.rint(w / s)
    clipped = np.clip(raw_codes, -q_max, q_max)
    return clipped.astype(np.int8)


def reconstruct(codes: np.ndarray, scale: float) -> np.ndarray:
    """Dequantize integer codes back to FP64 weights: w_hat = s * q."""
    s = _validate_scale(scale)
    q = np.asarray(codes, dtype=np.float64)
    if q.size == 0:
        raise ValueError("codes array must not be empty")
    if not np.all(np.isfinite(q)):
        raise ValueError("codes array must contain only finite values")
    return q * s


def maxabs_scale(weights: np.ndarray, bits: int, default_scale: float = 1.0) -> float:
    """Compute max-abs baseline scale s0 = max(|w|) / Q.

    For an all-zero tensor, returns a positive default scale to avoid division by zero.
    """
    w = _to_fp64_array(weights)
    q_max = max_int_code(bits)
    _validate_scale(default_scale)

    max_abs = float(np.max(np.abs(w)))
    if max_abs == 0.0:
        return float(default_scale)
    return max_abs / q_max


def clipped_code_rate(weights: np.ndarray, bits: int, scale: float) -> float:
    """Return fraction of elements whose pre-clip rounded code exceeds [-Q, Q]."""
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
    """Compute FP64 reconstruction error metrics between weights and reconstructed.

    Edge cases:
    - All-zero weights (zero signal energy): relative_L2 and SQNR_dB are NaN.
    - Non-zero weights with zero error: SQNR_dB is +inf.
    """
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
    """Compute reconstruction MSE objective J(s) = mean((s * q(w, s) - w)^2)."""
    w = _to_fp64_array(weights)
    codes = quantize(w, bits, scale)
    w_hat = reconstruct(codes, scale)
    return float(np.mean((w_hat - w) ** 2))
