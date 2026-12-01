"""Experiment B için log-scale üzerinde çalışan NumPy optimizasyonu."""

import numpy as np

from src.config import (
    ADAM_BETA1, ADAM_BETA2, ADAM_EPS,
    OPT_FIXED_UPDATES, OPT_GRID_CANDIDATES, OPT_SCALE_RATIO_MAX, OPT_SCALE_RATIO_MIN,
)
from src.quantizer import objective, quantize, reconstruct


def normalized_loss(mse, baseline_mse):
    # Tam rekonstrüksiyonda oran tanımsız. Sıfır optimumu ayrı işaretliyoruz.
    if baseline_mse == 0:
        return 0.0 if mse == 0 else float("nan")
    return mse / baseline_mse


def loss_and_gradient(weights, bits, scale):
    # J = ortalama((s*q - w)^2)
    # Kodlar sabitken dJ/ds = 2 * ortalama((s*q - w)*q).
    # ds/dt = s olduğu için dJ/dt = 2 * ortalama((s*q - w)*(s*q)).
    # Bir eşikte np.rint hangi kodu seçerse o taraftaki türevi kullanıyoruz.
    reconstructed = reconstruct(quantize(weights, bits, scale), scale)
    residual = reconstructed - weights
    return float(np.mean(residual**2)), float(2 * np.mean(residual * reconstructed))


def adam_step(gradient, first_moment, second_moment, step):
    # Yakın gradyanların yönünü ve büyüklüğünü ayrı ayrı izliyoruz.
    first_moment = ADAM_BETA1 * first_moment + (1 - ADAM_BETA1) * gradient
    second_moment = ADAM_BETA2 * second_moment + (1 - ADAM_BETA2) * gradient**2

    # Momentler sıfırdan başladığı için ilk adımlardaki küçülmeyi düzeltiyoruz.
    first_corrected = first_moment / (1 - ADAM_BETA1**step)
    second_corrected = second_moment / (1 - ADAM_BETA2**step)
    direction = first_corrected / (np.sqrt(second_corrected) + ADAM_EPS)
    return direction, first_moment, second_moment


def grid_search(weights, bits, baseline_scale, baseline_mse):
    if baseline_mse == 0:
        return [(baseline_scale, 0.0, None, False)]

    # Önceki tasarımdaki doğrusal scale aralığını koruyoruz.
    scales = np.linspace(
        baseline_scale * OPT_SCALE_RATIO_MIN,
        baseline_scale * OPT_SCALE_RATIO_MAX,
        OPT_GRID_CANDIDATES,
    )
    return [(float(scale), objective(weights, bits, scale), None, False) for scale in scales]


def optimize(weights, bits, baseline_scale, baseline_mse, method, learning_rate,
             start_ratio, *, normalize=True, updates=OPT_FIXED_UPDATES):
    if method not in ("GD", "Adam"):
        raise ValueError(f"Bilinmeyen yöntem: {method}")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate sonlu ve pozitif olmalı.")
    if not OPT_SCALE_RATIO_MIN <= start_ratio <= OPT_SCALE_RATIO_MAX:
        raise ValueError("Başlangıç oranı scale sınırları içinde olmalı.")
    if baseline_mse == 0:
        return [(baseline_scale, 0.0, None, False)]

    weights = np.asarray(weights, dtype=np.float64)
    t = np.log(start_ratio)
    lower, upper = np.log([OPT_SCALE_RATIO_MIN, OPT_SCALE_RATIO_MAX])
    scale_lower = baseline_scale * OPT_SCALE_RATIO_MIN
    scale_upper = baseline_scale * OPT_SCALE_RATIO_MAX
    first_moment = second_moment = 0.0
    history = []

    for iteration in range(updates):
        # Scale pozitif kalsın diye t'yi güncelliyoruz. Scale'e uygulanan
        # son sınır kontrolü exp(log(oran)) hesabındaki yuvarlamayı karşılıyor.
        scale = float(np.clip(baseline_scale * np.exp(t), scale_lower, scale_upper))
        mse, gradient = loss_and_gradient(weights, bits, scale)

        # L = J / J(s0) ve dL/dt = (dJ/dt) / J(s0).
        # Böylece aynı ağırlık şeklinin büyütülmesi GD adımını büyütmüyor.
        if normalize:
            gradient /= baseline_mse
        direction = gradient
        if method == "Adam":
            direction, first_moment, second_moment = adam_step(
                gradient, first_moment, second_moment, iteration + 1
            )

        # Negatif gradyan yönünde ilerliyoruz. Adım aralığı aşarsa
        # t'yi en yakın sınıra çekip sonraki gradyanı orada hesaplıyoruz.
        proposed_t = t - learning_rate * direction
        history.append((scale, mse, gradient, bool(proposed_t < lower or proposed_t > upper)))
        t = np.clip(proposed_t, lower, upper)

    scale = float(np.clip(baseline_scale * np.exp(t), scale_lower, scale_upper))
    history.append((scale, objective(weights, bits, scale), None, False))
    return history
