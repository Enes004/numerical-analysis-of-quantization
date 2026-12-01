import numpy as np
import pytest

from src.config import ADAM_EPS, OPT_SCALE_RATIO_MAX, OPT_SCALE_RATIO_MIN, OPT_START_RATIOS
from src.optimizers import adam_step, grid_search, loss_and_gradient, normalized_loss, optimize
from src.quantizer import clipped_code_rate, maxabs_scale, objective, quantize


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("ratio", [0.37, 0.93, 1.19])
def test_log_gradient_central_difference(bits, ratio):
    # Fark hesabı aynı kod bölgesinde kalmalı. Bazı örnekler clipping de görür.
    weights = np.array([-2.7, -1.6, -0.23, 0.21, 1.41, 3.0])
    s0 = maxabs_scale(weights, bits)
    baseline = objective(weights, bits, s0)
    t = np.log(ratio)
    delta = 1e-6
    left, center, right = s0 * np.exp(t + np.array([-delta, 0, delta]))
    np.testing.assert_array_equal(quantize(weights, bits, left), quantize(weights, bits, right))
    mse, gradient = loss_and_gradient(weights, bits, center)
    numerical = (objective(weights, bits, right) - objective(weights, bits, left)) / (2 * delta)
    assert mse == objective(weights, bits, center)
    assert gradient == pytest.approx(numerical, rel=1e-7, abs=1e-9)
    assert gradient / baseline == pytest.approx(numerical / baseline, rel=1e-7)


def test_adam_bias_correction():
    # İlk adımda düzeltilmiş momentler g ve g² olmalı.
    direction, first, second = adam_step(2.0, 0.0, 0.0, 1)
    assert direction == pytest.approx(2 / (2 + ADAM_EPS))
    assert first == pytest.approx(0.2)
    assert second == pytest.approx(0.004)

    # Yön değişince iki momentin geçmişi farklı ağırlıklarla taşıdığını kontrol ediyoruz.
    direction, first, second = adam_step(-4.0, first, second, 2)
    expected_first = (0.9 * 2 - 4) / (1 + 0.9)
    expected_second = (0.999 * 4 + 16) / (1 + 0.999)
    assert first == pytest.approx(-0.22)
    assert second == pytest.approx(0.019996)
    assert direction == pytest.approx(expected_first / (np.sqrt(expected_second) + ADAM_EPS))


@pytest.mark.parametrize("method", ["GD", "Adam"])
@pytest.mark.parametrize("start", OPT_START_RATIOS)
def test_bounds_budget_and_reproducibility(method, start):
    # Büyük adım projeksiyonu zorluyor. Aynı girdide geçmiş de aynı olmalı.
    weights = np.array([1.0, -3.2, 7.0, 0.15])
    s0 = maxabs_scale(weights, 4)
    baseline = objective(weights, 4, s0)
    arguments = (weights, 4, s0, baseline, method, 1e6, start)
    history = optimize(*arguments)
    assert history == optimize(*arguments)
    assert len(history) == 101
    assert sum(state[2] is not None for state in history) == 100
    assert any(state[3] for state in history)
    for scale, mse, _, _ in history:
        assert 0 < s0 * OPT_SCALE_RATIO_MIN <= scale <= s0 * OPT_SCALE_RATIO_MAX
        assert mse == objective(weights, 4, scale)
    assert history[0][0] == pytest.approx(s0 * start)


@pytest.mark.parametrize("weights", [np.zeros(8), np.array([-7.0, 0.0, 3.0, 7.0])])
def test_zero_baseline(weights):
    # Hem sıfır tensör hem tam temsil edilen sıfır dışı tensör oranı tanımsız yapar.
    s0 = maxabs_scale(weights, 4)
    baseline = objective(weights, 4, s0)
    assert s0 > 0
    assert baseline == 0
    assert normalized_loss(0, baseline) == 0
    assert np.isnan(normalized_loss(1, baseline))
    exact = [(s0, 0.0, None, False)]
    assert grid_search(weights, 4, s0, baseline) == exact
    for method in ("GD", "Adam"):
        assert optimize(weights, 4, s0, baseline, method, 0.1, 0.25) == exact


def test_rounding_kink_and_clipping_threshold():
    # w/s=2.5 kodu çift olan 2'ye gider. Loss sürekli, iki yan türev farklıdır.
    weights = np.array([2.5])
    delta = 1e-7
    mse, gradient = loss_and_gradient(weights, 4, 1)
    left = (mse - objective(weights, 4, np.exp(-delta))) / delta
    right = (objective(weights, 4, np.exp(delta)) - mse) / delta
    assert mse == 0.25
    assert left == pytest.approx(3, abs=2e-6)
    assert right == pytest.approx(-2, abs=2e-6)
    assert gradient == -2

    # Q=7 iken 7.5 önce 8'e yuvarlanır. Clipping sayacı değişir, son kod sabit kalır.
    edge = np.array([-7.5, 7.5])
    for scale in (np.exp(-delta), 1.0, np.exp(delta)):
        np.testing.assert_array_equal(quantize(edge, 4, scale), [-7, 7])
    assert clipped_code_rate(edge, 4, 1) == 1
    assert clipped_code_rate(edge, 4, np.exp(delta)) == 0
    assert loss_and_gradient(edge, 4, 1) == (0.25, -7.0)


def test_grid_order_bounds_and_best():
    # Taramada iki uç dahil 201 gerçek aday var. En iyi sonuç ilk veya sona zorlanmıyor.
    weights = np.array([0.25, -1.25, 5, 7])
    s0 = maxabs_scale(weights, 4)
    history = grid_search(weights, 4, s0, objective(weights, 4, s0))
    assert len(history) == 201
    assert history[0][0] == s0 * OPT_SCALE_RATIO_MIN
    assert history[-1][0] == s0 * OPT_SCALE_RATIO_MAX
    assert min(history, key=lambda state: state[1])[1] < history[-1][1]
    assert all(state[1] == objective(weights, 4, state[0]) for state in history)


@pytest.mark.parametrize("method", ["GD", "Adam"])
def test_normalized_trajectory_under_amplitude_change(method):
    # İkinin kuvveti ile büyütmek binary yuvarlama etkisini ayırır.
    weights = np.array([-7.25, -1.33, 0.12, 3.89])
    histories = []
    for amplitude in (1, 128):
        scaled = weights * amplitude
        s0 = maxabs_scale(scaled, 8)
        baseline = objective(scaled, 8, s0)
        history = optimize(scaled, 8, s0, baseline, method, 0.001, 0.65)
        histories.append([(scale / s0, mse / baseline) for scale, mse, _, _ in history])
    np.testing.assert_array_equal(*histories)
