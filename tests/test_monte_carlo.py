"""Deney A1 (Monte Carlo) ve Deney A2 (YOLO26n baseline) birim testleri."""

from __future__ import annotations

import math

from src.baseline import run_baseline_experiment
from src.monte_carlo import (
    run_gaussian_control,
    run_uniform_experiment,
    summarize_monte_carlo,
)


def test_monte_carlo_reproducibility() -> None:
    # Aynı seed verildiğinde hem uniform hem Gaussian koşuları birebir aynı sonucu vermeli.
    u1 = run_uniform_experiment(scales=(0.01,), sample_sizes=(1_000,), seeds=(0, 1), bit_widths=(4,))
    u2 = run_uniform_experiment(scales=(0.01,), sample_sizes=(1_000,), seeds=(0, 1), bit_widths=(4,))
    for r1, r2 in zip(u1, u2):
        assert r1["empirical_mse"] == r2["empirical_mse"]
        assert r1["empirical_var"] == r2["empirical_var"]

    g1 = run_gaussian_control(scale=0.01, sigmas=(0.03,), n_samples=2_000, seeds=(0,), bit_widths=(4, 8))
    g2 = run_gaussian_control(scale=0.01, sigmas=(0.03,), n_samples=2_000, seeds=(0,), bit_widths=(4, 8))
    for r1, r2 in zip(g1, g2):
        assert r1["empirical_mse"] == r2["empirical_mse"]
        assert r1["clipped_code_rate"] == r2["clipped_code_rate"]


def test_uniform_unclipped_matches_s2_over_12() -> None:
    # Uniform(-6.5s, 6.5s) aralığında clipping 0 olmalı ve ampirik MSE s²/12'ye çok yakın çıkmalı.
    rows = run_uniform_experiment(
        scales=(0.01,),
        sample_sizes=(100_000,),
        seeds=(0, 1, 2),
        bit_widths=(4, 8),
    )
    for r in rows:
        assert r["clipped_code_rate"] == 0.0
        assert math.isnan(float(r["clipped_mse"]))
        assert float(r["rel_mse_deviation"]) < 0.03

    # Kırpma olmadığı için aynı çekimde 4-bit ve 8-bit birebir aynı MSE vermeli.
    by_seed = {(r["seed"], r["bits"]): r["empirical_mse"] for r in rows}
    for seed in (0, 1, 2):
        assert by_seed[(seed, 4)] == by_seed[(seed, 8)]


def test_gaussian_clipping_divergence_between_4bit_and_8bit() -> None:
    # s=0.01, sigma=0.10 iken 4-bit yoğun kırpma yüzünden teoriden kopmalı, 8-bit s²/12'de kalmalı.
    rows = run_gaussian_control(
        scale=0.01,
        sigmas=(0.10,),
        n_samples=100_000,
        seeds=(0,),
        bit_widths=(4, 8),
    )
    row_4 = next(r for r in rows if r["bits"] == 4)
    row_8 = next(r for r in rows if r["bits"] == 8)

    assert float(row_4["clipped_code_rate"]) > 0.30
    assert float(row_4["mse_to_theory_ratio"]) > 10.0
    assert math.isfinite(float(row_4["clipped_mse"]))

    assert float(row_8["clipped_code_rate"]) == 0.0
    assert math.isnan(float(row_8["clipped_mse"]))
    assert abs(float(row_8["mse_to_theory_ratio"]) - 1.0) < 0.05


def test_monte_carlo_summary_aggregation() -> None:
    # 5 seed özetinde örneklem standart sapması (ddof=1) pozitif ve sonlu çıkmalı.
    rows = run_uniform_experiment(
        scales=(0.01,),
        sample_sizes=(1_000,),
        seeds=(0, 1, 2, 3, 4),
        bit_widths=(4,),
    )
    summary = summarize_monte_carlo(rows)
    assert len(summary) == 1
    assert summary[0]["n_seeds"] == 5
    assert math.isfinite(float(summary[0]["empirical_mse_mean"]))
    assert float(summary[0]["empirical_mse_std"]) > 0.0


def test_baseline_a2_produces_18_conditions_and_8bit_beats_4bit() -> None:
    # A2 tam 18 koşul üretmeli, max-abs'ta clipping 0 olmalı ve her koşulda 8-bit 4-bit'ten iyi çıkmalı.
    rows, summary, _ = run_baseline_experiment(allow_download=False)
    assert len(rows) == 18
    assert len(summary) == 6

    lookup = {(r["seed"], r["layer_role"], r["bits"]): r for r in rows}
    for seed in (0, 1, 2):
        for role in ("first", "middle", "last"):
            r4 = lookup[(seed, role, 4)]
            r8 = lookup[(seed, role, 8)]
            assert float(r4["clipped_code_rate"]) == 0.0
            assert float(r8["clipped_code_rate"]) == 0.0
            assert float(r8["mse"]) < float(r4["mse"])
            assert float(r8["sqnr_db"]) > float(r4["sqnr_db"])
