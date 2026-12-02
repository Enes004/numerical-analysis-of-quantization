"""Deney A1: Monte Carlo ile s²/12 teorisini ve Gaussian/clipping etkisini test eder."""

from __future__ import annotations

import csv
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.config import (
    BIT_WIDTHS,
    MC_GAUSSIAN_N,
    MC_GAUSSIAN_SCALE,
    MC_GAUSSIAN_SIGMAS,
    MC_SAMPLE_SIZES,
    MC_SCALES,
    MC_SEEDS,
    RESULTS_DIR,
)
from src.quantizer import max_int_code, quantize, reconstruct


def _evaluate_sample(
    weights: np.ndarray,
    bits: int,
    scale: float,
    experiment_type: str,
    seed: int,
    sigma: float | None = None,
) -> dict[str, object]:
    # Tek bir sentetik diziyi quantize edip teorik s²/12 ile kıyaslıyoruz.
    t0 = time.perf_counter()

    q_max = max_int_code(bits)
    raw_codes = np.rint(weights / scale)
    clipped_mask = np.abs(raw_codes) > q_max

    codes = quantize(weights, bits=bits, scale=scale)
    reconstructed = reconstruct(codes, scale=scale)
    err = reconstructed - weights

    # Kararsız mean(e²) - mean(e)² yerine iki geçişli np.var (ddof=0) kullanıyoruz.
    empirical_mean = float(np.mean(err))
    empirical_var = float(np.var(err, ddof=0))
    empirical_mse = float(np.mean(err ** 2))
    theoretical_mse = (scale ** 2) / 12.0
    rel_mse_dev = abs(empirical_mse - theoretical_mse) / theoretical_mse
    mse_ratio = empirical_mse / theoretical_mse
    clip_rate = float(np.mean(clipped_mask))

    # Kırpılan ve kırpılmayan örneklerin MSE'sini ayrı tutuyoruz (boş küme varsa NaN).
    clipped_mse = float(np.mean(err[clipped_mask] ** 2)) if np.any(clipped_mask) else float("nan")
    non_clipped_mse = float(np.mean(err[~clipped_mask] ** 2)) if np.any(~clipped_mask) else float("nan")

    elapsed_sec = time.perf_counter() - t0

    return {
        "experiment_type": experiment_type,
        "bits": bits,
        "scale": scale,
        "sigma": "" if sigma is None else sigma,
        "n_samples": int(weights.size),
        "seed": seed,
        "empirical_mean": empirical_mean,
        "empirical_var": empirical_var,
        "empirical_mse": empirical_mse,
        "theoretical_mse": theoretical_mse,
        "rel_mse_deviation": rel_mse_dev,
        "mse_to_theory_ratio": mse_ratio,
        "clipped_code_rate": clip_rate,
        "clipped_mse": clipped_mse,
        "non_clipped_mse": non_clipped_mse,
        "elapsed_sec": elapsed_sec,
    }


def run_uniform_experiment(
    scales: tuple[float, ...] = MC_SCALES,
    sample_sizes: tuple[int, ...] = MC_SAMPLE_SIZES,
    seeds: tuple[int, ...] = MC_SEEDS,
    bit_widths: tuple[int, ...] = BIT_WIDTHS,
) -> list[dict[str, object]]:
    # Uniform(-6.5s, 6.5s) tam 13 eksiksiz yuvarlama hücresi kapsar; 4 ve 8 bitte clipping 0'dır.
    rows: list[dict[str, object]] = []
    for scale in scales:
        half_range = 6.5 * scale
        for n_samples in sample_sizes:
            for seed in seeds:
                # Eşlenik kıyas için aynı rastgele çekimi hem 4-bit hem 8-bit üzerinde deniyoruz.
                rng = np.random.default_rng(seed)
                weights = rng.uniform(-half_range, half_range, size=n_samples)
                for bits in bit_widths:
                    rows.append(
                        _evaluate_sample(
                            weights=weights,
                            bits=bits,
                            scale=scale,
                            experiment_type="uniform",
                            seed=seed,
                        )
                    )
    return rows


def run_gaussian_control(
    scale: float = MC_GAUSSIAN_SCALE,
    sigmas: tuple[float, ...] = MC_GAUSSIAN_SIGMAS,
    n_samples: int = MC_GAUSSIAN_N,
    seeds: tuple[int, ...] = MC_SEEDS,
    bit_widths: tuple[int, ...] = BIT_WIDTHS,
) -> list[dict[str, object]]:
    # Aynı sabit Gaussian örneklerini 4-bit ve 8-bit'te ölçüp clipping'in s²/12'yi nasıl bozduğunu görüyoruz.
    rows: list[dict[str, object]] = []
    for sigma in sigmas:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            weights = rng.normal(0.0, sigma, size=n_samples)
            for bits in bit_widths:
                rows.append(
                    _evaluate_sample(
                        weights=weights,
                        bits=bits,
                        scale=scale,
                        experiment_type="gaussian",
                        seed=seed,
                        sigma=sigma,
                    )
                )
    return rows


def _mean_and_sample_std(values: list[float]) -> tuple[float, float]:
    # 5 seed üzerinden ortalama ve örneklem standart sapması (ddof=1); NaN değerleri dışarıda bırakıyoruz.
    valid = [v for v in values if math.isfinite(v)]
    if not valid:
        return float("nan"), float("nan")
    arr = np.asarray(valid, dtype=np.float64)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if arr.size > 1 else float("nan")
    return mean_val, std_val


def summarize_monte_carlo(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    # Her deney koşulundaki 5 bağımsız seed'i tek özet satırda (mean ± std) topluyoruz.
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        key = (
            row["experiment_type"],
            row["bits"],
            row["scale"],
            row["sigma"],
            row["n_samples"],
        )
        grouped[key].append(row)

    metric_cols = (
        "empirical_mean",
        "empirical_var",
        "empirical_mse",
        "rel_mse_deviation",
        "mse_to_theory_ratio",
        "clipped_code_rate",
        "clipped_mse",
        "non_clipped_mse",
        "elapsed_sec",
    )

    summary_rows: list[dict[str, object]] = []
    for (exp_type, bits, scale, sigma, n_samples), group in grouped.items():
        entry: dict[str, object] = {
            "experiment_type": exp_type,
            "bits": bits,
            "scale": scale,
            "sigma": sigma,
            "n_samples": n_samples,
            "n_seeds": len(group),
            "theoretical_mse": group[0]["theoretical_mse"],
        }
        for col in metric_cols:
            mean_v, std_v = _mean_and_sample_std([float(r[col]) for r in group])
            entry[f"{col}_mean"] = mean_v
            entry[f"{col}_std"] = std_v
        summary_rows.append(entry)

    return summary_rows


def _write_csv(rows: list[dict[str, object]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def run_all_monte_carlo(
    results_dir: Path | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    # Hem uniform hem Gaussian koşularını çalıştırıp ham ve özet CSV'leri kaydediyoruz.
    out_dir = results_dir or RESULTS_DIR
    rows = run_uniform_experiment() + run_gaussian_control()
    summary = summarize_monte_carlo(rows)

    _write_csv(rows, out_dir / "monte_carlo.csv")
    _write_csv(summary, out_dir / "monte_carlo_summary.csv")
    return rows, summary


def main() -> None:
    rows, summary = run_all_monte_carlo()
    print(f"Experiment A1 finished: {len(rows)} seed rows -> results/monte_carlo.csv")
    print(f"Summary table: {len(summary)} conditions -> results/monte_carlo_summary.csv\n")

    print("Key Uniform results (4-bit, N=100000, mean +/- sample std across 5 seeds):")
    for r in summary:
        if r["experiment_type"] == "uniform" and r["bits"] == 4 and r["n_samples"] == 100_000:
            print(
                f"  s={r['scale']:<5} | emp_MSE={r['empirical_mse_mean']:.4e} +/- {r['empirical_mse_std']:.2e} "
                f"| theory={r['theoretical_mse']:.4e} | rel_dev={r['rel_mse_deviation_mean']*100:.3f}% "
                f"| clip={r['clipped_code_rate_mean']:.4f}"
            )

    print("\nGaussian + clipping control (s=0.01, N=100000, 5 seeds):")
    for r in summary:
        if r["experiment_type"] == "gaussian":
            print(
                f"  sigma={r['sigma']:<4} {r['bits']}-bit | MSE/(s^2/12)={r['mse_to_theory_ratio_mean']:8.3f} "
                f"+/- {r['mse_to_theory_ratio_std']:.3f} | clip_rate={r['clipped_code_rate_mean']*100:6.2f}%"
            )


if __name__ == "__main__":
    main()
