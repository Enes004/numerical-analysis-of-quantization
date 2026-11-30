"""Experiment A2: Max-abs quantization baseline on real YOLO26n Conv weights.

Evaluates 3 training seeds x 3 locked Conv layers x 2 bit widths (4-bit, 8-bit)
= 18 conditions using the shared FP64 quantizer and writes baseline CSV tables.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.config import BIT_WIDTHS, MODEL_SEEDS, RESULTS_DIR, SELECTED_LAYERS
from src.extract_weights import extract_selected_weights, write_manifest_csv
from src.quantizer import error_metrics, maxabs_scale, quantize, reconstruct


def run_baseline_experiment(
    allow_download: bool = True,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Run all 18 max-abs baseline conditions on real YOLO26n Conv weights."""
    extracted, manifest_rows = extract_selected_weights(allow_download=allow_download)

    rows: list[dict[str, object]] = []
    for seed in MODEL_SEEDS:
        for role, meta in SELECTED_LAYERS.items():
            weights = extracted[(seed, role)]
            shape_str = "x".join(str(d) for d in weights.shape)

            for bits in BIT_WIDTHS:
                s0 = maxabs_scale(weights, bits=bits)
                codes = quantize(weights, bits=bits, scale=s0)
                w_hat = reconstruct(codes, scale=s0)
                metrics = error_metrics(weights, w_hat, bits=bits, scale=s0)

                theory_mse = (s0 ** 2) / 12.0
                rows.append(
                    {
                        "seed": seed,
                        "layer_role": role,
                        "weight_name": meta["weight_name"],
                        "shape": shape_str,
                        "num_params": int(weights.size),
                        "bits": bits,
                        "maxabs_scale": s0,
                        "mse": metrics["mse"],
                        "mae": metrics["mae"],
                        "rmse": metrics["rmse"],
                        "max_abs_error": metrics["max_abs_error"],
                        "relative_L2": metrics["relative_L2"],
                        "sqnr_db": metrics["sqnr_db"],
                        "clipped_code_rate": metrics["clipped_code_rate"],
                        "theoretical_mse": theory_mse,
                        "mse_to_theory_ratio": metrics["mse"] / theory_mse,
                    }
                )

    summary = summarize_baseline(rows)
    return rows, summary, manifest_rows


def summarize_baseline(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Aggregate 18 baseline rows across the 3 model seeds (mean +/- sample std)."""
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        key = (row["layer_role"], row["weight_name"], row["shape"], row["num_params"], row["bits"])
        grouped[key].append(row)

    metric_cols = (
        "maxabs_scale",
        "mse",
        "mae",
        "rmse",
        "max_abs_error",
        "relative_L2",
        "sqnr_db",
        "clipped_code_rate",
        "mse_to_theory_ratio",
    )

    summary_rows: list[dict[str, object]] = []
    for (role, wname, shape, n_params, bits), group in grouped.items():
        entry: dict[str, object] = {
            "layer_role": role,
            "weight_name": wname,
            "shape": shape,
            "num_params": n_params,
            "bits": bits,
            "n_seeds": len(group),
        }
        for col in metric_cols:
            vals = np.asarray([float(r[col]) for r in group], dtype=np.float64)
            entry[f"{col}_mean"] = float(np.mean(vals))
            entry[f"{col}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else float("nan")
        summary_rows.append(entry)

    return summary_rows


def _write_csv(rows: list[dict[str, object]], output_path: Path) -> Path:
    """Write a list of flat dictionaries to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def run_and_save_baseline(
    results_dir: Path | None = None,
    allow_download: bool = True,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Run Experiment A2 and write weights_manifest, weights_baseline, and summary CSVs."""
    out_dir = results_dir or RESULTS_DIR
    rows, summary, manifest_rows = run_baseline_experiment(allow_download=allow_download)

    write_manifest_csv(manifest_rows, out_dir / "weights_manifest.csv")
    _write_csv(rows, out_dir / "weights_baseline.csv")
    _write_csv(summary, out_dir / "weights_baseline_summary.csv")
    return rows, summary


def main() -> None:
    """CLI entry point for Experiment A2."""
    rows, summary = run_and_save_baseline(allow_download=True)
    print(f"Experiment A2 finished: {len(rows)} rows -> results/weights_baseline.csv")
    print(f"Summary table: {len(summary)} rows -> results/weights_baseline_summary.csv\n")

    print("3-seed summary (mean +/- sample std):")
    for r in summary:
        print(
            f"  {r['layer_role']:6s} {r['bits']}-bit | s0={r['maxabs_scale_mean']:.4f} "
            f"| MSE={r['mse_mean']:.3e} +/- {r['mse_std']:.2e} "
            f"| rel_L2={r['relative_L2_mean']:.4f} +/- {r['relative_L2_std']:.4f} "
            f"| SQNR={r['sqnr_db_mean']:5.2f} +/- {r['sqnr_db_std']:.2f} dB"
        )


if __name__ == "__main__":
    main()
