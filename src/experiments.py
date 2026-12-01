"""B pilotunu ve kilitli YOLO koşullarını çalıştırır."""

import argparse
import csv
import json
from collections import defaultdict
from time import perf_counter

import numpy as np

from src.config import (
    BIT_WIDTHS, MODEL_SEEDS, OPT_FIXED_UPDATES, OPT_GRID_CANDIDATES,
    OPT_SCALE_RATIO_MIN, OPT_SCALE_RATIO_MAX, OPT_START_RATIOS,
    PILOT_ADAM_LRS, PILOT_GD_LRS, RESULTS_DIR, SELECTED_LAYERS,
)
from src.optimizers import grid_search, normalized_loss, optimize
from src.quantizer import clipped_code_rate, error_metrics, maxabs_scale, objective, quantize, reconstruct


def pilot_tensors():
    # Aynı örneği farklı birimlerde ölçmek ham gradyanın ölçek etkisini ayırıyor.
    for seed, size in ((353, 240), (354, 512), (355, 2048)):
        rng = np.random.default_rng(seed)
        gaussian = rng.normal(size=size)
        with_outliers = gaussian.copy()
        with_outliers[:4] = [-14, -9, 9, 14]
        distributions = {
            "uniform": rng.uniform(-1, 1, size),
            "laplace": rng.laplace(0, 1 / np.sqrt(2), size),
            "gaussian_with_outliers": with_outliers,
        }
        for distribution, tensor in distributions.items():
            for amplitude in (0.01, 1.0, 100.0):
                yield seed, distribution, amplitude, tensor * amplitude


def run_pilot():
    config_candidates = {"GD": PILOT_GD_LRS, "Adam": PILOT_ADAM_LRS}
    extra_candidates = {
        "GD": (1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3,
               0.02, 0.03, 0.05, 0.3, 3, 100, 1000),
        "Adam": (0.0005, 0.001, 0.002, 0.01, 0.03, 0.075, 0.1, 0.2),
    }
    tensors = list(pilot_tensors())
    scores = []
    cases = []
    selection = {}
    for bits in BIT_WIDTHS:
        selection[str(bits)] = {}
        inputs = []
        for seed, distribution, amplitude, weights in tensors:
            scale = maxabs_scale(weights, bits)
            mse = objective(weights, bits, scale)
            inputs.append((distribution, amplitude, weights, scale, mse))
            cases.append({
                "bits": bits, "seed": seed, "distribution": distribution, "amplitude": amplitude,
                "num_weights": weights.size, "baseline_mse": mse,
                "initial_clipped_code_rates": [
                    clipped_code_rate(weights, bits, scale * ratio) for ratio in OPT_START_RATIOS
                ],
            })

        for method, original in config_candidates.items():
            candidates = sorted(set(original + extra_candidates[method]))
            for loss_kind in ("normalized", "raw"):
                method_scores = []
                for lr in candidates:
                    best_losses, final_losses, initial_gradients, gradients = [], [], [], []
                    projected_steps = 0
                    groups = defaultdict(list)
                    for distribution, amplitude, weights, scale, mse in inputs:
                        best_by_start = []
                        for ratio in OPT_START_RATIOS:
                            history = optimize(
                                weights, bits, scale, mse, method, lr, ratio,
                                normalize=loss_kind == "normalized",
                            )
                            best_by_start.append(min(state[1] for state in history) / mse)
                            final_losses.append(history[-1][1] / mse)
                            initial_gradients.append(abs(history[0][2]))
                            gradients.extend(abs(state[2]) for state in history[:-1])
                            projected_steps += sum(state[3] for state in history)
                        # YOLO'da raporlanan üç başlangıç arasındaki en iyi sonucu kullanıyoruz.
                        best_losses.append(min(best_by_start))
                        groups[(distribution, amplitude)].append(best_losses[-1])
                    score = {
                        "bits": bits, "method": method, "objective": loss_kind, "lr": lr,
                        "from_config": lr in original,
                        "mean_best_normalized_loss": float(np.mean(best_losses)),
                        "mean_final_normalized_loss_all_starts": float(np.mean(final_losses)),
                        "final_worse_than_maxabs_count": int(np.count_nonzero(np.array(final_losses) > 1)),
                        "mean_best_by_group": [
                            {"distribution": key[0], "amplitude": key[1], "loss": float(np.mean(values))}
                            for key, values in groups.items()
                        ],
                        "initial_abs_gradient_min_median_max": np.percentile(initial_gradients, [0, 50, 100]).tolist(),
                        "abs_gradient_min_median_p95_max": np.percentile(gradients, [0, 50, 95, 100]).tolist(),
                        "projected_steps": projected_steps,
                    }
                    method_scores.append(score)

                winner = min(method_scores, key=lambda row: (row["mean_best_normalized_loss"], row["lr"]))
                original_winner = min(
                    (row for row in method_scores if row["from_config"]),
                    key=lambda row: (row["mean_best_normalized_loss"], row["lr"]),
                )
                selection[str(bits)].setdefault(method, {})[loss_kind] = {
                    "lr": winner["lr"], "score": winner["mean_best_normalized_loss"],
                    "best_config_lr": original_winner["lr"],
                    "best_config_score": original_winner["mean_best_normalized_loss"],
                }
                scores.extend(method_scores)

    return {
        "protocol_version": 1,
        "selection_rule": (
            "Her tensörde üç başlangıç ve bütün adımlar arasından en küçük J/J(s0) alınır. "
            "27 tensörde bu değerlerin ortalaması en düşük LR seçilir. Eşitlikte küçük LR seçilir. "
            "YOLO için yalnızca normalized sonuçları kullanılır."
        ),
        "reason": (
            "Üç başlangıçlı yöntemin döndürdüğü ölçeği puanlar. Ham kayıp aynı sentetik tensörlerde "
            "kontrol olarak çalıştırılır. Son adım ve projeksiyon sayıları ayrıca saklanır."
        ),
        "start_ratios": OPT_START_RATIOS, "bounds": [OPT_SCALE_RATIO_MIN, OPT_SCALE_RATIO_MAX],
        "updates_per_start": OPT_FIXED_UPDATES,
        "numpy_version": np.__version__,
        "config_lr_candidates": config_candidates,
        "extra_lr_candidates": extra_candidates,
        "pilot_cases": cases,
        "selection": selection,
        "scores": scores,
    }


def write_csv(filename, rows):
    with (RESULTS_DIR / filename).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def add_run(rows, curves, common, weights, method, scope, histories, elapsed, lr=None):
    baseline = common["baseline_mse"]
    best_start, best_step = min(
        ((start, step) for start, history in histories.items() for step in range(len(history))),
        key=lambda pair: histories[pair[0]][pair[1]][1],
    )
    # Üç başlangıçlı satırda final, seçilen başlangıcın son durumudur.
    # Grid için final, tarama sırasındaki son adaydır.
    selected = histories[best_start]
    scale, mse = selected[best_step][:2]
    final_scale, final_mse = selected[-1][:2]
    metrics = error_metrics(weights, reconstruct(quantize(weights, common["bits"], scale), scale),
                            common["bits"], scale)
    has_search = method != "MaxAbs" and baseline > 0
    rows.append({
        **common, "method": method, "scope": scope, "start_ratio": best_start, "learning_rate": lr,
        "best_step": best_step, "best_scale": scale, **metrics,
        "best_normalized_loss": normalized_loss(mse, baseline),
        "final_scale": final_scale, "final_mse": final_mse,
        "final_normalized_loss": normalized_loss(final_mse, baseline),
        "improvement_percent": 100 * (1 - mse / baseline) if baseline else float("nan"),
        "final_improvement_percent": 100 * (1 - final_mse / baseline) if baseline else float("nan"),
        "optimizer_objective_evaluations": sum(map(len, histories.values())) if has_search else 0,
        "gradient_evaluations": sum(state[2] is not None for h in histories.values() for state in h),
        "projected_steps": sum(state[3] for h in histories.values() for state in h),
        "elapsed_sec": elapsed,
    })
    if scope == "multi":
        return
    for start, history in histories.items():
        best_so_far = float("inf")
        for step, (scale, mse, gradient, projected) in enumerate(history):
            best_so_far = min(best_so_far, mse)
            curves.append({
                **common, "method": method, "start_ratio": start, "learning_rate": lr, "step": step,
                "scale": scale, "mse": mse, "normalized_loss": normalized_loss(mse, baseline),
                "best_so_far_mse": best_so_far, "best_so_far_normalized_loss": normalized_loss(best_so_far, baseline),
                "gradient_normalized": gradient,
                "gradient_raw": None if gradient is None else gradient * baseline,
                "projected_next_step": projected,
            })


def run_yolo(pilot):
    from src.extract_weights import extract_selected_weights

    weights_by_layer, manifest = extract_selected_weights()
    if any(row["source_dtype"] != "float32" for row in manifest):
        raise ValueError("FP32 dışı Conv tensörü bulundu.")
    rows, curves = [], []
    for seed in MODEL_SEEDS:
        for role, metadata in SELECTED_LAYERS.items():
            weights = weights_by_layer[(seed, role)].astype(np.float64)
            for bits in BIT_WIDTHS:
                started = perf_counter()
                scale = maxabs_scale(weights, bits)
                mse = objective(weights, bits, scale)
                baseline_time = perf_counter() - started
                common = {
                    "seed": seed, "layer": role, "weight_name": metadata["weight_name"],
                    "num_weights": weights.size, "bits": bits, "baseline_scale": scale,
                    "baseline_mse": mse, "shared_baseline_objective_evaluations": 1,
                }
                add_run(rows, curves, common, weights, "MaxAbs", "single",
                        {None: [(scale, mse, None, False)]}, baseline_time)
                started = perf_counter()
                history = grid_search(weights, bits, scale, mse)
                add_run(rows, curves, common, weights, "Grid Search", "single",
                        {None: history}, perf_counter() - started)
                for method in ("GD", "Adam"):
                    lr = pilot["selection"][str(bits)][method]["normalized"]["lr"]
                    histories = {}
                    elapsed_total = 0.0
                    for ratio in OPT_START_RATIOS:
                        started = perf_counter()
                        histories[ratio] = optimize(weights, bits, scale, mse, method, lr, ratio)
                        elapsed = perf_counter() - started
                        elapsed_total += elapsed
                        add_run(rows, curves, common, weights, method, "start",
                                {ratio: histories[ratio]}, elapsed, lr)
                    add_run(rows, curves, common, weights, method, "multi",
                            histories, elapsed_total, lr)
    return rows, curves


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        start = row["start_ratio"] if row["scope"] == "start" else None
        groups[(row["layer"], row["bits"], row["method"], row["scope"], start)].append(row)
    columns = (
        "baseline_scale", "baseline_mse", "best_scale", "mse", "best_normalized_loss", "improvement_percent",
        "mae", "rmse", "relative_L2", "sqnr_db", "max_abs_error", "clipped_code_rate", "final_scale",
        "final_mse", "final_normalized_loss", "final_improvement_percent", "best_step",
        "optimizer_objective_evaluations", "gradient_evaluations", "projected_steps", "elapsed_sec",
    )
    summary = []
    for (layer, bits, method, scope, start), group in groups.items():
        if sorted(row["seed"] for row in group) != sorted(MODEL_SEEDS):
            raise ValueError("Özet için üç farklı training seed gerekli.")
        result = {
            "layer": layer, "bits": bits, "method": method, "scope": scope,
            "start_ratio": start, "learning_rate": group[0]["learning_rate"], "n_seeds": len(group),
        }
        for column in columns:
            values = np.array([row[column] for row in group])
            result[f"{column}_mean"] = np.mean(values)
            result[f"{column}_std"] = np.std(values, ddof=1)
        summary.append(result)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--pilot-only", action="store_true")
    modes.add_argument("--yolo-only", action="store_true")
    args = parser.parse_args()
    pilot_path = RESULTS_DIR / "pilot_config.json"
    if not args.yolo_only:
        pilot = run_pilot()
        pilot_path.write_text(json.dumps(pilot, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                              encoding="utf-8")
        print(f"Pilot kaydedildi. LR seçimleri: {pilot['selection']}", flush=True)
    if not args.pilot_only:
        # Gerçek tensörleri okumadan önce pilot seçimini diskten alıyoruz.
        pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
        rows, curves = run_yolo(pilot)
        summary = summarize(rows)
        conditions = {(row["seed"], row["layer"], row["bits"]) for row in rows}
        assert len(conditions) == 18
        assert len(rows) == len(conditions) * (4 + 2 * len(OPT_START_RATIOS))
        grid_rows = [row for row in rows if row["method"] == "Grid Search"]
        assert all(row["optimizer_objective_evaluations"] ==
                   (OPT_GRID_CANDIDATES if row["baseline_mse"] else 0) for row in grid_rows)
        write_csv("optimization.csv", rows)
        write_csv("optimization_summary.csv", summary)
        write_csv("convergence.csv", curves)
        print(f"{len(conditions)} koşul, {len(rows)} sonuç, {len(summary)} özet ve {len(curves)} eğri kaydı.")


if __name__ == "__main__":
    main()
