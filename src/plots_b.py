"""Experiment B CSV ve pilot verilerinden grafikleri üretir."""

import csv
import json
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from src.config import BIT_WIDTHS, FIGURES_DIR, MODEL_SEEDS, OPT_START_RATIOS, RESULTS_DIR, SELECTED_LAYERS


COLORS = {"Grid Search": "#3569A8", "GD": "#CE6434", "Adam": "#27816C"}


def read_csv(name):
    with (RESULTS_DIR / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def save(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(summary):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    layers = list(SELECTED_LAYERS)
    positions = np.arange(len(layers))
    for ax, bits in zip(axes, BIT_WIDTHS):
        for index, (method, color) in enumerate(COLORS.items()):
            by_layer = {row["layer"]: row for row in summary
                        if int(row["bits"]) == bits and row["method"] == method and row["scope"] != "start"}
            means = [float(by_layer[layer]["improvement_percent_mean"]) for layer in layers]
            stds = [float(by_layer[layer]["improvement_percent_std"]) for layer in layers]
            ax.bar(positions + (index - 1) * 0.24, means, 0.23, yerr=stds,
                   capsize=3, label=method, color=color)
        ax.set_xticks(positions, ["İlk", "Orta", "Son"])
        ax.set_title(f"{bits} bit")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("MaxAbs'a göre MSE azalması (%)")
    axes[1].legend(frameon=False)
    fig.suptitle("En iyi ölçek · üç training seed ortalaması ve örneklem standart sapması")
    save(fig, "optimization_comparison.png")


def plot_curves(curves):
    series = defaultdict(list)
    for row in curves:
        key = (row["layer"], int(row["bits"]), int(row["seed"]), row["method"], row["start_ratio"])
        series[key].append(row)

    for method, filename in (("GD ve Adam", "convergence_comparison.png"),
                             ("Grid Search", "objective_function.png")):
        fig, axes = plt.subplots(6, 3, figsize=(13, 15), sharex=True, layout="constrained")
        for index, (layer, bits) in enumerate((layer, bits) for layer in SELECTED_LAYERS for bits in BIT_WIDTHS):
            for col, seed in enumerate(MODEL_SEEDS):
                ax = axes[index, col]
                ax.axhline(1, color="0.4", linestyle=":", linewidth=0.8)
                if method == "Grid Search":
                    rows = series[layer, bits, seed, method, ""]
                    x = [float(row["scale"]) / float(row["baseline_scale"]) for row in rows]
                    y = [float(row["normalized_loss"]) for row in rows]
                    ax.plot(x, y, color=COLORS[method], linewidth=1)
                    best = np.argmin(y)
                    ax.scatter(x[best], y[best], color=COLORS[method], s=14)
                else:
                    for optimizer in ("GD", "Adam"):
                        for start, style in zip(OPT_START_RATIOS, ("--", "-.", "-")):
                            rows = series[layer, bits, seed, optimizer, str(start)]
                            ax.plot([int(row["step"]) for row in rows],
                                    [float(row["normalized_loss"]) for row in rows],
                                    color=COLORS[optimizer], linestyle=style, linewidth=0.8,
                                    alpha=0.55, label=f"{optimizer}, {start:g}")
                        # Aynı adımda üç bağımsız koşunun o ana kadarki en iyi kaybı.
                        runs = [series[layer, bits, seed, optimizer, str(start)] for start in OPT_START_RATIOS]
                        ax.plot([int(row["step"]) for row in runs[0]],
                                [min(float(row["best_so_far_normalized_loss"]) for row in states)
                                 for states in zip(*runs)],
                                color=COLORS[optimizer], linewidth=1.6, label=f"{optimizer}, en iyi")
                ax.set_yscale("log")
                ax.grid(alpha=0.2)
                if col == 0:
                    ax.set_ylabel(f"{layer} / {bits} bit\nJ/J(s₀)")
                if index == 0:
                    ax.set_title(f"Training seed {seed}")
        if method != "Grid Search":
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.012),
                ncol=4,
                frameon=False,
            )
        fig.supxlabel("Scale oranı (s/s₀)" if method == "Grid Search" else "Tamamlanan güncelleme")
        fig.suptitle("Grid Search · 201 aday ve seçilen nokta" if method == "Grid Search"
                     else "GD ve Adam · adım kaybı ve üç başlangıcın en iyi kaybı")
        save(fig, filename)


def plot_pilot(pilot):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for index, bits in enumerate(BIT_WIDTHS):
        for col, method in enumerate(("GD", "Adam")):
            ax = axes[index, col]
            for kind, color in (("normalized", "#27816C"), ("raw", "#774D91")):
                rows = [row for row in pilot["scores"] if row["bits"] == bits
                        and row["method"] == method and row["objective"] == kind]
                x = [row["lr"] for row in rows]
                y = [row["mean_best_normalized_loss"] for row in rows]
                ax.plot(x, y, ".-", color=color, label={"normalized": "Normalize", "raw": "Ham"}[kind])
                config = [i for i, row in enumerate(rows) if row["from_config"]]
                ax.scatter([x[i] for i in config], [y[i] for i in config], facecolors="none",
                           edgecolors=color, s=68)
            chosen = pilot["selection"][str(bits)][method]["normalized"]["lr"]
            ax.axvline(chosen, color="0.4", linestyle=":", label="Seçilen LR")
            ax.set_xscale("log")
            ax.set_title(f"{method} · {bits} bit")
            ax.set_xlabel("Learning rate")
            ax.set_ylabel("Ortalama en iyi J/J(s₀)")
            ax.grid(alpha=0.2)
    axes[0, 1].legend(frameon=False)
    fig.suptitle("Sentetik pilot · halkalar mevcut config adayları")
    save(fig, "pilot_lr_sensitivity.png")


def main():
    plot_comparison(read_csv("optimization_summary.csv"))
    plot_curves(read_csv("convergence.csv"))
    plot_pilot(json.loads((RESULTS_DIR / "pilot_config.json").read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
