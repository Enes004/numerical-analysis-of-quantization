"""Deney A1 ve A2 CSV sonuçlarından rapor grafiklerini üretir."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from src.config import FIGURES_DIR, RESULTS_DIR
from src.extract_weights import extract_selected_weights
from src.quantizer import maxabs_scale, quantize, reconstruct

# Rapor ve sunumda temiz okunacak ortak grafik ayarları
plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    }
)

BLUE = "#0284C7"
ORANGE = "#EA580C"
GREEN = "#059669"
SLATE = "#334155"
PURPLE = "#6D28D9"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def plot_a1_error_histogram(out_dir: Path) -> Path:
    # Kırpma yokken hatanın [-s/2, s/2] aralığında uniform (1/s yoğunluklu) dağıldığını gösteriyoruz.
    s = 0.01
    n_samples = 100_000
    rng = np.random.default_rng(0)
    w = rng.uniform(-6.5 * s, 6.5 * s, size=n_samples)
    w_hat = reconstruct(quantize(w, bits=4, scale=s), scale=s)
    err = w_hat - w

    emp_mse = float(np.mean(err ** 2))
    theory_mse = (s ** 2) / 12.0

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.hist(err, bins=50, density=True, color=BLUE, alpha=0.72, edgecolor="white", linewidth=0.5, label="Ampirik hata yoğunluğu")
    ax.hlines(1.0 / s, -s / 2, s / 2, colors=ORANGE, linewidth=2.4, label=f"Teorik Uniform yoğunluk (1/s = {1/s:.0f})")
    ax.axvline(-s / 2, color=SLATE, linestyle="--", linewidth=1.2, label="Teorik sınırlar (±s/2)")
    ax.axvline(s / 2, color=SLATE, linestyle="--", linewidth=1.2)

    ax.set_title("Deney A1: Nicemleme Hatası Histogramı (s = 0.01, N = 100.000, seed = 0)")
    ax.set_xlabel("Nicemleme Hatası  e = ŵ - w")
    ax.set_ylabel("Olasılık Yoğunluğu")
    ax.set_xlim(-0.0062, 0.0062)
    ax.set_ylim(0, 128)
    ax.legend(loc="lower center", frameon=True, framealpha=0.92)

    info = f"Ampirik MSE = {emp_mse:.4e}\nTeorik s²/12 = {theory_mse:.4e}\nFark = {abs(emp_mse - theory_mse)/theory_mse*100:.2f}%"
    ax.text(
        0.97, 0.94, info,
        transform=ax.transAxes, ha="right", va="top", fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    out_path = out_dir / "fig_a1_error_histogram.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_a1_mc_convergence(
    raw_rows: list[dict[str, str]],
    summary_rows: list[dict[str, str]],
    out_dir: Path,
) -> Path:
    # Sol panelde N arttıkça O(1/sqrt(N)) yakınsamasını, sağda farklı scale'lerin s²/12 eğrisini çiziyoruz.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    # Log eksende negatif hata çubuğu oluşmasın diye 5 seed'i tekil nokta + ortalama çizgisiyle gösteriyoruz.
    raw_n = [
        r for r in raw_rows
        if r["experiment_type"] == "uniform" and int(r["bits"]) == 4 and abs(float(r["scale"]) - 0.01) < 1e-12
    ]
    ax1.scatter(
        [int(r["n_samples"]) for r in raw_n],
        [float(r["rel_mse_deviation"]) * 100.0 for r in raw_n],
        color=BLUE, alpha=0.35, s=36, zorder=3, label="Tekil seed koşuları (5 seed)",
    )

    sub_n = [
        r for r in summary_rows
        if r["experiment_type"] == "uniform" and int(r["bits"]) == 4 and abs(float(r["scale"]) - 0.01) < 1e-12
    ]
    sub_n.sort(key=lambda r: int(r["n_samples"]))
    ns = np.array([int(r["n_samples"]) for r in sub_n], dtype=np.float64)
    dev_mean = np.array([float(r["rel_mse_deviation_mean"]) * 100.0 for r in sub_n])

    ax1.plot(ns, dev_mean, "o-", color=BLUE, linewidth=2.2, markersize=7, zorder=4, label="5 seed ortalaması")
    # N=1000 noktasından başlayan teorik 1/sqrt(N) referans eğimi
    ref_line = dev_mean[0] * np.sqrt(ns[0] / ns)
    ax1.plot(ns, ref_line, "--", color=ORANGE, linewidth=1.8, label="Teorik O(1/√N) eğimi")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks(ns)
    ax1.set_xticklabels(["1.000", "10.000", "100.000"])
    ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax1.set_title("Örnek Sayısına (N) Göre Göreli MSE Sapması (s = 0.01)")
    ax1.set_xlabel("Örnek Sayısı (N)")
    ax1.set_ylabel("Göreli MSE Sapması (%)")
    ax1.legend(frameon=True, framealpha=0.92)

    # Sağ panel: farklı scale değerlerinde ampirik MSE'nin teorik s²/12 eğrisine oturuşu
    sub_s = [
        r for r in summary_rows
        if r["experiment_type"] == "uniform" and int(r["bits"]) == 4 and int(r["n_samples"]) == 100_000
    ]
    sub_s.sort(key=lambda r: float(r["scale"]))
    scales = np.array([float(r["scale"]) for r in sub_s])
    emp_mse = np.array([float(r["empirical_mse_mean"]) for r in sub_s])

    s_curve = np.linspace(scales[0] * 0.85, scales[-1] * 1.15, 200)
    ax2.plot(s_curve, (s_curve ** 2) / 12.0, "-", color=ORANGE, linewidth=2.2, label="Teorik s²/12")
    ax2.scatter(scales, emp_mse, color=BLUE, s=65, zorder=5, label="Ampirik Monte Carlo MSE (N=100k)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks(scales)
    ax2.set_xticklabels([f"{s:g}" for s in scales])
    # Log eksendeki otomatik ara etiketler 0.005 ile çakışmasın diye kapatıyoruz.
    ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax2.set_title("Scale (s) Değerine Göre Teorik ve Ampirik MSE")
    ax2.set_xlabel("Ölçek Parametresi (s)")
    ax2.set_ylabel("MSE")
    ax2.legend(frameon=True, framealpha=0.92)

    out_path = out_dir / "fig_a1_mc_convergence.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_a1_gaussian_clipping(summary_rows: list[dict[str, str]], out_dir: Path) -> Path:
    # Uniform ve Gaussian (σ=0.03, 0.10) koşullarında s²/12'den sapma ve kırpma oranını yan yana kıyaslıyoruz.
    def _find(exp_type: str, bits: int, sigma: str) -> dict[str, str]:
        for r in summary_rows:
            if (
                r["experiment_type"] == exp_type
                and int(r["bits"]) == bits
                and int(r["n_samples"]) == 100_000
                and abs(float(r["scale"]) - 0.01) < 1e-12
                and r["sigma"] == sigma
            ):
                return r
        raise KeyError(f"Missing summary row: {exp_type}, {bits}, {sigma}")

    entries = [
        ("Uniform\n4/8-bit", _find("uniform", 4, ""), BLUE),
        ("Gaussian\nσ=0.03 (8-bit)", _find("gaussian", 8, "0.03"), GREEN),
        ("Gaussian\nσ=0.03 (4-bit)", _find("gaussian", 4, "0.03"), ORANGE),
        ("Gaussian\nσ=0.10 (8-bit)", _find("gaussian", 8, "0.1"), GREEN),
        ("Gaussian\nσ=0.10 (4-bit)", _find("gaussian", 4, "0.1"), "#DC2626"),
    ]

    labels = [e[0] for e in entries]
    ratios = [float(e[1]["mse_to_theory_ratio_mean"]) for e in entries]
    ratio_stds = [float(e[1]["mse_to_theory_ratio_std"]) for e in entries]
    clips = [float(e[1]["clipped_code_rate_mean"]) * 100.0 for e in entries]
    colors = [e[2] for e in entries]

    x = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Sol: MSE / (s²/12) oranı (340x farkı görmek için log ölçek)
    bars1 = ax1.bar(x, ratios, yerr=ratio_stds, capsize=4, color=colors, alpha=0.88, width=0.58)
    ax1.axhline(1.0, color=SLATE, linestyle="--", linewidth=1.4, label="Teorik oran = 1.0 (s²/12)")
    ax1.set_yscale("log")
    ax1.set_ylim(0.5, 900)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.2)
    ax1.set_ylabel("MSE / (s²/12) Oranı (log ölçek)")
    ax1.set_title("Teoriden Sapma: Uniform vs Gaussian (s = 0.01)")
    ax1.legend(loc="upper left", frameon=True)
    for bar, val in zip(bars1, ratios):
        ax1.text(bar.get_x() + bar.get_width() / 2, val * 1.18, f"{val:.2f}x", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Sağ: kırpılan kod oranı (%)
    bars2 = ax2.bar(x, clips, color=colors, alpha=0.88, width=0.58)
    ax2.set_ylim(0, 54)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.2)
    ax2.set_ylabel("Kırpılan Kod Oranı — clipped_code_rate (%)")
    ax2.set_title("Kırpma (Clipping) Oranı Karşılaştırması (N = 100.000)")
    for bar, val in zip(bars2, clips):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"%{val:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    out_path = out_dir / "fig_a1_gaussian_clipping.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_a2_weight_reconstruction(out_dir: Path) -> Path:
    # Temsilci ilk katmanda (seed=0) 4-bit'in kaba basamakları ile 8-bit'in ince temsilini kıyaslıyoruz.
    extracted, _ = extract_selected_weights(allow_download=False)
    w = extracted[(0, "first")].astype(np.float64).ravel()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
    bins = np.linspace(w.min() - 1.0, w.max() + 1.0, 36)

    for ax, bits, color in ((ax1, 4, ORANGE), (ax2, 8, BLUE)):
        s0 = maxabs_scale(w, bits=bits)
        w_hat = reconstruct(quantize(w, bits=bits, scale=s0), scale=s0)
        mse = float(np.mean((w_hat - w) ** 2))

        ax.hist(w, bins=bins, alpha=0.50, color=SLATE, edgecolor="white", linewidth=0.4, label="Orijinal FP32 ağırlıklar")
        ax.hist(w_hat, bins=bins, alpha=0.65, color=color, edgecolor="white", linewidth=0.4, label=f"{bits}-bit reconstructed (s₀={s0:.3f})")
        ax.set_title(f"İlk Katman (seed=0) — {bits}-bit (MSE = {mse:.3e})")
        ax.set_xlabel("Ağırlık Değeri")
        ax.legend(loc="upper right", frameon=True, fontsize=9)

    ax1.set_ylabel("Ağırlık Sayısı (Frekans)")
    fig.suptitle("Deney A2: Orijinal ve Yeniden Oluşturulan Ağırlık Dağılımı (model.0.conv.weight, N = 432)", fontsize=12, fontweight="bold")

    out_path = out_dir / "fig_a2_weight_reconstruction.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_a2_bit_comparison(baseline_summary: list[dict[str, str]], out_dir: Path) -> Path:
    # 3 katmanda 4-bit ve 8-bit ham MSE (log) ile SQNR (dB) değerlerini 3-seed mean ± std olarak çiziyoruz.
    roles = ["first", "middle", "last"]
    role_labels = ["İlk Katman\n(model.0)", "Ortanca Katman\n(model.16...cv2)", "Son Katman\n(model.23.cv3.2.2)"]
    lookup = {(r["layer_role"], int(r["bits"])): r for r in baseline_summary}

    x = np.arange(len(roles))
    width = 0.34
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    # Sol: ham MSE (katman büyüklükleri çok farklı olduğu için log eksen)
    mse4 = [float(lookup[(role, 4)]["mse_mean"]) for role in roles]
    mse4_s = [float(lookup[(role, 4)]["mse_std"]) for role in roles]
    mse8 = [float(lookup[(role, 8)]["mse_mean"]) for role in roles]
    mse8_s = [float(lookup[(role, 8)]["mse_std"]) for role in roles]

    b1 = ax1.bar(x - width / 2, mse4, width, yerr=mse4_s, capsize=4, color=ORANGE, alpha=0.88, label="4-bit (max-abs)")
    b2 = ax1.bar(x + width / 2, mse8, width, yerr=mse8_s, capsize=4, color=BLUE, alpha=0.88, label="8-bit (max-abs)")
    ax1.set_yscale("log")
    ax1.set_ylim(5e-8, 3.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(role_labels)
    ax1.set_ylabel("MSE (log ölçek)")
    ax1.set_title("4-bit vs 8-bit Ham MSE (3 seed, mean ± std)")
    ax1.legend(frameon=True)
    for bars, vals in ((b1, mse4), (b2, mse8)):
        for bar, val in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, val * 1.35, f"{val:.1e}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    # Sağ: SQNR (dB) — 4-bit'ten 8-bit'e ~25 dB artış beklenir
    sq4 = [float(lookup[(role, 4)]["sqnr_db_mean"]) for role in roles]
    sq4_s = [float(lookup[(role, 4)]["sqnr_db_std"]) for role in roles]
    sq8 = [float(lookup[(role, 8)]["sqnr_db_mean"]) for role in roles]
    sq8_s = [float(lookup[(role, 8)]["sqnr_db_std"]) for role in roles]

    b3 = ax2.bar(x - width / 2, sq4, width, yerr=sq4_s, capsize=4, color=ORANGE, alpha=0.88, label="4-bit (max-abs)")
    b4 = ax2.bar(x + width / 2, sq8, width, yerr=sq8_s, capsize=4, color=BLUE, alpha=0.88, label="8-bit (max-abs)")
    ax2.set_ylim(0, 56)
    ax2.set_xticks(x)
    ax2.set_xticklabels(role_labels)
    ax2.set_ylabel("SQNR (dB) — Yüksek daha iyi")
    ax2.set_title("4-bit vs 8-bit SQNR (3 seed, mean ± std)")
    ax2.legend(loc="upper left", frameon=True)
    for bars, vals, stds in ((b3, sq4, sq4_s), (b4, sq8, sq8_s)):
        for bar, val, std in zip(bars, vals, stds):
            ax2.text(bar.get_x() + bar.get_width() / 2, val + std + 1.0, f"{val:.1f} dB", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    out_path = out_dir / "fig_a2_bit_comparison.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_a2_layer_normalized_error(baseline_summary: list[dict[str, str]], out_dir: Path) -> Path:
    # Katmanların ağırlık genlikleri 100 kat farklı olduğu için oransal kıyas adına göreli L2 çiziyoruz.
    roles = ["first", "middle", "last"]
    role_labels = [
        "İlk Katman\nmodel.0.conv.weight\n(max|w| ≈ 20.1)",
        "Ortanca Katman\nmodel.16.m.0.cv2\n(max|w| ≈ 2.07)",
        "Son Katman\nmodel.23.cv3.2.2\n(max|w| ≈ 0.17)",
    ]
    lookup = {(r["layer_role"], int(r["bits"])): r for r in baseline_summary}

    rel4 = [float(lookup[(role, 4)]["relative_L2_mean"]) * 100.0 for role in roles]
    rel4_s = [float(lookup[(role, 4)]["relative_L2_std"]) * 100.0 for role in roles]
    rel8 = [float(lookup[(role, 8)]["relative_L2_mean"]) * 100.0 for role in roles]
    rel8_s = [float(lookup[(role, 8)]["relative_L2_std"]) * 100.0 for role in roles]

    x = np.arange(len(roles))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.6, 4.8))

    b1 = ax.bar(x - width / 2, rel4, width, yerr=rel4_s, capsize=4, color=ORANGE, alpha=0.88, label="4-bit (max-abs)")
    b2 = ax.bar(x + width / 2, rel8, width, yerr=rel8_s, capsize=4, color=BLUE, alpha=0.88, label="8-bit (max-abs)")

    ax.set_ylim(0, 22)
    ax.set_xticks(x)
    ax.set_xticklabels(role_labels, fontsize=9.5)
    ax.set_ylabel("Göreli L2 Hatası — ||e||₂ / ||w||₂ (%)")
    ax.set_title("Deney A2: Katman Bazında Ölçekten Bağımsız Göreli L2 Hatası (3 seed, mean ± std)")
    ax.legend(frameon=True)

    for bars, vals, stds in ((b1, rel4, rel4_s), (b2, rel8, rel8_s)):
        for bar, val, std in zip(bars, vals, stds):
            ax.text(bar.get_x() + bar.get_width() / 2, val + std + 0.45, f"%{val:.2f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold")

    out_path = out_dir / "fig_a2_layer_normalized_error.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def generate_all_figures(results_dir: Path | None = None, figures_dir: Path | None = None) -> list[Path]:
    # Tüm A1 ve A2 grafiklerini tek çağrıda üretip dosya yollarını döndürüyoruz.
    r_dir = results_dir or RESULTS_DIR
    f_dir = figures_dir or FIGURES_DIR
    f_dir.mkdir(parents=True, exist_ok=True)

    mc_raw = _read_csv(r_dir / "monte_carlo.csv")
    mc_summary = _read_csv(r_dir / "monte_carlo_summary.csv")
    base_summary = _read_csv(r_dir / "weights_baseline_summary.csv")

    return [
        plot_a1_error_histogram(f_dir),
        plot_a1_mc_convergence(mc_raw, mc_summary, f_dir),
        plot_a1_gaussian_clipping(mc_summary, f_dir),
        plot_a2_weight_reconstruction(f_dir),
        plot_a2_bit_comparison(base_summary, f_dir),
        plot_a2_layer_normalized_error(base_summary, f_dir),
    ]


def main() -> None:
    paths = generate_all_figures()
    print(f"Generated {len(paths)} figures:")
    for p in paths:
        print(f"  {p}")


if __name__ == "__main__":
    main()
