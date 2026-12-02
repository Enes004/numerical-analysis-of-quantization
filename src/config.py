"""Deney A ve Deney B'nin ortak kullandığı sabitler ve model referansları."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Repo içi klasör yolları
REPO_ROOT: Path = Path(__file__).resolve().parents[1]
MODELS_DIR: Path = REPO_ROOT / "models"
RESULTS_DIR: Path = REPO_ROOT / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
DOCS_DIR: Path = REPO_ROOT / "docs"

# Önceki CV reposundaki sabit commit referansı (o repoda hiç değişiklik yapmıyoruz)
CV_REPO_SLUG: str = "Enes004/traffic-sign-edge-ai"
CV_REPO_COMMIT: str = "b5cba4cdbb4120752fc082634dc7a7eee84a4910"
CV_RAW_BASE_URL: str = (
    f"https://raw.githubusercontent.com/{CV_REPO_SLUG}/{CV_REPO_COMMIT}"
)


@dataclass(frozen=True)
class ModelSpec:
    # Her FP32 YOLO26n ONNX modelinin dosya boyutu ve SHA-256 doğrulama bilgisi
    seed: int
    filename: str
    size_bytes: int
    sha256: str

    @property
    def raw_url(self) -> str:
        # Colab'da yerelde yoksa sabit commit'ten doğrudan indirmek için ham URL
        return f"{CV_RAW_BASE_URL}/models/{self.filename}"

    @property
    def local_path(self) -> Path:
        return MODELS_DIR / self.filename


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        seed=0,
        filename="yolo26n_img640_seed0_fp32.onnx",
        size_bytes=9_854_323,
        sha256="e39e4f35eff7a4574bc074ea33811773917f5a50013d5f448f7a6939914aaab8",
    ),
    ModelSpec(
        seed=1,
        filename="yolo26n_img640_seed1_fp32.onnx",
        size_bytes=9_854_323,
        sha256="7a4fa1e6fd7105470fff6f4c1f5790a132f5db46556a32f1418f974ab72971e4",
    ),
    ModelSpec(
        seed=2,
        filename="yolo26n_img640_seed2_fp32.onnx",
        size_bytes=9_854_323,
        sha256="d612380afefb54f5dbdbe859fd4da08ddc2a9dc7ba5240b74493a64b2db0b82f",
    ),
)

# Graf sırasındaki 102 tane 4D Conv katmanından sonuçlara bakmadan üç tanesini seçiyoruz:
# ilk = 0, ortanca = 102 // 2 = 51 (50 ile aynı blokta ikiz katman), son = 101.
# Sıra numarası karışmasın diye tam ONNX tensor adlarını da kilitliyoruz.
EXPECTED_CONV_COUNT: int = 102
SELECTED_LAYERS: dict[str, dict[str, object]] = {
    "first": {
        "index": 0,
        "one_based_rank": 1,
        "node_name": "/model.0/conv/Conv",
        "weight_name": "model.0.conv.weight",
        "shape": (16, 3, 3, 3),
        "num_params": 432,
    },
    "middle": {
        "index": 51,
        "one_based_rank": 52,
        "node_name": "/model.16/m.0/cv2/conv/Conv",
        "weight_name": "model.16.m.0.cv2.conv.weight",
        "shape": (16, 32, 1, 1),
        "num_params": 512,
    },
    "last": {
        "index": 101,
        "one_based_rank": 102,
        "node_name": "/model.23/cv3.2/cv3.2.2/Conv",
        "weight_name": "model.23.cv3.2.2.weight",
        "shape": (3, 80, 1, 1),
        "num_params": 240,
    },
}

# Ortak bit genişlikleri ve eğitim tohumları (3 seed x 3 katman x 2 bit = 18 koşul)
BIT_WIDTHS: tuple[int, ...] = (4, 8)
MODEL_SEEDS: tuple[int, ...] = (0, 1, 2)

# Deney A1: Monte Carlo (uniform) ve Gaussian/clipping kontrol ayarları
MC_SCALES: tuple[float, ...] = (0.005, 0.01, 0.02)
MC_SAMPLE_SIZES: tuple[int, ...] = (1_000, 10_000, 100_000)
MC_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
MC_GAUSSIAN_SCALE: float = 0.01
MC_GAUSSIAN_SIGMAS: tuple[float, ...] = (0.03, 0.10)
MC_GAUSSIAN_N: int = 100_000

# Deney B: Grid Search, GD ve Adam ortak arama sınırları ve hiperparametreleri
OPT_SCALE_RATIO_MIN: float = 0.05
OPT_SCALE_RATIO_MAX: float = 1.50
OPT_GRID_CANDIDATES: int = 201
OPT_START_RATIOS: tuple[float, ...] = (0.25, 0.65, 1.0)
OPT_FIXED_UPDATES: int = 100  # t=0 başlangıcı dahil 101 kayıt noktası
PILOT_GD_LRS: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
PILOT_ADAM_LRS: tuple[float, ...] = (0.005, 0.02, 0.05)
ADAM_BETA1: float = 0.9
ADAM_BETA2: float = 0.999
ADAM_EPS: float = 1e-8
