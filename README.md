# Numerical Analysis of Quantization Error and Scale Optimization

**Course:** MAT353 Numerical Analysis (2026–2027 Fall · Istanbul Medeniyet University · Computer Engineering)  
**Team:** Enes Satıcı & Mertcan Gündoğan

This project investigates the numerical mathematics of **signed symmetric per-tensor uniform quantization** (`4-bit` and `8-bit`) and **scale parameter optimization** (`Grid Search`, `Gradient Descent`, and `Adam` implemented from scratch in NumPy), using real FP32 Conv weight tensors extracted from our trained `YOLO26n` traffic-sign detection models (`Enes004/traffic-sign-edge-ai`).

> **Scope note:** No model retraining, Raspberry Pi benchmarking, or INT4 hardware deployment is performed here. In our prior CV project (`traffic-sign-edge-ai`), ONNX Runtime applied black-box per-channel INT8 weight + UINT8 activation QDQ quantization. Here we open that black box in controlled per-tensor floating-point reconstruction simulations to study quantization error and scale optimization mathematically.

---

## Experiments Overview

| Experiment | Owner | Goal | Output Files |
| :--- | :--- | :--- | :--- |
| **A1 — Monte Carlo** | Mertcan | Verify theoretical $E[e^2] = s^2/12$ on `Uniform(-6.5s, 6.5s)` (`s ∈ {0.005, 0.01, 0.02}`, `N ∈ {10³, 10⁴, 10⁵}`, 5 RNG seeds) + Gaussian (`σ ∈ {0.03, 0.10}`, `s = 0.01`) clipping control | `results/monte_carlo.csv`, figures |
| **A2 — YOLO26n Baseline** | Mertcan | Measure `max-abs` baseline quantization error (`MSE, MAE, RMSE, relative L2, SQNR, clipped-code rate`) across `3 seeds × 3 layers × 2 bit widths = 18 conditions` | `results/weights_manifest.csv`, `results/weights_baseline.csv`, figures |
| **B — Scale Optimization** | Enes | Minimize reconstruction MSE $J(s)$ over the exact same `18 conditions` using `Grid Search` (201 candidates), `Gradient Descent`, and `Adam` (log-scale $s = s_0 e^t$, 3 starts, fixed 100 updates, separate synthetic pilot for LR selection) | `results/pilot_config.json`, `results/optimization.csv`, `results/convergence.csv`, figures |

---

## Locked Model Source & Selected Conv Layers (`src/config.py`)

### 1. Pinned Source Models
- **Public CV repository:** [`Enes004/traffic-sign-edge-ai`](https://github.com/Enes004/traffic-sign-edge-ai)
- **Pinned commit:** `b5cba4cdbb4120752fc082634dc7a7eee84a4910`
- **Files (9,854,323 bytes each, verified non-LFS HTTP 200 raw downloads):**
  - `models/yolo26n_img640_seed0_fp32.onnx` — SHA-256: `e39e4f35eff7a4574bc074ea33811773917f5a50013d5f448f7a6939914aaab8`
  - `models/yolo26n_img640_seed1_fp32.onnx` — SHA-256: `7a4fa1e6fd7105470fff6f4c1f5790a132f5db46556a32f1418f974ab72971e4`
  - `models/yolo26n_img640_seed2_fp32.onnx` — SHA-256: `d612380afefb54f5dbdbe859fd4da08ddc2a9dc7ba5240b74493a64b2db0b82f`
- Local copies under `models/*.onnx` are **gitignored** so 30 MB of binaries are not committed twice; `src/extract_weights.py` and the Colab notebook auto-download from the pinned commit URL and verify byte size + SHA-256 when not cached locally.

### 2. Selected Conv Weight Tensors (Identified by Exact ONNX Tensor Name)
In every seed (`seed0`, `seed1`, `seed2`), traversing ONNX graph nodes in topological order and collecting unique 4D `Conv` weight initializers (`op_type == "Conv"`, `len(dims) == 4`) yields **102 Conv weight tensors** with identical names and shapes across all three seeds.

We evaluate **three layers** (first, middle, last) — **always referenced by exact ONNX weight tensor name** (never ambiguous 0-based vs. 1-based numbering):

| Role | Exact ONNX Weight Tensor Name | ONNX Conv Node Name | Python Index (0-based) | Rank (1-based) | Shape | Params |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **First** | `model.0.conv.weight` | `/model.0/conv/Conv` | `0` | `#1` | `(16, 3, 3, 3)` | `432` |
| **Middle** | `model.16.m.0.cv2.conv.weight` | `/model.16/m.0/cv2/conv/Conv` | `51` | `#52` | `(16, 32, 1, 1)` | `512` |
| **Last** | `model.23.cv3.2.2.weight` | `/model.23/cv3.2/cv3.2.2/Conv` | `101` | `#102` | `(3, 80, 1, 1)` | `240` |

**Why `model.16.m.0.cv2.conv.weight` for the middle layer (selection without outcome bias):**  
Because `102` is even, the two center candidates in graph order are `conv_names[50]` (`model.16.m.0.cv1.conv.weight`, 1-based `#51`) and `conv_names[51]` (`model.16.m.0.cv2.conv.weight`, 1-based `#52`). Both are architectural twins inside the exact same block (`model.16.m.0`) with identical shape `(16, 32, 1, 1)` and `512` parameters. We deterministically select `conv_names[len(conv_names) // 2]` (`index = 51`, exact tensor `model.16.m.0.cv2.conv.weight`) without inspecting quantization errors.

**Total experimental conditions:** `3 seeds (0, 1, 2) × 3 layers × 2 bit widths (4-bit, 8-bit) = 18 conditions`.

---

## Shared Quantizer API Contract (`src/quantizer.py`)

Both Experiment A and Experiment B share the exact same single source of truth in `src/quantizer.py` (FP64 internal arithmetic, `np.rint` nearest ties-to-even, `int8` integer codes in `[-Q, Q]` where $Q = 2^{b-1} - 1$):

```python
quantize(weights, bits, scale) -> np.ndarray        # int8 codes in [-Q, Q] (4-bit: [-7, 7], 8-bit: [-127, 127])
reconstruct(codes, scale) -> np.ndarray             # float64 reconstructed weights: scale * codes
maxabs_scale(weights, bits) -> float                # max(|weights|) / Q (positive fallback if all-zero)
error_metrics(weights, reconstructed) -> dict       # MSE, MAE, RMSE, relative_L2, SQNR_dB, etc.
objective(weights, bits, scale) -> float            # FP64 reconstruction MSE J(s)
```

> **Note for parallel development:** Temporary notebook prototypes may mirror this contract during initial exploration, but all final CSV results, figures, tests, and the submission Colab notebook must import and execute the single shared `src/quantizer.py` module.

---

## Repository Structure

```text
numerical-analysis-of-quantization/
├── src/
│   ├── config.py                  # Locked CV commit, SHA-256s, exact layer names & parameters
│   ├── quantizer.py               # Shared quantization API & FP64 error metrics
│   ├── extract_weights.py         # ONNX download/cache verification & Conv weight extraction
│   ├── monte_carlo.py             # Experiment A1: Uniform s²/12 + Gaussian/clipping control
│   ├── optimizers.py              # Experiment B: Grid Search, GD, and Adam in NumPy
│   └── experiments.py             # Reproducible experiment runner for all CSVs & figures
├── tests/
│   ├── test_quantizer.py          # Unit tests for quantizer & metrics
│   └── test_optimizers.py         # Unit tests & central finite-difference checks
├── notebooks/
│   └── MAT353_quantization.ipynb  # Standalone Colab submission notebook (Run All + 3-min demo)
├── models/                        # Local ONNX cache (gitignored; auto-fetched in Colab)
├── results/
│   └── figures/                   # Generated CSV tables and figures
├── docs/
│   └── debug_log.md               # Real encountered bugs, root causes, and regression tests
├── requirements.txt
└── pytest.ini
```

---

## Quick Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
pytest -q
```
