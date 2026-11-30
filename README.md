# Numerical Analysis of Quantization Error and Scale Optimization

MAT353 Numerical Analysis term project (2026–2027 Fall, Istanbul Medeniyet University, Computer Engineering).  
**Team:** Enes Satıcı & Mertcan Gündoğan

This repository analyzes signed symmetric per-tensor uniform quantization (`4-bit` and `8-bit`) and numerical scale optimization (`Grid Search`, `Gradient Descent`, `Adam`) from scratch in NumPy, using real trained `YOLO26n` FP32 Conv weights from our public CV project (`Enes004/traffic-sign-edge-ai`).

## Repository Structure

```text
numerical-analysis-of-quantization/
├── src/
│   ├── config.py             # Pinned CV commit, SHA-256 checksums, locked layers & hyperparameters
│   ├── quantizer.py          # Shared quantization API & FP64 error metrics (Experiment A/B)
│   ├── extract_weights.py    # ONNX download/cache verification & Conv weight extraction
│   ├── monte_carlo.py        # Experiment A1: Uniform s²/12 + Gaussian/clipping control
│   ├── optimizers.py         # Experiment B: Grid Search, GD, and Adam in NumPy
│   └── experiments.py        # Full experiment runner producing results CSVs & figures
├── tests/
│   ├── test_quantizer.py     # Unit tests for quantizer & error metrics
│   └── test_optimizers.py    # Unit tests & finite-difference checks for optimizers
├── notebooks/
│   └── MAT353_quantization.ipynb  # Standalone Colab notebook (Run All + live demo)
├── models/                   # Local ONNX cache (gitignored; auto-fetched in Colab)
├── results/
│   └── figures/              # Generated CSV tables and publication figures
├── docs/
│   └── debug_log.md          # Real encountered bugs, root causes, and fixes
├── requirements.txt
└── pytest.ini
```

## Locked Experiment Contract (`src/config.py`)

- **Source models (pinned public commit):** `Enes004/traffic-sign-edge-ai` @ `b5cba4cdbb4120752fc082634dc7a7eee84a4910`
  - `models/yolo26n_img640_seed{0,1,2}_fp32.onnx` (`9,854,323` bytes each; SHA-256 verified in `src/config.py`).
  - Large `.onnx` binaries are gitignored in this repo and automatically fetched from the pinned raw GitHub URL when missing locally (e.g., in Google Colab).
- **Selected 4D Conv layers (graph order out of 102 Conv initializers, verified identical across all 3 seeds):**
  - **First (`idx = 0`):** `model.0.conv.weight` — shape `(16, 3, 3, 3)`, `432` params
  - **Middle (`idx = 102 // 2 = 51`):** `model.16.m.0.cv2.conv.weight` — shape `(16, 32, 1, 1)`, `512` params *(architectural twin of `idx = 50`, chosen deterministically via `len // 2`)*
  - **Last (`idx = 101`):** `model.23.cv3.2.2.weight` — shape `(3, 80, 1, 1)`, `240` params
- **Conditions:** `3 seeds × 3 layers × 2 bit widths (4-bit, 8-bit) = 18 conditions`.

## Shared Quantizer API (`src/quantizer.py`)

Both Experiment A and Experiment B use the exact same contract (FP64 internal arithmetic, `np.rint` nearest ties-to-even, `int8` integer codes):

```python
quantize(weights, bits, scale) -> np.ndarray        # int8 codes in [-Q, Q], Q = 2^(bits-1) - 1
reconstruct(codes, scale) -> np.ndarray             # float64 reconstructed weights: scale * codes
maxabs_scale(weights, bits) -> float                # max(|weights|) / Q (positive default if all-zero)
error_metrics(weights, reconstructed) -> dict       # MSE, MAE, RMSE, relative_L2, SQNR_dB, etc.
objective(weights, bits, scale) -> float            # FP64 reconstruction MSE J(s)
```

## Quick Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
pytest -q
```
