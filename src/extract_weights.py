"""Extract and verify selected YOLO26n Conv weights from FP32 ONNX models.

Reads cached ONNX files under models/ or downloads them from the pinned public
CV repository commit (verified by byte size and SHA-256).
"""

from __future__ import annotations

import csv
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

from src.config import (
    EXPECTED_CONV_COUNT,
    MODEL_SPECS,
    RESULTS_DIR,
    SELECTED_LAYERS,
    ModelSpec,
)


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model_file(spec: ModelSpec, allow_download: bool = True) -> Path:
    """Return verified local ONNX path, downloading from pinned commit if missing."""
    path = spec.local_path
    path.parent.mkdir(parents=True, exist_ok=True)

    if not path.is_file():
        if not allow_download:
            raise FileNotFoundError(f"Missing model file (download disabled): {path}")
        tmp_path = path.with_suffix(".onnx.tmp")
        urllib.request.urlretrieve(spec.raw_url, tmp_path)
        tmp_path.replace(path)

    # Guard against truncated downloads, HTML error pages, or Git LFS pointers
    actual_size = path.stat().st_size
    if actual_size != spec.size_bytes:
        raise ValueError(
            f"{path.name}: expected {spec.size_bytes} bytes, got {actual_size}"
        )

    actual_sha = file_sha256(path)
    if actual_sha != spec.sha256:
        raise ValueError(
            f"{path.name}: SHA-256 mismatch (expected {spec.sha256}, got {actual_sha})"
        )

    return path


def list_conv_weights(model_path: Path) -> list[tuple[str, str, np.ndarray]]:
    """Return 4D Conv weights in ONNX graph order as (node_name, weight_name, array)."""
    model = onnx.load(str(model_path))
    initializers = {init.name: init for init in model.graph.initializer}

    convs: list[tuple[str, str, np.ndarray]] = []
    seen_weights: set[str] = set()

    for node in model.graph.node:
        if node.op_type != "Conv" or len(node.input) < 2:
            continue
        weight_name = node.input[1]
        if weight_name in seen_weights or weight_name not in initializers:
            continue
        tensor = initializers[weight_name]
        if len(tensor.dims) != 4:
            continue

        seen_weights.add(weight_name)
        arr = numpy_helper.to_array(tensor)
        convs.append((node.name, weight_name, arr))

    return convs


def extract_selected_weights(
    allow_download: bool = True,
) -> tuple[dict[tuple[int, str], np.ndarray], list[dict[str, object]]]:
    """Extract the 3 locked Conv layers across all 3 seeds and build manifest rows."""
    extracted: dict[tuple[int, str], np.ndarray] = {}
    manifest_rows: list[dict[str, object]] = []

    for spec in MODEL_SPECS:
        model_path = ensure_model_file(spec, allow_download=allow_download)
        convs = list_conv_weights(model_path)

        if len(convs) != EXPECTED_CONV_COUNT:
            raise ValueError(
                f"{model_path.name}: expected {EXPECTED_CONV_COUNT} Conv layers, got {len(convs)}"
            )

        for role, expected in SELECTED_LAYERS.items():
            idx = int(expected["index"])
            node_name, weight_name, arr = convs[idx]

            # Cross-check exact tensor name, node name, and shape across every seed
            if weight_name != expected["weight_name"]:
                raise ValueError(
                    f"seed={spec.seed} {role}: expected {expected['weight_name']}, got {weight_name}"
                )
            if node_name != expected["node_name"]:
                raise ValueError(
                    f"seed={spec.seed} {role}: expected node {expected['node_name']}, got {node_name}"
                )
            if arr.shape != expected["shape"]:
                raise ValueError(
                    f"seed={spec.seed} {role}: expected shape {expected['shape']}, got {arr.shape}"
                )

            extracted[(spec.seed, role)] = arr
            w64 = arr.astype(np.float64)

            manifest_rows.append(
                {
                    "seed": spec.seed,
                    "layer_role": role,
                    "conv_index": idx,
                    "one_based_rank": idx + 1,
                    "weight_name": weight_name,
                    "node_name": node_name,
                    "shape": "x".join(str(d) for d in arr.shape),
                    "num_params": int(arr.size),
                    "source_dtype": str(arr.dtype),
                    "min": float(np.min(w64)),
                    "max": float(np.max(w64)),
                    "mean": float(np.mean(w64)),
                    "std": float(np.std(w64, ddof=0)),
                    "max_abs": float(np.max(np.abs(w64))),
                    "model_file": spec.filename,
                    "model_sha256": spec.sha256,
                }
            )

    return extracted, manifest_rows


def write_manifest_csv(
    manifest_rows: list[dict[str, object]],
    output_path: Path | None = None,
) -> Path:
    """Save extracted layer metadata to results/weights_manifest.csv."""
    out = output_path or (RESULTS_DIR / "weights_manifest.csv")
    out.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(manifest_rows[0].keys())
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)
    return out


def main() -> None:
    """Verify all 3 ONNX models, extract 9 weight tensors, and write manifest CSV."""
    extracted, rows = extract_selected_weights(allow_download=True)
    out_path = write_manifest_csv(rows)
    print(f"Verified {len(MODEL_SPECS)} models and extracted {len(extracted)} Conv tensors.")
    print(f"Saved manifest: {out_path}")
    for row in rows:
        print(
            f"  seed={row['seed']} {row['layer_role']:6s} | {row['weight_name']:28s} "
            f"| shape={row['shape']:10s} | N={row['num_params']:3d} "
            f"| min={row['min']:+.4f} max={row['max']:+.4f} std={row['std']:.4f}"
        )


if __name__ == "__main__":
    main()
