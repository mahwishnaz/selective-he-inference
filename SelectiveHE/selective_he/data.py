"""Dataset acquisition and fixed train/development/validation/test roles.

Official test rows never enter the three-way split. Downloaded archives are
read in memory (no archive extraction), hashed, and range-validated. The raw
benchmark archives distributed with this starter retain their original bytes.
"""
from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

DATASETS = {
    "pendigits": {
        "url": "https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip",
        "train": "pendigits.tra", "test": "pendigits.tes", "features": 16,
        "raw_max": 100, "offset": 50, "scale": 64,
        "preprocess_id": "pendigits-center50-div64-v1",
        "citation": "Alpaydin, E. & Alimoglu, F. (1996). Pen-Based Recognition of Handwritten Digits. UCI. DOI:10.24432/C5MG6K.",
    },
    "optdigits": {
        "url": "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip",
        "train": "optdigits.tra", "test": "optdigits.tes", "features": 64,
        "raw_max": 16, "offset": 0, "scale": 16,
        "preprocess_id": "optdigits-div16-v1",
        "citation": "Alpaydin, E. & Kaynak, C. (1998). Optical Recognition of Handwritten Digits. UCI. DOI:10.24432/C50P49.",
    },
}


def download_archive(name: str, destination: str | Path) -> dict:
    """Download one official archive; atomic write; do not bypass TLS checking."""
    info = DATASETS[name]
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(info["url"], headers={"User-Agent": "SelectiveHE-research-starter/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read(32 * 1024 * 1024 + 1)
    if len(payload) > 32 * 1024 * 1024:
        raise ValueError("Dataset archive exceeds the expected 32 MiB limit")
    # Validate archive format before replacing the destination.
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        if info["train"] not in archive.namelist() or info["test"] not in archive.namelist():
            raise ValueError("Official train/test members were not present")
    temporary = destination.with_suffix(destination.suffix + ".part")
    temporary.write_bytes(payload)
    temporary.replace(destination)
    return {"dataset": name, "url": info["url"], "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}


def _read_member(archive: zipfile.ZipFile, member: str, info: dict):
    table = np.loadtxt(io.BytesIO(archive.read(member)), delimiter=",", dtype=np.float64)
    if table.ndim != 2 or table.shape[1] != info["features"] + 1:
        raise ValueError(f"Unexpected shape in {member}: {table.shape}")
    if not np.isfinite(table).all() or not np.equal(table, np.rint(table)).all():
        raise ValueError("Raw UCI values must be finite integers")
    raw, labels = table[:, :-1], table[:, -1].astype(np.int64)
    if (raw < 0).any() or (raw > info["raw_max"]).any() or (labels < 0).any() or (labels > 9).any():
        raise ValueError("Raw dataset range or label validation failed")
    x = (raw - info["offset"]) / info["scale"]
    return x, labels


def stratified_roles(labels, seed: int = 42):
    """70/15/remaining percent within the ORIGINAL TRAIN partition only."""
    rng = np.random.default_rng(seed)
    roles = {"train": [], "dev": [], "val": []}
    for label in np.unique(labels):
        ids = np.flatnonzero(labels == label)
        rng.shuffle(ids)
        a, b = int(len(ids) * 0.70), int(len(ids) * 0.15)
        roles["train"].extend(ids[:a].tolist())
        roles["dev"].extend(ids[a:a+b].tolist())
        roles["val"].extend(ids[a+b:].tolist())
    for name in roles:
        roles[name] = np.array(sorted(roles[name]), dtype=np.int64)
    merged = np.concatenate(list(roles.values()))
    if len(merged) != len(labels) or len(np.unique(merged)) != len(labels):
        raise AssertionError("Role indices must partition the original train rows")
    return roles


def prepare_uci(name: str, archive_path: str | Path, output_dir: str | Path, seed: int = 42) -> dict:
    info = DATASETS[name]
    archive_path, output_dir = Path(archive_path), Path(output_dir)
    payload = archive_path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        x, y = _read_member(archive, info["train"], info)
        xt, yt = _read_member(archive, info["test"], info)
    roles = stratified_roles(y, seed)
    arrays = {f"x_{r}": x[idx] for r, idx in roles.items()}
    arrays.update({f"y_{r}": y[idx] for r, idx in roles.items()})
    arrays.update({f"original_train_index_{r}": idx for r, idx in roles.items()})
    arrays.update(x_test=xt, y_test=yt, original_test_index=np.arange(len(yt)))
    lower = (0 - info["offset"]) / info["scale"]
    upper = (info["raw_max"] - info["offset"]) / info["scale"]
    manifest = {
        "schema": "selective-he/dataset-v1", "name": name, "seed": seed,
        "source": info["url"], "citation": info["citation"], "license": "CC BY 4.0",
        "archive_sha256": hashlib.sha256(payload).hexdigest(),
        "official_train_member": info["train"], "official_test_member": info["test"],
        "original_train_rows": len(y), "official_test_rows": len(yt),
        "role_counts": {r: len(arrays[f"y_{r}"]) for r in ["train", "dev", "val", "test"]},
        "preprocess_id": info["preprocess_id"], "preprocess": {"subtract": info["offset"], "divide": info["scale"]},
        "lower": [lower] * info["features"], "upper": [upper] * info["features"],
        "class_labels": [str(i) for i in range(10)],
        "within_train_split": "class-stratified rows; per-row writer IDs unavailable in processed files",
        "test_rule": "official test untouched by train/dev/val role construction",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "dataset.npz", **arrays)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def prepare_synthetic(output_dir: str | Path, seed=42, n_train=1200, n_test=400) -> dict:
    """Nonlinear three-class synthetic task; generated and dyadically quantized."""
    if n_train < 30 or n_test < 1:
        raise ValueError("Synthetic dataset is too small")
    rng = np.random.default_rng(seed)
    x = np.rint(rng.uniform(-1, 1, (n_train + n_test, 2)) * 256) / 256
    task_scores = np.column_stack((x[:, 0] + 0.4*x[:, 1], -x[:, 0] + 0.4*x[:, 1], -0.7*x[:, 1] + 0.2*np.cos(3*x[:, 0])))
    y = np.argmax(task_scores, axis=1)
    roles = stratified_roles(y[:n_train], seed + 1)
    arrays = {f"x_{r}": x[idx] for r, idx in roles.items()}
    arrays.update({f"y_{r}": y[idx] for r, idx in roles.items()})
    arrays.update({f"original_train_index_{r}": idx for r, idx in roles.items()})
    arrays.update(x_test=x[n_train:], y_test=y[n_train:], original_test_index=np.arange(n_test))
    manifest = {"schema": "selective-he/dataset-v1", "name": "synthetic", "seed": seed,
        "source": "generated by selective_he.data.prepare_synthetic", "preprocess_id": "synthetic-dyadic256-v1",
        "lower": [-1.0, -1.0], "upper": [1.0, 1.0], "class_labels": ["0", "1", "2"],
        "original_train_rows": n_train, "official_test_rows": n_test,
        "role_counts": {r: len(arrays[f"y_{r}"]) for r in ["train", "dev", "val", "test"]},
        "test_rule": "separate generated test sample; not a real-world benchmark"}
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "dataset.npz", **arrays)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_role(directory: str | Path, role: str):
    if role not in {"train", "dev", "val", "test"}:
        raise ValueError("Unknown dataset role")
    directory = Path(directory)
    with np.load(directory / "dataset.npz", allow_pickle=False) as data:
        x, y = data[f"x_{role}"].copy(), data[f"y_{role}"].copy()
    return x, y, json.loads((directory / "manifest.json").read_text())
