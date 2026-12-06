#!/usr/bin/env python3
"""Verify the public PaCoLA package structure and fixed reproduction assets."""

from __future__ import annotations

import re
from pathlib import Path

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("food101", "hatememes", "mmimdb")
PATTERNS = ("text", "image", "both")
RATIOS = ("0.5", "0.7", "0.9")
SPLITS = ("train", "val", "test")


def expected_config_names() -> set[str]:
    return {
        f"{dataset}_{pattern}_r{ratio_code}.yaml"
        for dataset in DATASETS
        for pattern in PATTERNS
        for ratio_code in ("05", "07", "09")
    }


def expected_mask_paths() -> set[Path]:
    return {
        Path("assets")
        / "missing_tables"
        / dataset
        / f"{dataset}_split{split}_missing_{pattern}_{ratio}.pt"
        for dataset in DATASETS
        for split in SPLITS
        for pattern in PATTERNS
        for ratio in RATIOS
    }


def check_configs() -> int:
    config_dir = ROOT / "configs" / "reproduction"
    expected = expected_config_names()
    actual = {path.name for path in config_dir.glob("*.yaml")}

    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise RuntimeError(
            f"Reproduction configuration mismatch: missing={missing}, extra={extra}"
        )

    name_pattern = re.compile(
        r"^(food101|hatememes|mmimdb)_(text|image|both)_r(05|07|09)\.yaml$"
    )
    ratio_lookup = {"05": 0.5, "07": 0.7, "09": 0.9}

    for filename in sorted(expected):
        match = name_pattern.match(filename)
        if match is None:
            raise RuntimeError(f"Unexpected configuration name: {filename}")

        dataset_name, missing_type, ratio_code = match.groups()
        path = config_dir / filename
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))

        if not isinstance(payload, dict):
            raise RuntimeError(f"Invalid YAML root in {filename}")

        dataset_cfg = payload.get("dataset", {})
        missing_cfg = dataset_cfg.get("missing_params", {})

        if str(dataset_cfg.get("NAME", "")).lower() != dataset_name:
            raise RuntimeError(f"Dataset name mismatch in {filename}")
        if str(missing_cfg.get("TYPE", "")).lower() != missing_type:
            raise RuntimeError(f"Missingness type mismatch in {filename}")
        if float(missing_cfg.get("RATIO", -1)) != ratio_lookup[ratio_code]:
            raise RuntimeError(f"Missingness ratio mismatch in {filename}")
        if "SEED" not in payload:
            raise RuntimeError(f"Random seed is not specified in {filename}")

    return len(actual)


def check_masks() -> int:
    mask_root = ROOT / "assets" / "missing_tables"
    expected = expected_mask_paths()
    actual = {
        path.relative_to(ROOT)
        for path in mask_root.rglob("*.pt")
    }

    if actual != expected:
        missing = sorted(str(path) for path in expected - actual)
        extra = sorted(str(path) for path in actual - expected)
        raise RuntimeError(f"Fixed-mask mismatch: missing={missing}, extra={extra}")

    allowed_by_pattern = {
        "text": {0, 1},
        "image": {0, 2},
        "both": {0, 1, 2},
    }

    for relative_path in sorted(expected):
        path = ROOT / relative_path
        values = torch.load(path, map_location="cpu", weights_only=True)

        if not isinstance(values, torch.Tensor):
            raise RuntimeError(f"Mask is not a tensor: {relative_path}")
        if values.ndim != 1 or values.numel() == 0:
            raise RuntimeError(f"Mask must be a non-empty 1-D tensor: {relative_path}")
        if not torch.isfinite(values).all():
            raise RuntimeError(f"Mask contains non-finite values: {relative_path}")
        if not torch.equal(values, values.round()):
            raise RuntimeError(f"Mask contains non-integer values: {relative_path}")

        observed = set(values.to(torch.int64).unique().tolist())
        pattern = relative_path.name.split("_missing_", 1)[1].rsplit("_", 1)[0]
        if not observed.issubset(allowed_by_pattern[pattern]):
            raise RuntimeError(
                f"Invalid mask values {sorted(observed)} in {relative_path}"
            )

    return len(actual)


def check_required_files() -> int:
    required = (
        "README.md",
        "DATA.md",
        "LICENSE",
        "requirements.txt",
        "environment.yml",
        "pyproject.toml",
        "configs/config.yaml",
        "src/main.py",
        "src/utils/preprocess.py",
        "scripts/preprocess.sh",
        "scripts/train_and_evaluate.sh",
        "tests/test_l_real_configurable.py",
    )
    missing = [name for name in required if not (ROOT / name).is_file()]
    if missing:
        raise RuntimeError(f"Required public-release files are missing: {missing}")
    return len(required)


def main() -> None:
    config_count = check_configs()
    mask_count = check_masks()
    required_count = check_required_files()

    print("PaCoLA public-release integrity check: PASS")
    print(f"Reproduction configurations: {config_count}")
    print(f"Fixed missing-modality masks: {mask_count}")
    print(f"Required release files: {required_count}")
    print("No checkpoint or experimental-result manifest is required.")


if __name__ == "__main__":
    main()
