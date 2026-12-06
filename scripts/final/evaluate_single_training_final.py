#!/usr/bin/env python3
"""Run the frozen validation-gated Final protocol for one trained checkpoint."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analysis import c2mpb_all_checkpoint_inference as base  # noqa: E402
from scripts.final import evaluate_no_lreal_global_final as final_eval  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--gpu-label", default="0")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=base.DEFAULT_SEED)
    parser.add_argument("--kmeans-seed", type=int, default=base.DEFAULT_KMEANS_SEED)
    parser.add_argument(
        "--bootstrap-samples", type=int, default=final_eval.BOOTSTRAP_SAMPLES
    )
    parser.add_argument(
        "--bootstrap-seed", type=int, default=final_eval.BOOTSTRAP_SEED
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def setting_name(cfg):
    missing = cfg.dataset.missing_params
    missing_type = str(missing.TYPE).lower()
    ratio_code = int(round(float(missing.RATIO) * 10.0))
    return f"{missing_type}_r{ratio_code:02d}"


def safe_slug(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def build_task(args):
    checkpoint = args.checkpoint.expanduser().resolve()
    config = args.config.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not config.is_file():
        raise FileNotFoundError(config)

    cfg = OmegaConf.load(config)
    OmegaConf.resolve(cfg)
    dataset = str(cfg.dataset.NAME).lower()
    setting = setting_name(cfg)
    retrieval = cfg.model.get("retrieval_completion", {})
    l_real_weight = final_eval.configured_l_real_weight(cfg)
    task_slug = f"001_{safe_slug(dataset)}_{safe_slug(setting)}"
    return {
        "task_index": 1,
        "task_slug": task_slug,
        "setting_id": f"{dataset}/{setting}",
        "dataset": dataset,
        "setting": setting,
        "metric": str(cfg.test.METRIC),
        "num_classes": int(cfg.dataset.NUM_CLASSES),
        "multi_label": bool(cfg.dataset.MULTI_LABEL),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": base.sha256_file(checkpoint),
        "config": str(config),
        "config_sha256": base.sha256_file(config),
        "prototype_mode": str(retrieval.get("PROTOTYPE_MODE", "")),
        "num_prototypes_per_class": int(
            retrieval.get("NUM_PROTOTYPES_PER_CLASS", 0)
        ),
        "top_k": int(retrieval.get("TOP_K", 0)),
        "temperature": float(retrieval.get("TEMPERATURE", 0.0)),
        "saved_training_bank_candidate": str(
            checkpoint.parent / "prototype_bank.pt"
        ),
        "saved_training_bank_exists": (
            checkpoint.parent / "prototype_bank.pt"
        ).is_file(),
        "setting_output_dir": str(
            (args.output_root / "settings" / task_slug).resolve()
        ),
        "l_real_enabled": l_real_weight > 0.0,
        "l_real_weight": l_real_weight,
    }


def main():
    args = parse_args()
    args.output_root = args.output_root.expanduser().resolve()
    task = build_task(args)
    manifest = pd.DataFrame([task])
    args.output_root.mkdir(parents=True, exist_ok=True)
    base.atomic_csv(args.output_root / "checkpoint_manifest.csv", manifest)
    if args.dry_run:
        print(json.dumps(task, indent=2, sort_keys=True))
        print(
            "Protocol: train-split bank -> validation alpha/rho and paired-bootstrap "
            "gate -> frozen Main/Global choice -> one test evaluation"
        )
        return

    exit_code = final_eval.run_one(task, args)
    if exit_code != 0:
        raise SystemExit(exit_code)
    final_eval.summarize(args.output_root, manifest)
    result_path = Path(task["setting_output_dir"]) / "result.json"
    result = json.loads(result_path.read_text())
    print(
        "FINAL_PREDICTION "
        f"Main={result['test_main_metric']:.6f} "
        f"RawGlobal={result['test_global_metric']:.6f} "
        f"Final={result['test_final_metric']:.6f} "
        f"Choice={result['selected_configuration']['final_choice']}"
    )


if __name__ == "__main__":
    main()
