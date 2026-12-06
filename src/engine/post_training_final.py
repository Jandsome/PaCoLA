"""Bridge a completed training run to the canonical Final evaluator."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from loguru import logger


ROOT = Path(__file__).resolve().parents[2]
EVALUATOR = ROOT / "scripts/final/evaluate_single_training_final.py"


def run_post_training_final(cfg):
    output_dir = Path(str(cfg.OUTPUT_DIR)).resolve()
    checkpoint = output_dir / "checkpoints/best_model.pt"
    config = output_dir / ".hydra/config.yaml"
    final_root = output_dir / str(
        cfg.test.get("UNIFIED_FINAL_OUTPUT_SUBDIR", "final_prediction")
    )
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Best checkpoint is missing: {checkpoint}")
    if not config.is_file():
        raise FileNotFoundError(f"Hydra config is missing: {config}")

    command = [
        sys.executable,
        str(EVALUATOR),
        "--checkpoint",
        str(checkpoint),
        "--config",
        str(config),
        "--output-root",
        str(final_root),
        "--gpu",
        "0",
        "--gpu-label",
        str(cfg.train.GPU),
        "--batch-size",
        str(int(cfg.test.get("UNIFIED_FINAL_BATCH_SIZE", cfg.test.BATCH_SIZE))),
        "--num-workers",
        str(
            int(
                cfg.test.get(
                    "UNIFIED_FINAL_NUM_WORKERS", cfg.dataset.NUM_WORKERS
                )
            )
        ),
        "--seed",
        str(int(cfg.SEED)),
        "--kmeans-seed",
        str(int(cfg.test.get("UNIFIED_FINAL_KMEANS_SEED", 2027))),
        "--bootstrap-samples",
        str(int(cfg.test.get("UNIFIED_FINAL_BOOTSTRAP_SAMPLES", 2000))),
        "--bootstrap-seed",
        str(int(cfg.test.get("UNIFIED_FINAL_BOOTSTRAP_SEED", 2027))),
    ]
    command_path = final_root / "post_training_command.json"
    command_path.parent.mkdir(parents=True, exist_ok=True)
    command_path.write_text(
        json.dumps(
            {
                "argv": command,
                "cwd": str(ROOT),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    logger.info("Starting unified post-training Final evaluation.")
    logger.info("$ " + shlex.join(command))
    result = subprocess.run(command, cwd=ROOT, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"Unified Final evaluation failed with exit code {result.returncode}; "
            f"see {final_root}"
        )

    result_files = sorted((final_root / "settings").glob("*/result.json"))
    if len(result_files) != 1:
        raise RuntimeError(
            f"Expected one Final result under {final_root}, found {len(result_files)}"
        )
    payload = json.loads(result_files[0].read_text())
    logger.info(
        "Unified Final result: "
        f"Main={payload['test_main_metric']:.4f}, "
        f"Raw Global={payload['test_global_metric']:.4f}, "
        f"Final={payload['test_final_metric']:.4f}, "
        f"choice={payload['selected_configuration']['final_choice']}"
    )
    return payload
