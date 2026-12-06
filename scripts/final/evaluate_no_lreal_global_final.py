#!/usr/bin/env python3
"""Evaluate PaCoLA checkpoints with validation-gated Global inference."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shlex
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analysis import c2mpb_all_checkpoint_inference as base  # noqa: E402
from src.engine.evaluator import Evaluator  # noqa: E402


DEFAULT_TRAINING_MANIFEST = ROOT / "outputs/no_lreal_final_training/no_lreal_checkpoint_manifest.csv"
DEFAULT_PLANNING_MANIFEST = ROOT / "outputs/c2mpb_all_checkpoint_inference/checkpoint_manifest.csv"
DEFAULT_OUTPUT = ROOT / "outputs/no_lreal_global_final"
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 2027


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--setting-id")
    parser.add_argument("--training-manifest", type=Path, default=DEFAULT_TRAINING_MANIFEST)
    parser.add_argument("--planning-manifest", type=Path, default=DEFAULT_PLANNING_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--gpu-label", default="0")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=base.DEFAULT_SEED)
    parser.add_argument("--kmeans-seed", type=int, default=base.DEFAULT_KMEANS_SEED)
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def task_order(frame):
    return frame.sort_values("task_index").reset_index(drop=True)


def configured_l_real_weight(cfg):
    value = OmegaConf.select(
        cfg, "model.retrieval_completion.CF_REAL_MISSING_KL_WEIGHT", default=0.0
    )
    return float(value or 0.0)


def discover_tasks(training_manifest, output_root):
    path = Path(training_manifest).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Run no-L_real training first: {path}")
    source = pd.read_csv(path).fillna("")
    required = {"task_index", "task_slug", "setting_id", "dataset", "setting", "metric", "status", "checkpoint", "config"}
    missing = sorted(required - set(source.columns))
    if missing:
        raise ValueError(f"Training manifest missing columns: {missing}")
    if len(source) != 27 or source.duplicated(["dataset", "setting"]).any():
        raise ValueError("Expected 27 unique no-L_real checkpoints")
    incomplete = source[~source.status.isin(["success", "skipped", "reused"])]
    if not incomplete.empty:
        raise RuntimeError("No-L_real training is incomplete: " + ", ".join(incomplete.setting_id))

    rows = []
    for row in task_order(source).to_dict("records"):
        checkpoint = Path(str(row["checkpoint"])).resolve()
        config = Path(str(row["config"])).resolve()
        if not checkpoint.is_file() or not config.is_file():
            raise FileNotFoundError(f"Missing no-L_real artifact for {row['setting_id']}")
        cfg = OmegaConf.load(config)
        OmegaConf.resolve(cfg)
        l_real_weight = configured_l_real_weight(cfg)
        if l_real_weight < 0.0:
            raise RuntimeError(f"L_real must be non-negative: {row['setting_id']}")
        manifest_l_real_weight = row.get("l_real_weight", "")
        if manifest_l_real_weight == "":
            manifest_l_real_weight = row.get("target_l_real_weight", "")
        if manifest_l_real_weight == "" and bool(row.get("l_real_removed", False)):
            manifest_l_real_weight = 0.0
        if manifest_l_real_weight != "" and abs(float(manifest_l_real_weight) - l_real_weight) > 1.0e-12:
            raise RuntimeError(
                f"L_real provenance mismatch for {row['setting_id']}: "
                f"manifest={manifest_l_real_weight}, config={l_real_weight}"
            )
        run_dir = Path(str(row.get("run_dir", checkpoint.parent.parent))).resolve()
        if str(row["status"]) == "reused":
            marker_path = run_dir / "REUSED.json"
            marker = json.loads(marker_path.read_text()) if marker_path.is_file() else {}
            if (
                marker.get("status") != "reused"
                or not marker.get("reuse_eligible")
                or abs(float(marker.get("source_l_real_weight", float("nan"))) - l_real_weight)
                > 1.0e-12
            ):
                raise RuntimeError(f"Invalid reused-checkpoint provenance for {row['setting_id']}")
        else:
            marker_path = run_dir / "SUCCESS.json"
            marker = json.loads(marker_path.read_text()) if marker_path.is_file() else {}
            if marker.get("status") != "success" or not marker.get("normal_exit_confirmed"):
                raise RuntimeError(f"Invalid successful-training marker for {row['setting_id']}")
        retrieval_cfg = cfg.model.get("retrieval_completion", {})
        task = {
            "task_index": int(row["task_index"]),
            "task_slug": str(row["task_slug"]),
            "setting_id": str(row["setting_id"]),
            "dataset": str(row["dataset"]),
            "setting": str(row["setting"]),
            "metric": str(cfg.test.METRIC),
            "num_classes": int(cfg.dataset.NUM_CLASSES),
            "multi_label": bool(cfg.dataset.MULTI_LABEL),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": base.sha256_file(checkpoint),
            "config": str(config),
            "config_sha256": base.sha256_file(config),
            "prototype_mode": str(retrieval_cfg.get("PROTOTYPE_MODE", "")),
            "num_prototypes_per_class": int(retrieval_cfg.get("NUM_PROTOTYPES_PER_CLASS", 0)),
            "top_k": int(retrieval_cfg.get("TOP_K", 0)),
            "temperature": float(retrieval_cfg.get("TEMPERATURE", 0.0)),
            "saved_training_bank_candidate": str(checkpoint.parent / "prototype_bank.pt"),
            "saved_training_bank_exists": (checkpoint.parent / "prototype_bank.pt").is_file(),
            "setting_output_dir": str((Path(output_root) / "settings" / row["task_slug"]).resolve()),
            "l_real_enabled": l_real_weight > 0.0,
            "l_real_weight": l_real_weight,
        }
        rows.append(task)
    frame = pd.DataFrame(rows)
    expected = {(dataset, setting) for dataset in base.DATASET_ORDER for setting in base.SETTING_ORDER}
    actual = set(zip(frame.dataset, frame.setting))
    if actual != expected:
        raise ValueError(f"27-setting coverage mismatch: missing={sorted(expected-actual)}, extra={sorted(actual-expected)}")
    return frame


def planning_tasks(path, output_root):
    frame = pd.read_csv(path).fillna("")
    required = {"task_index", "task_slug", "setting_id", "dataset", "setting"}
    missing = sorted(required - set(frame.columns))
    if missing or len(frame) != 27:
        raise ValueError(f"Invalid planning manifest: missing={missing}, rows={len(frame)}")
    frame = task_order(frame)
    frame["setting_output_dir"] = frame.task_slug.map(
        lambda slug: str((Path(output_root) / "settings" / slug).resolve())
    )
    return frame


def select_validation_configuration_final(task, cache, completed_by_alpha, evaluator):
    rows = []
    candidates = []
    main_metric = base.formal_score(evaluator, cache["main_logits"], cache["labels"])
    text_grid = base.RHO_GRID if bool((cache["missing_types"] == 1).any().item()) else (0.0,)
    image_grid = base.RHO_GRID if bool((cache["missing_types"] == 2).any().item()) else (0.0,)
    for alpha_index, alpha in enumerate(base.ALPHA_GRID):
        alpha = float(alpha)
        completed = completed_by_alpha[base.alpha_key(alpha)]
        for text_index, rho_text in enumerate(text_grid):
            for image_index, rho_image in enumerate(image_grid):
                rhos = {
                    "complete": 0.0,
                    "text_missing": float(rho_text),
                    "image_missing": float(rho_image),
                }
                final = base.fuse_logits(
                    cache["main_logits"], completed, cache["missing_types"], rhos
                )
                score = base.formal_score(evaluator, final, cache["labels"])
                candidate = {
                    "alpha": alpha,
                    "alpha_grid_index": alpha_index,
                    "rho_text_missing": float(rho_text),
                    "rho_image_missing": float(rho_image),
                    "rho_text_grid_index": text_index,
                    "rho_image_grid_index": image_index,
                    "main_validation_metric": main_metric,
                    "completed_validation_metric": base.formal_score(
                        evaluator, completed, cache["labels"]
                    ),
                    "final_validation_metric": score,
                    "main_validation_overall_missing_metric": base.formal_score(
                        evaluator,
                        cache["main_logits"],
                        cache["labels"],
                        base.group_mask(cache["missing_types"], "overall_missing"),
                    ),
                    "final_validation_overall_missing_metric": base.formal_score(
                        evaluator,
                        final,
                        cache["labels"],
                        base.group_mask(cache["missing_types"], "overall_missing"),
                    ),
                }
                rows.append(
                    {
                        "row_type": "rho_pair_scan",
                        "missing_direction": "joint",
                        "rho": float("nan"),
                        **candidate,
                    }
                )
                candidates.append((candidate, final))

    def selection_key(pair):
        candidate = pair[0]
        return (
            candidate["final_validation_metric"],
            -(candidate["rho_text_missing"] + candidate["rho_image_missing"]),
            -candidate["alpha"],
            -candidate["alpha_grid_index"],
            -candidate["rho_text_grid_index"],
            -candidate["rho_image_grid_index"],
        )

    selected, selected_final = max(candidates, key=selection_key)
    selected = {
        **selected,
        "selection_split": "validation",
        "selection_metric": task["metric"],
        "selection_tie_break": "metric > smaller rho sum > smaller alpha > grid order",
        "alpha_shared_across_missing_directions": True,
        "beta": 0.0,
    }
    return selected, selected_final, pd.DataFrame(rows)


def paired_bootstrap(evaluator, labels, main_logits, global_logits, samples, seed, dataset):
    if samples != BOOTSTRAP_SAMPLES or seed != BOOTSTRAP_SEED:
        raise ValueError("Final protocol requires 2000 bootstrap samples with seed 2027")
    count = int(labels.shape[0])
    scheme = "sample_level"
    invalid_reason = ""
    strata = None
    if dataset == "hatememes":
        scheme = "stratified_binary_label"
        flat_labels = labels.detach().cpu().long().view(-1).numpy()
        strata = [np.flatnonzero(flat_labels == label) for label in (0, 1)]
        if any(len(indices) == 0 for indices in strata):
            invalid_reason = "binary stratification requires both validation classes"
    elif dataset == "mmimdb":
        scheme = "sample_level_multilabel_vector"
    if count <= 1:
        invalid_reason = "paired bootstrap requires at least two validation samples"
    rng = np.random.default_rng(seed)
    deltas = []
    if not invalid_reason:
        for _ in range(samples):
            if strata is None:
                sampled = rng.integers(0, count, size=count, dtype=np.int64)
            else:
                sampled = np.concatenate(
                    [rng.choice(indices, size=len(indices), replace=True) for indices in strata]
                )
                sampled = sampled[rng.permutation(len(sampled))]
            indices = torch.from_numpy(sampled)
            try:
                main_score = base.formal_score(evaluator, main_logits[indices], labels[indices])
                global_score = base.formal_score(evaluator, global_logits[indices], labels[indices])
                delta = global_score - main_score
                if math.isfinite(delta):
                    deltas.append(delta)
            except Exception:
                continue
    values = np.asarray(deltas, dtype=np.float64)
    valid = len(deltas) == samples
    if not valid and not invalid_reason:
        invalid_reason = f"only {len(deltas)}/{samples} finite bootstrap replicates"
    return {
        "bootstrap_samples": int(samples),
        "bootstrap_seed": int(seed),
        "bootstrap_valid_replicates": int(len(deltas)),
        "bootstrap_valid": bool(valid),
        "bootstrap_invalid_reason": invalid_reason,
        "bootstrap_scheme": scheme,
        "bootstrap_interval": "paired percentile [2.5%, 97.5%]",
        "bootstrap_mean_delta": float(values.mean()) if len(values) else float("nan"),
        "bootstrap_ci_lower": float(np.quantile(values, 0.025)) if valid else float("nan"),
        "bootstrap_ci_upper": float(np.quantile(values, 0.975)) if valid else float("nan"),
    }


def final_result_rows(task, cache, methods, evaluator):
    rows = []
    for method_name, payload in methods.items():
        main = payload["main"]
        completed = payload["completed"]
        final = payload["final"]
        confidence = payload.get("confidence", torch.zeros(len(main)))
        strength = payload.get("strength", torch.zeros(len(main)))
        for group in base.GROUP_CODES:
            mask = base.group_mask(cache["missing_types"], group)
            completed_corrections = base.correction_counts(
                main, completed, cache["labels"], task["multi_label"], mask
            )
            final_corrections = base.correction_counts(
                main, final, cache["labels"], task["multi_label"], mask
            )
            row = {
                "task_index": task["task_index"],
                "setting_id": task["setting_id"],
                "dataset": task["dataset"],
                "setting": task["setting"],
                "metric": task["metric"],
                "l_real_weight": task["l_real_weight"],
                "method": method_name,
                "group": group,
                "sample_count": int(mask.sum().item()),
                "main_metric": base.formal_score(evaluator, main, cache["labels"], mask),
                "completed_metric": base.formal_score(evaluator, completed, cache["labels"], mask),
                "final_metric": base.formal_score(evaluator, final, cache["labels"], mask),
                "completed_main_wrong_to_correct": completed_corrections["main_wrong_to_branch_correct"],
                "completed_main_correct_to_wrong": completed_corrections["main_correct_to_branch_wrong"],
                "completed_net_correction": completed_corrections["net_correction"],
                "final_main_wrong_to_correct": final_corrections["main_wrong_to_branch_correct"],
                "final_main_correct_to_wrong": final_corrections["main_correct_to_branch_wrong"],
                "final_net_correction": final_corrections["net_correction"],
                "correction_basis": final_corrections["correction_basis"],
                "final_label_decisions_wrong_to_correct": final_corrections["label_decisions_wrong_to_correct"],
                "final_label_decisions_correct_to_wrong": final_corrections["label_decisions_correct_to_wrong"],
                "alpha": payload.get("alpha", 0.0),
                "rho_text_missing": payload.get("rhos", {}).get("text_missing", 0.0),
                "rho_image_missing": payload.get("rhos", {}).get("image_missing", 0.0),
                "retrieved_class_hit_rate": float("nan"),
            }
            missing_mask = base.group_mask(cache["missing_types"], "overall_missing")
            row.update(base.distribution(confidence[mask & missing_mask], "retrieval_confidence"))
            row.update(base.distribution(strength[mask & missing_mask], "completion_strength"))
            rows.append(row)
    return pd.DataFrame(rows)


def predictions_from_logits(logits, multi_label):
    if multi_label:
        return (logits.float() > 0.0).to(torch.int8)
    return logits.float().argmax(dim=-1).to(torch.int64)


def prediction_json(value):
    if value.ndim == 0:
        return int(value.item())
    return json.dumps([int(item) for item in value.tolist()])


def run_one(task, args):
    started = time.time()
    setting_dir = Path(task["setting_output_dir"])
    result_path = setting_dir / "result.json"
    if result_path.is_file() and not args.force:
        try:
            if json.loads(result_path.read_text()).get("status") == "success":
                print(f"SKIPPED completed {task['setting_id']}")
                return 0
        except Exception:
            pass
    setting_dir.mkdir(parents=True, exist_ok=True)
    base.atomic_json(
        setting_dir / "command.json",
        {"argv": sys.argv, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
    )
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Final evaluation requires CUDA")
    base.base.seed_everything(args.seed)
    cfg, model, processor, datasets, checkpoint_has_bank = base.load_model_and_datasets(
        task, args, device, strict_checkpoint=True
    )
    if str(model.retrieval_completion.prototype_mode) != "label_kmeans":
        raise RuntimeError("Final Global protocol requires label_kmeans prototypes")
    bank_manifest = base.build_or_load_bank(
        task, cfg, model, processor, datasets["train"], args, device, checkpoint_has_bank
    )
    evaluator = Evaluator(cfg.test)

    # Selection boundary: only validation tensors exist before final_choice is frozen.
    validation = base.cache_official_split(
        task, "validation", datasets["val"], model, processor, args, device, base.archived_router(task)
    )
    if float(validation["main_logits_max_abs_difference"]) > 1.0e-5:
        raise RuntimeError("Diagnostic Main logits do not reproduce model.forward logits")
    validation_trace = base.retrieve_global(
        validation, model.retrieval_completion, args, device,
        f"[{task['setting_id']}] validation global retrieval",
    )
    validation_completed = {}
    for alpha in base.ALPHA_GRID:
        validation_completed[base.alpha_key(alpha)] = base.global_completed_logits(
            validation, validation_trace, alpha, model, args, device,
            f"[{task['setting_id']}] validation alpha={alpha:g}",
        )
    selected, selected_global_validation_logits, validation_grid = select_validation_configuration_final(
        task, validation, validation_completed, evaluator
    )
    main_validation_metric = base.formal_score(
        evaluator, validation["main_logits"], validation["labels"]
    )
    global_validation_metric = base.formal_score(
        evaluator, selected_global_validation_logits, validation["labels"]
    )
    bootstrap = paired_bootstrap(
        evaluator=evaluator,
        labels=validation["labels"],
        main_logits=validation["main_logits"],
        global_logits=selected_global_validation_logits,
        samples=args.bootstrap_samples,
        seed=args.bootstrap_seed,
        dataset=task["dataset"],
    )
    use_global = bool(
        bootstrap["bootstrap_valid"]
        and math.isfinite(bootstrap["bootstrap_ci_lower"])
        and bootstrap["bootstrap_ci_lower"] > 0.0
    )
    selected.update(
        {
            "main_validation_metric": main_validation_metric,
            "global_validation_metric": global_validation_metric,
            **bootstrap,
            "final_choice": "Global" if use_global else "Main",
            "global_enabled": bool(use_global),
            "fallback_rule": "Global iff all 2000 paired-bootstrap replicates are valid and percentile 95% CI lower bound > 0",
            "selection_labels": "validation_only",
            "classification_threshold_reselected_in_bootstrap": False,
            "alpha_rho_reselected_in_bootstrap": False,
        }
    )
    main_candidate = {
        "row_type": "main_candidate",
        "missing_direction": "overall",
        "alpha": 0.0,
        "rho": 0.0,
        "direction_metric": main_validation_metric,
        "final_validation_metric": main_validation_metric,
    }
    validation_grid = pd.concat([pd.DataFrame([main_candidate]), validation_grid], ignore_index=True)
    for position, value in enumerate(
        [task["task_index"], task["setting_id"], task["dataset"], task["setting"], task["metric"]]
    ):
        validation_grid.insert(position, ["task_index", "setting_id", "dataset", "setting", "metric"][position], value)
    validation_grid.to_csv(setting_dir / "validation_grid.csv", index=False)
    base.atomic_json(setting_dir / "selected_configuration.json", selected)
    pd.DataFrame([{**task, **selected}]).to_csv(
        setting_dir / "selected_configuration.csv", index=False
    )
    torch.save(
        {
            "labels": validation["labels"],
            "missing_types": validation["missing_types"],
            "main_logits": validation["main_logits"],
            "global_completed_logits_by_alpha": validation_completed,
            "selected_global_final_logits": selected_global_validation_logits,
        },
        setting_dir / "validation_logits_cache.pt",
    )

    # Test is touched only after alpha/rho and Main/Global choice are frozen above.
    test = base.cache_official_split(
        task, "test", datasets["test"], model, processor, args, device, base.archived_router(task)
    )
    if float(test["main_logits_max_abs_difference"]) > 1.0e-5:
        raise RuntimeError("Test Main logits do not reproduce model.forward logits")
    test_trace = base.retrieve_global(
        test, model.retrieval_completion, args, device,
        f"[{task['setting_id']}] test frozen global retrieval",
    )
    global_completed = base.global_completed_logits(
        test, test_trace, selected["alpha"], model, args, device,
        f"[{task['setting_id']}] test frozen alpha={selected['alpha']:g}",
    )
    selected_rhos = {
        "complete": 0.0,
        "text_missing": selected["rho_text_missing"],
        "image_missing": selected["rho_image_missing"],
    }
    global_final = base.fuse_logits(
        test["main_logits"], global_completed, test["missing_types"], selected_rhos
    )
    final_logits = global_final if use_global else test["main_logits"]
    missing = test["missing_types"].ne(0)
    global_strength = torch.zeros(len(missing), dtype=torch.float32)
    global_strength[missing] = float(selected["alpha"])
    methods = {
        "main_only": {
            "main": test["main_logits"], "completed": test["main_logits"],
            "final": test["main_logits"], "rhos": {}, "alpha": 0.0,
        },
        "global_candidate": {
            "main": test["main_logits"], "completed": global_completed,
            "final": global_final, "confidence": test_trace.retrieval_confidence,
            "strength": global_strength, "rhos": selected_rhos, "alpha": selected["alpha"],
        },
        "final_selected": {
            "main": test["main_logits"],
            "completed": global_completed if use_global else test["main_logits"],
            "final": final_logits,
            "confidence": test_trace.retrieval_confidence if use_global else torch.zeros(len(missing)),
            "strength": global_strength if use_global else torch.zeros(len(missing)),
            "rhos": selected_rhos if use_global else {},
            "alpha": selected["alpha"] if use_global else 0.0,
        },
    }
    test_results = final_result_rows(task, test, methods, evaluator)
    test_results.to_csv(setting_dir / "test_results.csv", index=False)
    main_predictions = predictions_from_logits(test["main_logits"], task["multi_label"])
    global_predictions = predictions_from_logits(global_final, task["multi_label"])
    final_predictions = predictions_from_logits(final_logits, task["multi_label"])
    pd.DataFrame(
        {
            "sample_id": test["sample_id"],
            "dataset_index": test["dataset_index"],
            "missing_type": test["missing_types"].tolist(),
            "l_real_weight": task["l_real_weight"],
            "final_choice": selected["final_choice"],
            "main_prediction": [prediction_json(value) for value in main_predictions],
            "raw_global_prediction": [prediction_json(value) for value in global_predictions],
            "final_prediction": [prediction_json(value) for value in final_predictions],
        }
    ).to_csv(setting_dir / "test_predictions.csv", index=False)
    torch.save(
        {
            "labels": test["labels"],
            "missing_types": test["missing_types"],
            "main_logits": test["main_logits"],
            "global_completed_logits": global_completed,
            "global_final_logits": global_final,
            "final_selected_logits": final_logits,
            "main_predictions": main_predictions,
            "global_final_predictions": global_predictions,
            "final_selected_predictions": final_predictions,
            "final_choice": selected["final_choice"],
            "l_real_weight": task["l_real_weight"],
        },
        setting_dir / "test_logits_cache.pt",
    )
    diagnostic_methods = {
        "main_only": {
            "main": test["main_logits"],
            "completed": test["main_logits"],
            "final": test["main_logits"],
            "rhos": {"text_missing": 0.0, "image_missing": 0.0},
            "alpha": 0.0,
        },
        "current_official": {
            "main": test["main_logits"],
            "completed": test["official_completed_logits"],
            "final": test["official_final_logits"],
            "confidence": test["official_confidence"],
            "strength": test["official_strength"],
            "rhos": base.archived_router(task),
            "alpha": float("nan"),
        },
        "global_fixed": {
            "main": test["main_logits"],
            "completed": global_completed,
            "final": global_final,
            "confidence": test_trace.retrieval_confidence,
            "strength": global_strength,
            "rhos": selected_rhos,
            "alpha": selected["alpha"],
        },
    }
    per_sample_path = (
        Path(args.output_root)
        / "per_sample_diagnostics"
        / f"{task['task_slug']}.parquet"
    )
    base.write_per_sample(
        task,
        test,
        test_trace,
        diagnostic_methods,
        selected,
        per_sample_path,
    )
    overall = test_results[test_results.group.eq("overall")].set_index("method")
    result = {
        "status": "success",
        "task_index": task["task_index"],
        "setting_id": task["setting_id"],
        "dataset": task["dataset"],
        "setting": task["setting"],
        "metric": task["metric"],
        "checkpoint": task["checkpoint"],
        "checkpoint_sha256": task["checkpoint_sha256"],
        "bank_manifest": bank_manifest,
        "selected_configuration": selected,
        "test_main_metric": float(overall.loc["main_only", "final_metric"]),
        "test_global_metric": float(overall.loc["global_candidate", "final_metric"]),
        "test_final_metric": float(overall.loc["final_selected", "final_metric"]),
        "test_final_delta_vs_main": float(
            overall.loc["final_selected", "final_metric"] - overall.loc["main_only", "final_metric"]
        ),
        "per_sample_diagnostics": str(per_sample_path.resolve()),
        "elapsed_seconds": time.time() - started,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    base.atomic_json(result_path, result)
    return 0


def task_from_identifier(frame, identifier):
    identifier = str(identifier)
    mask = frame.setting_id.eq(identifier) | frame.task_slug.eq(identifier)
    if identifier.isdigit():
        mask |= frame.task_index.eq(int(identifier))
    matches = frame[mask]
    if len(matches) != 1:
        raise ValueError(f"Expected one task for {identifier!r}, found {len(matches)}")
    return matches.iloc[0].to_dict()


def load_completed_frames(output_root):
    results, selected, grids, test = [], [], [], []
    for setting_dir in sorted((Path(output_root) / "settings").glob("*")):
        result_path = setting_dir / "result.json"
        if not result_path.is_file():
            continue
        payload = json.loads(result_path.read_text())
        if payload.get("status") != "success":
            continue
        results.append(payload)
        for filename, destination in (
            ("selected_configuration.csv", selected),
            ("validation_grid.csv", grids),
            ("test_results.csv", test),
        ):
            path = setting_dir / filename
            if path.is_file():
                destination.append(pd.read_csv(path))
    concat = lambda frames: pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return results, concat(selected), concat(grids), concat(test)


def summarize(output_root, manifest):
    output_root = Path(output_root)
    results, selected, grids, test = load_completed_frames(output_root)
    base.atomic_csv(output_root / "selected_configurations.csv", selected)
    base.atomic_csv(output_root / "validation_grid.csv", grids)
    base.atomic_csv(output_root / "test_results_all_settings.csv", test)
    rows = []
    if not test.empty:
        for task_index, group in test[test.group.isin(["overall", "overall_missing"])].groupby("task_index"):
            selection = selected[selected.task_index.eq(task_index)].iloc[0]
            task_rows = group.set_index(["group", "method"])
            rows.append(
                {
                    "task_index": int(task_index),
                    "setting_id": selection.setting_id,
                    "dataset": selection.dataset,
                    "setting": selection.setting,
                    "metric": selection.metric,
                    "l_real_weight": selection.l_real_weight,
                    "status": "success",
                    "alpha": selection.alpha,
                    "rho_text_missing": selection.rho_text_missing,
                    "rho_image_missing": selection.rho_image_missing,
                    "validation_main": selection.main_validation_metric,
                    "validation_global": selection.global_validation_metric,
                    "bootstrap_mean_delta": selection.bootstrap_mean_delta,
                    "bootstrap_ci_lower": selection.bootstrap_ci_lower,
                    "bootstrap_ci_upper": selection.bootstrap_ci_upper,
                    "final_choice": selection.final_choice,
                    "test_main": task_rows.loc[("overall", "main_only"), "final_metric"],
                    "test_global": task_rows.loc[("overall", "global_candidate"), "final_metric"],
                    "test_final": task_rows.loc[("overall", "final_selected"), "final_metric"],
                    "test_final_delta_vs_main": task_rows.loc[("overall", "final_selected"), "final_metric"] - task_rows.loc[("overall", "main_only"), "final_metric"],
                    "missing_main": task_rows.loc[("overall_missing", "main_only"), "final_metric"],
                    "missing_global": task_rows.loc[("overall_missing", "global_candidate"), "final_metric"],
                    "missing_final": task_rows.loc[("overall_missing", "final_selected"), "final_metric"],
                    "missing_final_delta_vs_main": task_rows.loc[("overall_missing", "final_selected"), "final_metric"] - task_rows.loc[("overall_missing", "main_only"), "final_metric"],
                }
            )
    final = pd.DataFrame(rows).sort_values("task_index") if rows else pd.DataFrame()
    base.atomic_csv(output_root / "final_results_by_setting.csv", final)
    summaries = []
    if not final.empty:
        for dataset, group in final.groupby("dataset", sort=True):
            delta = group.test_final_delta_vs_main
            summaries.append(
                {
                    "dataset": dataset,
                    "metric": ",".join(sorted(group.metric.unique())),
                    "settings": len(group),
                    "mean_delta": delta.mean(),
                    "improved": int((delta > 1e-12).sum()),
                    "tied": int((delta.abs() <= 1e-12).sum()),
                    "declined": int((delta < -1e-12).sum()),
                    "global_selected": int(group.final_choice.eq("Global").sum()),
                }
            )
    dataset_summary = pd.DataFrame(summaries)
    base.atomic_csv(output_root / "dataset_summary.csv", dataset_summary)

    completed = len(final)
    contains_l_real = bool(not final.empty and (final.l_real_weight > 0.0).any())
    lines = [
        "# Validation-Gated Global Final Evaluation",
        "",
        f"- Completed settings: **{completed}/{len(manifest)}**.",
        "- Alpha/rho and Main/Global choice use validation labels only.",
        "- Global is enabled only when the paired-bootstrap 95% CI lower bound is strictly positive.",
    ]
    if not final.empty:
        delta = final.test_final_delta_vs_main
        lines.extend(
            [
                f"- Improved / tied / declined: **{int((delta>1e-12).sum())} / {int((delta.abs()<=1e-12).sum())} / {int((delta<-1e-12).sum())}**.",
                f"- Mean final change: **{delta.mean():+.3f} pp**.",
                f"- Validation selected Global for **{int(final.final_choice.eq('Global').sum())}/{len(final)}** settings.",
                "",
                "## Dataset summary",
                "",
                "| Dataset | Metric | Mean change | Improved | Tied | Declined | Global selected |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in dataset_summary.itertuples():
            lines.append(
                f"| {row.dataset} | {row.metric} | {row.mean_delta:+.3f} | {row.improved} | {row.tied} | {row.declined} | {row.global_selected}/{row.settings} |"
            )
        lines.extend(
            [
                "",
                "## Per-setting results",
                "",
                "| Setting | L_real | Main | Global | Final | Delta | alpha | rho-t | rho-i | Choice | Bootstrap 95% CI | Missing Final |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
            ]
        )
        for row in final.itertuples():
            lines.append(
                f"| {row.setting_id} | {row.l_real_weight:.3f} | {row.test_main:.3f} | {row.test_global:.3f} | {row.test_final:.3f} | "
                f"{row.test_final_delta_vs_main:+.3f} | {row.alpha:.2f} | {row.rho_text_missing:.2f} | "
                f"{row.rho_image_missing:.2f} | {row.final_choice} | [{row.bootstrap_ci_lower:+.3f}, {row.bootstrap_ci_upper:+.3f}] | {row.missing_final:.3f} |"
            )
    report_text = "\n".join(lines) + "\n"
    (output_root / "GLOBAL_FINAL_REPORT.md").write_text(report_text)
    if not contains_l_real:
        (output_root / "NO_LREAL_GLOBAL_FINAL_REPORT.md").write_text(report_text)

    latex = [
        "% Auto-generated validation-gated final results",
        "\\begin{tabular}{lrrrrl}",
        "Setting & Main & Global & Final & $\\Delta$ & Choice \\\\",
        "\\hline",
    ]
    if not final.empty:
        for row in final.itertuples():
            latex.append(
                f"{row.setting_id.replace('_', r'\_')} & {row.test_main:.2f} & {row.test_global:.2f} & "
                f"{row.test_final:.2f} & {row.test_final_delta_vs_main:+.2f} & {row.final_choice} \\\\"
            )
    latex.extend(["\\end{tabular}", ""])
    (output_root / "paper_table_rows.tex").write_text("\n".join(latex))
    return completed


def status_rows(frame, output_root):
    rows = {}
    for task in frame.to_dict("records"):
        path = Path(task["setting_output_dir"]) / "result.json"
        done = False
        if path.is_file():
            try:
                done = json.loads(path.read_text()).get("status") == "success"
            except Exception:
                done = False
        rows[int(task["task_index"])] = {
            "task_index": int(task["task_index"]),
            "setting_id": task["setting_id"],
            "dataset": task["dataset"],
            "setting": task["setting"],
            "gpu": "",
            "status": "skipped" if done else "pending",
            "started_at": "",
            "finished_at": "",
            "elapsed_seconds": 0.0,
            "exit_code": 0 if done else "",
            "error": "",
            "log": "",
        }
    return rows


def persist_status(output_root, statuses):
    frame = pd.DataFrame([statuses[key] for key in sorted(statuses)])
    base.atomic_csv(Path(output_root) / "run_status.csv", frame)
    (Path(output_root) / "completed_settings.txt").write_text(
        "".join(f"{value}\n" for value in frame[frame.status.isin(["success", "skipped"])].setting_id)
    )
    (Path(output_root) / "failed_settings.txt").write_text(
        "".join(f"{value}\n" for value in frame[frame.status.eq("failed")].setting_id)
    )


def progress(statuses, started, total):
    counts = pd.Series([row["status"] for row in statuses.values()]).value_counts().to_dict()
    finished = counts.get("success", 0) + counts.get("failed", 0) + counts.get("skipped", 0)
    active = [f"{row['setting_id']}@GPU{row['gpu']}" for row in statuses.values() if row["status"] == "running"]
    print(
        f"[{finished}/{total}] running={counts.get('running',0)} success={counts.get('success',0)} "
        f"failed={counts.get('failed',0)} skipped={counts.get('skipped',0)} "
        f"elapsed={base.elapsed_text(time.time()-started)} active={','.join(active) or '-'}",
        flush=True,
    )


def run_scheduler(frame, args):
    gpu_labels = [value.strip() for value in args.gpus.split(",") if value.strip()]
    if not gpu_labels:
        raise ValueError("--gpus must contain at least one GPU")
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    logs_dir = output_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    statuses = status_rows(frame, output_root)
    pending = [task for task in frame.to_dict("records") if statuses[int(task["task_index"])]["status"] == "pending"]
    free_gpus = list(gpu_labels)
    active = {}
    started = time.time()
    last_progress = 0.0
    persist_status(output_root, statuses)
    try:
        while pending or active:
            while pending and free_gpus:
                task = pending.pop(0)
                index = int(task["task_index"])
                gpu = free_gpus.pop(0)
                log_path = logs_dir / f"{task['task_slug']}.log"
                command = [
                    sys.executable, str(Path(__file__).resolve()), "--setting-id", task["setting_id"],
                    "--training-manifest", str(args.training_manifest), "--output-root", str(output_root),
                    "--gpu", "0", "--gpu-label", gpu, "--batch-size", str(args.batch_size),
                    "--num-workers", str(args.num_workers), "--seed", str(args.seed),
                    "--kmeans-seed", str(args.kmeans_seed), "--bootstrap-samples", str(args.bootstrap_samples),
                    "--bootstrap-seed", str(args.bootstrap_seed),
                ]
                if args.force:
                    command.append("--force")
                environment = os.environ.copy()
                environment["CUDA_VISIBLE_DEVICES"] = gpu
                handle = log_path.open("a")
                process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=handle, stderr=subprocess.STDOUT)
                active[index] = {"process": process, "task": task, "gpu": gpu, "handle": handle, "started": time.time()}
                statuses[index].update(
                    {"status": "running", "gpu": gpu, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "log": str(log_path.resolve())}
                )
                print(f"[{index}/27] [GPU{gpu}] [{task['setting_id']}] [running]", flush=True)
                persist_status(output_root, statuses)
            time.sleep(2)
            for index, item in list(active.items()):
                exit_code = item["process"].poll()
                if exit_code is None:
                    continue
                item["handle"].close()
                elapsed = time.time() - item["started"]
                success = exit_code == 0 and (Path(item["task"]["setting_output_dir"]) / "result.json").is_file()
                statuses[index].update(
                    {
                        "status": "success" if success else "failed",
                        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "elapsed_seconds": elapsed,
                        "exit_code": int(exit_code),
                        "error": "" if success else f"exit={exit_code}; see {statuses[index]['log']}",
                    }
                )
                print(f"[{index}/27] [GPU{item['gpu']}] [{item['task']['setting_id']}] [{'success' if success else 'failed'}]", flush=True)
                free_gpus.append(item["gpu"])
                del active[index]
                persist_status(output_root, statuses)
            if time.time() - last_progress >= 30:
                progress(statuses, started, len(frame))
                last_progress = time.time()
    except KeyboardInterrupt:
        for item in active.values():
            item["process"].terminate()
        raise
    finally:
        for item in active.values():
            item["handle"].close()
    persist_status(output_root, statuses)
    summarize(output_root, frame)
    progress(statuses, started, len(frame))
    return 1 if any(row["status"] == "failed" for row in statuses.values()) else 0


def dry_run(args):
    source = args.training_manifest if args.training_manifest.is_file() else args.planning_manifest
    frame = planning_tasks(source, args.output_root)
    gpus = [value.strip() for value in args.gpus.split(",") if value.strip()]
    print(f"Dry run: 27 settings; GPUs={','.join(gpus)}; source={source}")
    for position, task in enumerate(frame.to_dict("records")):
        gpu = gpus[position % len(gpus)]
        command = [
            sys.executable, str(Path(__file__).resolve()), "--setting-id", task["setting_id"],
            "--training-manifest", str(args.training_manifest), "--output-root", str(args.output_root),
            "--gpu", "0", "--gpu-label", gpu,
        ]
        print(f"[{position+1}/27] [GPU{gpu}] [{task['setting_id']}] " + " ".join(shlex.quote(v) for v in command))
    print("Selection protocol: validation alpha/rho -> paired bootstrap(2000, seed=2027) -> freeze Main/Global -> test")


def main():
    args = parse_args()
    args.training_manifest = args.training_manifest.resolve()
    args.planning_manifest = args.planning_manifest.resolve()
    args.output_root = args.output_root.resolve()
    if args.dry_run:
        dry_run(args)
        return
    frame = discover_tasks(args.training_manifest, args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)
    base.atomic_csv(args.output_root / "checkpoint_manifest.csv", frame)
    if args.run_all:
        raise SystemExit(run_scheduler(frame, args))
    if not args.setting_id:
        raise SystemExit("Use --run-all, --setting-id, or --dry-run")
    task = task_from_identifier(frame, args.setting_id)
    try:
        raise SystemExit(run_one(task, args))
    except SystemExit:
        raise
    except Exception as error:
        setting_dir = Path(task["setting_output_dir"])
        base.atomic_json(
            setting_dir / "failure.json",
            {
                "status": "failed", "setting_id": task["setting_id"], "error": str(error),
                "traceback": traceback.format_exc(), "failed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
        )
        traceback.print_exc()
        raise SystemExit(2)


if __name__ == "__main__":
    main()
