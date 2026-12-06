#!/usr/bin/env python3
"""Run controlled C2MPB inference over the archived 27 best checkpoints.

The script is deliberately analysis-only. It never calls backward, constructs an
optimizer, or changes the repository's formal train/validation/test entrypoints.
Each worker owns one setting directory; the parent scheduler is the only process
that writes global status files.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import CLIPProcessor

from scripts.analysis import c2mpb_controlled_inference_diagnosis as base
from src.data.dataset import MissingDataset, collate_fn
from src.engine.evaluator import Evaluator
from src.models import build_model


DEFAULT_OUTPUT = ROOT / "outputs/c2mpb_all_checkpoint_inference"
DEFAULT_SOURCE_MANIFEST = ROOT / "best_pth/manifest.csv"
DEFAULT_SEED = 20260721
DEFAULT_KMEANS_SEED = 2026072101
ALPHA_GRID = (0.25, 0.50, 0.75, 1.00)
RHO_GRID = tuple(round(index * 0.05, 2) for index in range(21))
DATASET_ORDER = {"food101": 0, "hatememes": 1, "mmimdb": 2}
SETTING_ORDER = {
    "text_r05": 0,
    "text_r07": 1,
    "text_r09": 2,
    "image_r05": 3,
    "image_r07": 4,
    "image_r09": 5,
    "both_r05": 6,
    "both_r07": 7,
    "both_r09": 8,
}
GROUP_CODES = {
    "overall": None,
    "overall_missing": (1, 2),
    "text_missing": (1,),
    "image_missing": (2,),
}
REQUIRED_BANK_TENSORS = (
    "prototype_image_raw",
    "prototype_text_raw",
    "prototype_image_norm",
    "prototype_text_norm",
    "prototype_joint_norm",
    "prototype_size",
    "prototype_image_radius",
    "prototype_text_radius",
    "prototype_joint_radius",
    "prototype_cross_modal_coherence",
    "prototype_valid_mask",
    "prototype_label",
    "image_missing_placeholder_raw",
    "text_missing_placeholder_raw",
)


@dataclass
class GlobalTrace:
    retrieved_image: torch.Tensor
    retrieved_text: torch.Tensor
    selected_indices: torch.Tensor
    selected_classes: torch.Tensor
    raw_cosines: torch.Tensor
    aggregation_weights: torch.Tensor
    retrieval_confidence: torch.Tensor


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--setting-id", type=str)
    mode.add_argument("--run-all", action="store_true")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source-manifest", type=Path, default=DEFAULT_SOURCE_MANIFEST)
    parser.add_argument("--gpu", type=int, default=0, help="Visible CUDA index inside a worker.")
    parser.add_argument("--gpu-label", type=str, default="0", help="Physical GPU label for logs.")
    parser.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--kmeans-seed", type=int, default=DEFAULT_KMEANS_SEED)
    parser.add_argument(
        "--score-tolerance",
        type=float,
        default=0.011,
        help="Percentage-point tolerance for two-decimal archived main scores.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--sanity-only", action="store_true")
    parser.add_argument(
        "--representatives",
        default="food101/both_r07,hatememes/both_r07,mmimdb/both_r07",
    )
    return parser.parse_args()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def atomic_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def alpha_key(alpha):
    return f"alpha_{alpha:g}".replace(".", "p")


def expected_missing_table(cfg, split):
    params = cfg.dataset.missing_params
    filename = (
        f"{str(cfg.dataset.NAME).lower()}_split{split}_missing_"
        f"{params.TYPE}_{params.RATIO}.pt"
    )
    return Path(str(params.SAVE_ROOT)) / filename


def retention_rates(missing_type, ratio, both_ratio):
    ratio = float(ratio)
    if missing_type == "text":
        return 1.0, 1.0 - ratio
    if missing_type == "image":
        return 1.0 - ratio, 1.0
    if missing_type == "both":
        return 1.0 - ratio * float(both_ratio), 1.0 - ratio * (1.0 - float(both_ratio))
    raise ValueError(f"Unsupported missing type: {missing_type}")


def discover_checkpoints(source_manifest, output_root):
    source_manifest = Path(source_manifest).resolve()
    if not source_manifest.is_file():
        raise FileNotFoundError(source_manifest)
    source = pd.read_csv(source_manifest)
    required = {"dataset", "setting", "metric", "test_main", "test_routed", "retained_checkpoint"}
    missing = sorted(required - set(source.columns))
    if missing:
        raise ValueError(f"Source manifest is missing columns: {missing}")
    if len(source) != 27:
        raise ValueError(f"Expected exactly 27 checkpoints, found {len(source)}")
    if source.duplicated(["dataset", "setting"]).any():
        duplicates = source[source.duplicated(["dataset", "setting"], keep=False)]
        raise ValueError(f"Duplicate dataset/setting rows:\n{duplicates}")

    source = source.sort_values(
        ["dataset", "setting"],
        key=lambda column: column.map(DATASET_ORDER if column.name == "dataset" else SETTING_ORDER),
    ).reset_index(drop=True)
    rows = []
    hashes = []
    for zero_index, row in source.iterrows():
        checkpoint = Path(str(row.retained_checkpoint)).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        config = checkpoint.parent / "config.yaml"
        if not config.is_file():
            raise FileNotFoundError(config)
        cfg = OmegaConf.load(config)
        OmegaConf.resolve(cfg)
        dataset = str(cfg.dataset.NAME).lower()
        setting = str(row.setting)
        if dataset != str(row.dataset).lower():
            raise ValueError(f"Dataset mismatch for {checkpoint}: {dataset} != {row.dataset}")
        checkpoint_hash = sha256_file(checkpoint)
        hashes.append(checkpoint_hash)
        ratio = float(cfg.dataset.missing_params.RATIO)
        missing_type = str(cfg.dataset.missing_params.TYPE)
        both_ratio = float(cfg.dataset.missing_params.BOTH_RATIO)
        image_retention, text_retention = retention_rates(missing_type, ratio, both_ratio)
        retrieval_cfg = cfg.model.get("retrieval_completion", {})
        l_real_weight = float(retrieval_cfg.get("CF_REAL_MISSING_KL_WEIGHT", 0.0))
        task_index = zero_index + 1
        task_slug = f"{task_index:03d}_{dataset}_{setting}"
        table_paths = [expected_missing_table(cfg, split) for split in ("train", "val", "test")]
        adjacent_bank = checkpoint.parent / "prototype_bank.pt"
        rows.append(
            {
                "task_index": task_index,
                "task_slug": task_slug,
                "setting_id": f"{dataset}/{setting}",
                "dataset": dataset,
                "setting": setting,
                "missing_type": missing_type,
                "missing_ratio": ratio,
                "both_ratio": both_ratio,
                "image_retention": image_retention,
                "text_retention": text_retention,
                "metric": str(cfg.test.METRIC),
                "num_classes": int(cfg.dataset.NUM_CLASSES),
                "multi_label": bool(cfg.dataset.MULTI_LABEL),
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": checkpoint_hash,
                "manifest_sha256": str(row.get("sha256", "")),
                "checkpoint_hash_matches_manifest": checkpoint_hash == str(row.get("sha256", "")),
                "config": str(config.resolve()),
                "config_sha256": sha256_file(config),
                "original_test_score": float(row.get("test_score", row.test_main)),
                "original_test_main": float(row.test_main),
                "original_test_routed": float(row.test_routed),
                "l_real_enabled": l_real_weight > 0.0,
                "l_real_weight": l_real_weight,
                "prototype_mode": str(retrieval_cfg.get("PROTOTYPE_MODE", "")),
                "num_prototypes_per_class": int(retrieval_cfg.get("NUM_PROTOTYPES_PER_CLASS", 0)),
                "top_k": int(retrieval_cfg.get("TOP_K", 0)),
                "temperature": float(retrieval_cfg.get("TEMPERATURE", 0.0)),
                "saved_training_bank_candidate": str(adjacent_bank),
                "saved_training_bank_exists": adjacent_bank.is_file(),
                "train_missing_table": str(table_paths[0]),
                "validation_missing_table": str(table_paths[1]),
                "test_missing_table": str(table_paths[2]),
                "all_missing_tables_exist": all(path.is_file() for path in table_paths),
                "setting_output_dir": str((Path(output_root) / "settings" / task_slug).resolve()),
            }
        )
    frame = pd.DataFrame(rows)
    duplicate_hashes = pd.Series(hashes).duplicated(keep=False)
    frame["duplicate_checkpoint_hash"] = duplicate_hashes.to_numpy()
    expected = {(dataset, setting) for dataset in DATASET_ORDER for setting in SETTING_ORDER}
    actual = set(zip(frame.dataset, frame.setting))
    if actual != expected:
        raise ValueError(f"27-setting coverage mismatch. Missing={sorted(expected-actual)}, extra={sorted(actual-expected)}")
    return frame


def write_and_print_manifest(args):
    frame = discover_checkpoints(args.source_manifest, args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)
    atomic_csv(args.output_root / "checkpoint_manifest.csv", frame)
    display = frame[
        [
            "task_index",
            "setting_id",
            "metric",
            "missing_ratio",
            "image_retention",
            "text_retention",
            "l_real_weight",
            "checkpoint_hash_matches_manifest",
            "all_missing_tables_exist",
        ]
    ]
    print(display.to_string(index=False))
    print(
        f"\nDry run: {len(frame)} unique settings, "
        f"checkpoint_hash_ok={int(frame.checkpoint_hash_matches_manifest.sum())}/27, "
        f"missing_tables_ok={int(frame.all_missing_tables_exist.sum())}/27"
    )
    return frame


class IndexedDataset(Dataset):
    def __init__(self, base_dataset, dataset_name, split):
        self.base = base_dataset
        self.dataset_name = dataset_name
        self.split = split

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image_index, text_index = self.base.index_mapping[index]
        return {
            **self.base[index],
            "dataset_index": int(index),
            "image_index": int(image_index),
            "text_index": int(text_index),
            "sample_id": (
                f"{self.dataset_name}:{self.split}:{int(index)}:"
                f"image{int(image_index)}:text{int(text_index)}"
            ),
        }


def list_collate(rows):
    return rows


def rows_to_batch(rows, processor):
    items = [
        {
            "image": row["image"],
            "text": row["text"],
            "label": row["label"],
            "missing_type": row["missing_type"],
        }
        for row in rows
    ]
    return collate_fn(items, processor=processor)


def move_batch(batch, device):
    for key, value in batch.items():
        if hasattr(value, "to"):
            batch[key] = value.to(device)
    return batch


def validate_learned_checkpoint(model, state, checkpoint_path):
    expected = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    actual = {name: value for name, value in state.items() if name != "_metadata"}
    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    shape_mismatches = sorted(
        name
        for name in set(expected) & set(actual)
        if tuple(expected[name].shape) != tuple(actual[name].shape)
    )
    if missing or unexpected or shape_mismatches:
        raise RuntimeError(
            f"Checkpoint incompatibility: {checkpoint_path}; missing={missing}; "
            f"unexpected={unexpected}; shape_mismatches={shape_mismatches}. "
            "L_real has no state-dict parameters, so no keys may be ignored."
        )


def load_model_and_datasets(task, args, device, strict_checkpoint=False):
    cfg = OmegaConf.load(task["config"])
    OmegaConf.resolve(cfg)
    for split in ("train", "val", "test"):
        table_path = expected_missing_table(cfg, split)
        if not table_path.is_file():
            raise FileNotFoundError(
                f"Refusing to create a new missing table during analysis: {table_path}"
            )
    model = build_model(cfg.model).to(device)
    state = torch.load(task["checkpoint"], map_location=device)
    if strict_checkpoint:
        validate_learned_checkpoint(model, state, task["checkpoint"])
    checkpoint_has_bank = any("prototype_" in str(key) for key in state.keys())
    model.load_learned_weights(copy.copy(state), merge_weights=True)
    model.set_epoch(int(cfg.train.EPOCHS))
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    processor = CLIPProcessor.from_pretrained(cfg.model.BACKBONE_NAME)
    datasets = {
        split: MissingDataset(
            cfg.dataset.DATA_DIR,
            cfg.dataset.missing_params,
            str(cfg.dataset.NAME).lower(),
            split=split,
        )
        for split in ("train", "val", "test")
    }
    return cfg, model, processor, datasets, checkpoint_has_bank


def install_bank_payload(model, payload, device):
    retrieval = model.retrieval_completion
    for name in REQUIRED_BANK_TENSORS:
        setattr(retrieval, name, payload[name].to(device))
    retrieval._source_bank_size = int(payload["source_bank_size"])
    retrieval.retrieval_sim_stats = copy.deepcopy(payload["retrieval_sim_stats"])
    retrieval.num_empty_clusters = int((~retrieval.prototype_valid_mask).sum().item())
    retrieval.prototype_coherence_available = bool(payload.get("prototype_coherence_available", True))
    retrieval.image_bank_raw = torch.empty(0, device=device)
    retrieval.text_bank_raw = torch.empty(0, device=device)
    retrieval.image_bank_norm = torch.empty(0, device=device)
    retrieval.text_bank_norm = torch.empty(0, device=device)


def compatible_bank(bank_path, manifest_path, task, cfg):
    if not bank_path.is_file() or not manifest_path.is_file():
        return False, "bank or manifest missing"
    try:
        manifest = json.loads(manifest_path.read_text())
        expected = {
            "checkpoint_sha256": task["checkpoint_sha256"],
            "config_sha256": task["config_sha256"],
            "dataset": task["dataset"],
            "num_classes": int(cfg.dataset.NUM_CLASSES),
            "multi_label": bool(cfg.dataset.MULTI_LABEL),
        }
        for key, value in expected.items():
            if manifest.get(key) != value:
                return False, f"manifest mismatch for {key}"
        payload = torch.load(bank_path, map_location="cpu")
        missing = [name for name in REQUIRED_BANK_TENSORS if name not in payload]
        if missing:
            return False, f"missing tensors: {missing}"
        return True, "compatible"
    except Exception as error:
        return False, f"load failed: {error}"


def deterministic_install_label_bank(
    retrieval,
    image_bank_raw,
    text_bank_raw,
    labels,
    sample_ids,
    num_classes,
    multi_label,
    image_placeholder,
    text_placeholder,
    generator,
    device,
):
    image_bank_raw = image_bank_raw.float().cpu()
    text_bank_raw = text_bank_raw.float().cpu()
    labels = labels.cpu()
    image_norm = F.normalize(image_bank_raw, dim=-1, eps=base.EPS)
    text_norm = F.normalize(text_bank_raw, dim=-1, eps=base.EPS)
    joint = F.normalize(torch.cat([image_norm, text_norm], dim=-1), dim=-1, eps=base.EPS)

    image_prototypes = []
    text_prototypes = []
    sizes_out = []
    image_radii = []
    text_radii = []
    joint_radii = []
    prototype_labels = []
    valid_out = []
    assignments_out = []
    empty_or_small = 0

    for class_index in range(int(num_classes)):
        if multi_label:
            class_mask = labels[:, class_index] > 0
        else:
            class_mask = labels.long().view(-1) == class_index
        source_indices = torch.nonzero(class_mask, as_tuple=False).flatten()
        if source_indices.numel() == 0:
            continue
        class_joint = joint[class_mask]
        assignments, _, valid, sizes = base.deterministic_cosine_kmeans(
            class_joint,
            min(int(retrieval.num_prototypes_per_class), int(source_indices.numel())),
            retrieval,
            generator,
        )
        class_image_raw = image_bank_raw[class_mask]
        class_text_raw = text_bank_raw[class_mask]
        class_image_norm = image_norm[class_mask]
        class_text_norm = text_norm[class_mask]
        for cluster_index in range(int(sizes.numel())):
            cluster_mask = assignments == cluster_index
            if not bool(cluster_mask.any().item()):
                empty_or_small += 1
                continue
            prototype_index = len(prototype_labels)
            member_indices = source_indices[cluster_mask]
            image_raw = class_image_raw[cluster_mask].mean(dim=0)
            text_raw = class_text_raw[cluster_mask].mean(dim=0)
            image_center = F.normalize(image_raw, dim=0, eps=base.EPS)
            text_center = F.normalize(text_raw, dim=0, eps=base.EPS)
            joint_center = F.normalize(torch.cat([image_center, text_center]), dim=0, eps=base.EPS)
            image_prototypes.append(image_raw)
            text_prototypes.append(text_raw)
            sizes_out.append(sizes[cluster_index].float())
            image_radii.append(
                (1.0 - (class_image_norm[cluster_mask] * image_center).sum(dim=-1)).mean()
            )
            text_radii.append(
                (1.0 - (class_text_norm[cluster_mask] * text_center).sum(dim=-1)).mean()
            )
            joint_radii.append(
                (1.0 - (class_joint[cluster_mask] * joint_center).sum(dim=-1)).mean()
            )
            prototype_labels.append(class_index)
            valid_out.append(bool(valid[cluster_index].item()))
            for source_index in member_indices.tolist():
                assignments_out.append(
                    {
                        "source_bank_index": int(source_index),
                        "sample_id": sample_ids[int(source_index)],
                        "ground_truth_class": class_index,
                        "cluster_within_class": cluster_index,
                        "prototype_index": prototype_index,
                    }
                )
        empty_or_small += int(
            (sizes < max(1, int(retrieval.kmeans_min_cluster_size))).sum().item()
        )

    if not prototype_labels:
        raise RuntimeError("No class-conditioned prototypes were produced")
    prototype_image_raw = torch.stack(image_prototypes)
    prototype_text_raw = torch.stack(text_prototypes)
    prototype_image_norm = F.normalize(prototype_image_raw, dim=-1, eps=base.EPS)
    prototype_text_norm = F.normalize(prototype_text_raw, dim=-1, eps=base.EPS)
    prototype_joint_norm = F.normalize(
        torch.cat([prototype_image_norm, prototype_text_norm], dim=-1), dim=-1, eps=base.EPS
    )
    retrieval.prototype_image_raw = prototype_image_raw.to(device)
    retrieval.prototype_text_raw = prototype_text_raw.to(device)
    retrieval.prototype_image_norm = prototype_image_norm.to(device)
    retrieval.prototype_text_norm = prototype_text_norm.to(device)
    retrieval.prototype_joint_norm = prototype_joint_norm.to(device)
    retrieval.prototype_size = torch.stack(sizes_out).to(device)
    retrieval.prototype_image_radius = torch.stack(image_radii).to(device)
    retrieval.prototype_text_radius = torch.stack(text_radii).to(device)
    retrieval.prototype_joint_radius = torch.stack(joint_radii).to(device)
    retrieval.prototype_cross_modal_coherence = (
        prototype_image_norm * prototype_text_norm
    ).sum(dim=-1).to(device)
    retrieval.prototype_valid_mask = torch.tensor(valid_out, dtype=torch.bool, device=device)
    retrieval.prototype_label = torch.tensor(prototype_labels, dtype=torch.long, device=device)
    retrieval.image_missing_placeholder_raw = image_placeholder.float().to(device)
    retrieval.text_missing_placeholder_raw = text_placeholder.float().to(device)
    retrieval._source_bank_size = int(image_bank_raw.shape[0])
    retrieval.num_empty_clusters = int(empty_or_small)
    retrieval.prototype_coherence_available = True
    retrieval.image_bank_raw = image_bank_raw.to(device)
    retrieval.text_bank_raw = text_bank_raw.to(device)
    retrieval.image_bank_norm = image_norm.to(device)
    retrieval.text_bank_norm = text_norm.to(device)
    return pd.DataFrame(assignments_out)


@torch.inference_mode()
def build_or_load_bank(task, cfg, model, processor, train_dataset, args, device, checkpoint_has_bank):
    cache_dir = args.output_root / "bank_cache" / task["checkpoint_sha256"]
    cache_bank = cache_dir / "prototype_bank.pt"
    cache_manifest = cache_dir / "bank_manifest.json"
    adjacent_bank = Path(task["saved_training_bank_candidate"])
    adjacent_manifest = adjacent_bank.with_name("bank_manifest.json")

    candidates = [
        (adjacent_bank, adjacent_manifest, "checkpoint_companion"),
        (cache_bank, cache_manifest, "analysis_cache"),
    ]
    for bank_path, manifest_path, source in candidates:
        is_compatible, reason = compatible_bank(bank_path, manifest_path, task, cfg)
        if is_compatible:
            payload = torch.load(bank_path, map_location="cpu")
            install_bank_payload(model, payload, device)
            manifest = json.loads(manifest_path.read_text())
            manifest["loaded_from"] = source
            return manifest

    cache_dir.mkdir(parents=True, exist_ok=True)
    wrapped = IndexedDataset(train_dataset, task["dataset"], "train")
    loader = DataLoader(
        wrapped,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=list_collate,
    )
    image_bank = []
    text_bank = []
    label_bank = []
    sample_ids = []
    image_missing_placeholders = []
    text_missing_placeholders = []
    text_to_image_queries = []
    image_to_text_queries = []
    scanned = 0
    for rows in tqdm(loader, desc=f"[{task['setting_id']}] train bank", unit="batch"):
        batch = move_batch(rows_to_batch(rows, processor), device)
        with base.autocast_context(device):
            image_features, text_features = model.encode_features(batch)
        image_features = image_features.float()
        text_features = text_features.float()
        missing = batch["missing_types"]
        complete = missing == 0
        image_missing = missing == 2
        text_missing = missing == 1
        scanned += len(rows)
        if bool(complete.any().item()):
            image_bank.append(image_features[complete].cpu())
            text_bank.append(text_features[complete].cpu())
            label_bank.append(batch["labels"][complete].cpu())
            sample_ids.extend(
                row["sample_id"] for row, keep in zip(rows, complete.cpu().tolist()) if keep
            )
        if bool(image_missing.any().item()):
            image_missing_placeholders.append(image_features[image_missing].cpu())
            text_to_image_queries.append(text_features[image_missing].cpu())
        if bool(text_missing.any().item()):
            text_missing_placeholders.append(text_features[text_missing].cpu())
            image_to_text_queries.append(image_features[text_missing].cpu())
    if scanned != len(train_dataset) or not image_bank:
        raise RuntimeError(f"Invalid train bank scan: scanned={scanned}, expected={len(train_dataset)}")
    image_bank = torch.cat(image_bank)
    text_bank = torch.cat(text_bank)
    labels = torch.cat(label_bank)
    image_placeholder = (
        torch.cat(image_missing_placeholders).mean(dim=0)
        if image_missing_placeholders
        else image_bank.mean(dim=0)
    )
    text_placeholder = (
        torch.cat(text_missing_placeholders).mean(dim=0)
        if text_missing_placeholders
        else text_bank.mean(dim=0)
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(args.kmeans_seed))
    retrieval = model.retrieval_completion
    assignments = deterministic_install_label_bank(
        retrieval=retrieval,
        image_bank_raw=image_bank,
        text_bank_raw=text_bank,
        labels=labels,
        sample_ids=sample_ids,
        num_classes=int(cfg.dataset.NUM_CLASSES),
        multi_label=bool(cfg.dataset.MULTI_LABEL),
        image_placeholder=image_placeholder,
        text_placeholder=text_placeholder,
        generator=generator,
        device=device,
    )
    retrieval.compute_adaptive_stats(
        text_to_image_queries=torch.cat(text_to_image_queries) if text_to_image_queries else None,
        image_to_text_queries=torch.cat(image_to_text_queries) if image_to_text_queries else None,
        device=device,
    )
    payload = {name: getattr(retrieval, name).detach().cpu() for name in REQUIRED_BANK_TENSORS}
    payload.update(
        {
            "source_bank_size": int(image_bank.shape[0]),
            "source_labels": labels,
            "retrieval_sim_stats": copy.deepcopy(retrieval.retrieval_sim_stats),
            "prototype_coherence_available": True,
            "kmeans_seed": int(args.kmeans_seed),
        }
    )
    temporary_bank = cache_bank.with_suffix(".pt.tmp")
    torch.save(payload, temporary_bank)
    temporary_bank.replace(cache_bank)
    assignments.to_parquet(cache_dir / "cluster_assignments.parquet", index=False)
    manifest = {
        "dataset": task["dataset"],
        "setting": task["setting"],
        "checkpoint": task["checkpoint"],
        "checkpoint_sha256": task["checkpoint_sha256"],
        "config_sha256": task["config_sha256"],
        "num_classes": int(cfg.dataset.NUM_CLASSES),
        "multi_label": bool(cfg.dataset.MULTI_LABEL),
        "train_split_only": True,
        "train_scans": 1,
        "train_samples_scanned": scanned,
        "complete_training_samples": int(image_bank.shape[0]),
        "prototype_slots": int(retrieval.prototype_bank_size),
        "valid_prototypes": int(retrieval.num_valid_prototypes),
        "kmeans_seed": int(args.kmeans_seed),
        "kmeans_generator": "independent torch.Generator(device='cpu')",
        "checkpoint_contains_bank_tensors": bool(checkpoint_has_bank),
        "saved_checkpoint_bank_used": False,
        "loaded_from": "rebuilt_train_split",
        "bank_file": str(cache_bank.resolve()),
        "bank_sha256": sha256_file(cache_bank),
        "cluster_assignments": str((cache_dir / "cluster_assignments.parquet").resolve()),
        "adaptive_thresholds": copy.deepcopy(retrieval.retrieval_sim_stats),
    }
    atomic_json(cache_manifest, manifest)
    return manifest


def archived_router(task):
    path = Path(task["checkpoint"]).parent / "router_config.json"
    if not path.is_file():
        return {"complete": 0.0, "text_missing": 0.0, "image_missing": 0.0}
    payload = json.loads(path.read_text())
    return {
        "complete": float(payload.get("complete", 0.0)),
        "text_missing": float(payload.get("text_missing", 0.0)),
        "image_missing": float(payload.get("image_missing", 0.0)),
    }


def fuse_logits(main, completed, missing_types, rhos):
    final = main.float().clone()
    for name, code in (("text_missing", 1), ("image_missing", 2)):
        mask = missing_types == code
        if bool(mask.any().item()):
            rho = float(rhos.get(name, 0.0))
            final[mask] = (1.0 - rho) * main[mask].float() + rho * completed[mask].float()
    return final


@torch.inference_mode()
def cache_official_split(task, split, dataset, model, processor, args, device, router):
    wrapped = IndexedDataset(dataset, task["dataset"], split)
    loader = DataLoader(
        wrapped,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=list_collate,
    )
    metadata = {key: [] for key in ("sample_id", "dataset_index", "image_index", "text_index")}
    images = []
    texts = []
    labels = []
    missing_types = []
    main_logits = []
    official_completed = []
    official_confidence = []
    official_strength = []
    max_logit_difference = 0.0
    feature_dim = int(model.cls_head.in_features // 2)
    if feature_dim * 2 != int(model.cls_head.in_features):
        raise RuntimeError("Expected equal image/text feature dimensions")

    for rows in tqdm(loader, desc=f"[{task['setting_id']}] cache {split}", unit="batch"):
        batch = move_batch(rows_to_batch(rows, processor), device)
        labels.append(batch["labels"].cpu())
        missing_types.append(batch["missing_types"].cpu())
        model_batch = {key: value for key, value in batch.items() if key != "labels"}
        with base.autocast_context(device):
            outputs = model(model_batch)
            diagnostic_main = model.cls_head(outputs["main_features"]).float()
        official_main = outputs["logits"].float()
        main_features = outputs["main_features"].float()
        max_logit_difference = max(
            max_logit_difference,
            float((official_main - diagnostic_main).abs().max().item()),
        )
        image_features = main_features[:, :feature_dim]
        text_features = main_features[:, feature_dim:]
        if "cf_logits" in outputs:
            official_cf = outputs["cf_logits"].float()
            confidence = outputs.get("proto_conf", None)
        else:
            cf_image, cf_text, stats = model.retrieval_completion(
                image_features=image_features,
                text_features=text_features,
                missing_types=batch["missing_types"],
                is_training=False,
                epoch=model.current_epoch,
                labels=None,
                query_logits=official_main,
                multi_label=bool(model.cfg.MULTI_LABEL),
                force=True,
            )
            official_cf = model.cls_head(torch.cat([cf_image, cf_text], dim=-1)).float()
            confidence = stats.get("proto_conf_per_sample", None)
        if confidence is None:
            confidence = torch.zeros(len(rows), device=device)
        strength = torch.zeros(len(rows), device=device, dtype=torch.float32)
        text_missing = batch["missing_types"] == 1
        image_missing = batch["missing_types"] == 2
        lambda_text = (
            model.retrieval_completion.lambda_max_text
            if model.retrieval_completion.lambda_max_text is not None
            else model.retrieval_completion.lambda_max
        )
        lambda_image = (
            model.retrieval_completion.lambda_max_image
            if model.retrieval_completion.lambda_max_image is not None
            else model.retrieval_completion.lambda_max
        )
        strength[text_missing] = float(lambda_text) * confidence.float()[text_missing]
        strength[image_missing] = float(lambda_image) * confidence.float()[image_missing]
        images.append(image_features.cpu())
        texts.append(text_features.cpu())
        main_logits.append(official_main.cpu())
        official_completed.append(official_cf.cpu())
        official_confidence.append(confidence.float().cpu())
        official_strength.append(strength.cpu())
        for row in rows:
            for key in metadata:
                metadata[key].append(row[key])
    cache = {
        **metadata,
        "image_features": torch.cat(images),
        "text_features": torch.cat(texts),
        "labels": torch.cat(labels),
        "missing_types": torch.cat(missing_types).long(),
        "main_logits": torch.cat(main_logits),
        "official_completed_logits": torch.cat(official_completed),
        "official_confidence": torch.cat(official_confidence),
        "official_strength": torch.cat(official_strength),
        "main_logits_max_abs_difference": max_logit_difference,
    }
    cache["official_final_logits"] = fuse_logits(
        cache["main_logits"], cache["official_completed_logits"], cache["missing_types"], router
    )
    return cache


@torch.inference_mode()
def retrieve_global(cache, retrieval, args, device, description):
    count = int(cache["main_logits"].shape[0])
    feature_dim = int(cache["image_features"].shape[1])
    top_k = int(retrieval.top_k)
    trace = GlobalTrace(
        retrieved_image=torch.zeros((count, feature_dim), dtype=torch.float32),
        retrieved_text=torch.zeros((count, feature_dim), dtype=torch.float32),
        selected_indices=torch.full((count, top_k), -1, dtype=torch.long),
        selected_classes=torch.full((count, top_k), -1, dtype=torch.long),
        raw_cosines=torch.full((count, top_k), float("nan"), dtype=torch.float32),
        aggregation_weights=torch.zeros((count, top_k), dtype=torch.float32),
        retrieval_confidence=torch.zeros(count, dtype=torch.float32),
    )
    valid_indices = torch.nonzero(
        retrieval.prototype_valid_mask.to(device), as_tuple=False
    ).flatten()
    if valid_indices.numel() == 0:
        raise RuntimeError("Global retrieval requires at least one valid prototype")
    prototype_labels = retrieval.prototype_label.to(device)[valid_indices]
    actual_k = min(top_k, int(valid_indices.numel()))
    temperature = max(float(retrieval.temperature), base.EPS)

    for start in tqdm(range(0, count, args.batch_size), desc=description, unit="batch"):
        end = min(count, start + args.batch_size)
        missing = cache["missing_types"][start:end].to(device)
        image = cache["image_features"][start:end].to(device).float()
        text = cache["text_features"][start:end].to(device).float()
        for code, missing_side in ((1, "text"), (2, "image")):
            mask = missing == code
            if not bool(mask.any().item()):
                continue
            if missing_side == "text":
                query = image[mask]
                keys = retrieval.prototype_image_norm.to(device)[valid_indices].float()
                donors = retrieval.prototype_text_raw.to(device)[valid_indices].float()
                direction = retrieval.IMAGE_TO_TEXT
            else:
                query = text[mask]
                keys = retrieval.prototype_text_norm.to(device)[valid_indices].float()
                donors = retrieval.prototype_image_raw.to(device)[valid_indices].float()
                direction = retrieval.TEXT_TO_IMAGE
            raw = F.normalize(query, dim=-1, eps=base.EPS) @ keys.T
            similarities, local_indices = raw.topk(k=actual_k, dim=-1)
            weights = F.softmax(similarities / temperature, dim=-1)
            retrieved = (weights.unsqueeze(-1) * donors[local_indices]).sum(dim=1)
            mean_similarity = (weights * similarities).sum(dim=-1)
            low, high = retrieval._similarity_thresholds(direction)
            confidence = ((mean_similarity - low) / (high - low + base.EPS)).clamp(0.0, 1.0)
            absolute = torch.nonzero(mask, as_tuple=False).flatten().cpu() + start
            global_indices = valid_indices[local_indices]
            classes = prototype_labels[local_indices]
            if actual_k < top_k:
                padded_indices = torch.full((len(absolute), top_k), -1, device=device, dtype=torch.long)
                padded_classes = padded_indices.clone()
                padded_sims = torch.full((len(absolute), top_k), float("nan"), device=device)
                padded_weights = torch.zeros((len(absolute), top_k), device=device)
                padded_indices[:, :actual_k] = global_indices
                padded_classes[:, :actual_k] = classes
                padded_sims[:, :actual_k] = similarities
                padded_weights[:, :actual_k] = weights
                global_indices, classes = padded_indices, padded_classes
                similarities, weights = padded_sims, padded_weights
            trace.selected_indices[absolute] = global_indices.cpu()
            trace.selected_classes[absolute] = classes.cpu()
            trace.raw_cosines[absolute] = similarities.cpu()
            trace.aggregation_weights[absolute] = weights.cpu()
            trace.retrieval_confidence[absolute] = confidence.cpu()
            if missing_side == "text":
                trace.retrieved_text[absolute] = retrieved.cpu()
            else:
                trace.retrieved_image[absolute] = retrieved.cpu()
    return trace


@torch.inference_mode()
def global_completed_logits(cache, trace, alpha, model, args, device, description):
    count = int(cache["main_logits"].shape[0])
    completed = cache["main_logits"].float().clone()
    for start in tqdm(range(0, count, args.batch_size), desc=description, unit="batch"):
        end = min(count, start + args.batch_size)
        image = cache["image_features"][start:end].to(device).float()
        text = cache["text_features"][start:end].to(device).float()
        missing = cache["missing_types"][start:end].to(device)
        text_mask = missing == 1
        image_mask = missing == 2
        if bool(text_mask.any().item()):
            donors = trace.retrieved_text[start:end].to(device)[text_mask]
            text[text_mask] = (1.0 - float(alpha)) * text[text_mask] + float(alpha) * donors
        if bool(image_mask.any().item()):
            donors = trace.retrieved_image[start:end].to(device)[image_mask]
            image[image_mask] = (1.0 - float(alpha)) * image[image_mask] + float(alpha) * donors
        changed = text_mask | image_mask
        if bool(changed.any().item()):
            with base.autocast_context(device):
                logits = model.cls_head(torch.cat([image, text], dim=-1)).float()
            batch_main = cache["main_logits"][start:end].to(device).float()
            logits[~changed] = batch_main[~changed]
            completed[start:end] = logits.cpu()
    return completed


def group_mask(missing_types, group):
    codes = GROUP_CODES[group]
    if codes is None:
        return torch.ones_like(missing_types, dtype=torch.bool)
    mask = torch.zeros_like(missing_types, dtype=torch.bool)
    for code in codes:
        mask |= missing_types == code
    return mask


def formal_score(evaluator, logits, labels, mask=None):
    if mask is None:
        mask = torch.ones(logits.shape[0], dtype=torch.bool)
    if not bool(mask.any().item()):
        return float("nan")
    return float(evaluator(logits[mask].float(), labels[mask]).item() * 100.0)


def choose_rhos(cache, completed, evaluator):
    rhos = {"complete": 0.0, "text_missing": 0.0, "image_missing": 0.0}
    rows = []
    for direction, code in (("text_missing", 1), ("image_missing", 2)):
        mask = cache["missing_types"] == code
        if not bool(mask.any().item()):
            continue
        best_score = -float("inf")
        best_rho = 0.0
        for rho in RHO_GRID:
            fused = (
                (1.0 - float(rho)) * cache["main_logits"][mask].float()
                + float(rho) * completed[mask].float()
            )
            score = formal_score(evaluator, fused, cache["labels"][mask])
            rows.append(
                {
                    "row_type": "rho_scan",
                    "missing_direction": direction,
                    "rho": float(rho),
                    "direction_metric": score,
                }
            )
            if score > best_score + 1.0e-12:
                best_score = score
                best_rho = float(rho)
        rhos[direction] = best_rho
    final = fuse_logits(cache["main_logits"], completed, cache["missing_types"], rhos)
    return rhos, final, rows


def select_validation_configuration(task, cache, completed_by_alpha, evaluator):
    all_rows = []
    candidates = []
    for alpha in ALPHA_GRID:
        completed = completed_by_alpha[alpha_key(alpha)]
        rhos, final, rho_rows = choose_rhos(cache, completed, evaluator)
        for row in rho_rows:
            all_rows.append({"alpha": alpha, **row})
        candidate = {
            "alpha": alpha,
            "rho_text_missing": rhos["text_missing"],
            "rho_image_missing": rhos["image_missing"],
            "main_validation_metric": formal_score(
                evaluator, cache["main_logits"], cache["labels"]
            ),
            "completed_validation_metric": formal_score(evaluator, completed, cache["labels"]),
            "final_validation_metric": formal_score(evaluator, final, cache["labels"]),
            "main_validation_overall_missing_metric": formal_score(
                evaluator,
                cache["main_logits"],
                cache["labels"],
                group_mask(cache["missing_types"], "overall_missing"),
            ),
            "final_validation_overall_missing_metric": formal_score(
                evaluator,
                final,
                cache["labels"],
                group_mask(cache["missing_types"], "overall_missing"),
            ),
        }
        candidates.append((candidate, final))
        all_rows.append(
            {
                "row_type": "alpha_summary",
                "missing_direction": "overall",
                "alpha": alpha,
                "rho": float("nan"),
                "direction_metric": float("nan"),
                **candidate,
            }
        )
    selected, selected_final = max(
        candidates,
        key=lambda pair: (
            pair[0]["final_validation_metric"],
            pair[0]["completed_validation_metric"],
            -pair[0]["alpha"],
        ),
    )
    selected = {
        **selected,
        "selection_split": "validation",
        "selection_metric": task["metric"],
        "alpha_shared_across_missing_directions": True,
        "beta": 0.0,
    }
    return selected, selected_final, pd.DataFrame(all_rows)


def task_predictions(logits, multi_label):
    if multi_label:
        return (logits.float() > 0).long()
    return logits.argmax(dim=-1).long()


def sample_correct(logits, labels, multi_label):
    predictions = task_predictions(logits, multi_label)
    if multi_label:
        return predictions.eq((labels > 0).long()).all(dim=-1)
    return predictions.eq(labels.long())


def correction_counts(main, other, labels, multi_label, mask):
    main_ok = sample_correct(main, labels, multi_label)[mask]
    other_ok = sample_correct(other, labels, multi_label)[mask]
    corrected = int((~main_ok & other_ok).sum().item())
    corrupted = int((main_ok & ~other_ok).sum().item())
    result = {
        "main_wrong_to_branch_correct": corrected,
        "main_correct_to_branch_wrong": corrupted,
        "net_correction": corrected - corrupted,
        "correction_basis": "exact_multilabel_match" if multi_label else "top1",
    }
    if multi_label:
        main_labels = task_predictions(main, True)[mask]
        other_labels = task_predictions(other, True)[mask]
        truth = (labels[mask] > 0).long()
        main_label_ok = main_labels.eq(truth)
        other_label_ok = other_labels.eq(truth)
        result.update(
            {
                "label_decisions_wrong_to_correct": int((~main_label_ok & other_label_ok).sum().item()),
                "label_decisions_correct_to_wrong": int((main_label_ok & ~other_label_ok).sum().item()),
            }
        )
    else:
        result.update(
            {"label_decisions_wrong_to_correct": corrected, "label_decisions_correct_to_wrong": corrupted}
        )
    return result


def distribution(values, prefix):
    values = values.float()
    values = values[torch.isfinite(values)]
    if values.numel() == 0:
        return {f"{prefix}_{name}": float("nan") for name in ("mean", "median", "std", "p05", "p95")}
    return {
        f"{prefix}_mean": float(values.mean().item()),
        f"{prefix}_median": float(values.median().item()),
        f"{prefix}_std": float(values.std(unbiased=False).item()),
        f"{prefix}_p05": float(torch.quantile(values, 0.05).item()),
        f"{prefix}_p95": float(torch.quantile(values, 0.95).item()),
    }


def retrieved_hit_mask(trace, labels, multi_label):
    selected = trace.selected_classes
    if multi_label:
        safe = selected.clamp_min(0)
        positives = labels > 0
        gathered = positives.gather(1, safe.clamp_max(positives.shape[1] - 1))
        return (gathered & selected.ge(0)).any(dim=-1)
    return selected.eq(labels.long().unsqueeze(1)).any(dim=-1)


def result_rows(task, cache, methods, evaluator, trace, selected):
    rows = []
    missing_mask = group_mask(cache["missing_types"], "overall_missing")
    hit = retrieved_hit_mask(trace, cache["labels"], task["multi_label"])
    for method_name, payload in methods.items():
        main = payload["main"]
        completed = payload["completed"]
        final = payload["final"]
        confidence = payload.get("confidence", torch.zeros(len(main)))
        strength = payload.get("strength", torch.zeros(len(main)))
        for group in GROUP_CODES:
            mask = group_mask(cache["missing_types"], group)
            completed_corrections = correction_counts(
                main, completed, cache["labels"], task["multi_label"], mask
            )
            final_corrections = correction_counts(
                main, final, cache["labels"], task["multi_label"], mask
            )
            row = {
                "task_index": task["task_index"],
                "setting_id": task["setting_id"],
                "dataset": task["dataset"],
                "setting": task["setting"],
                "metric": task["metric"],
                "method": method_name,
                "group": group,
                "sample_count": int(mask.sum().item()),
                "main_metric": formal_score(evaluator, main, cache["labels"], mask),
                "completed_metric": formal_score(evaluator, completed, cache["labels"], mask),
                "final_metric": formal_score(evaluator, final, cache["labels"], mask),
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
                "retrieved_class_hit_rate": (
                    float(hit[mask].float().mean().item())
                    if method_name == "global_fixed" and bool(mask.any().item())
                    else float("nan")
                ),
            }
            relevant_confidence = confidence[mask & missing_mask]
            relevant_strength = strength[mask & missing_mask]
            row.update(distribution(relevant_confidence, "retrieval_confidence"))
            row.update(distribution(relevant_strength, "completion_strength"))
            rows.append(row)
    return pd.DataFrame(rows)


def json_list(tensor):
    if tensor.ndim == 0:
        return json.dumps(tensor.item())
    return json.dumps(tensor.tolist(), separators=(",", ":"))


def write_per_sample(task, cache, trace, methods, selected, path):
    main = methods["main_only"]["main"]
    official = methods["current_official"]
    global_method = methods["global_fixed"]
    main_correct = sample_correct(main, cache["labels"], task["multi_label"])
    official_correct = sample_correct(official["final"], cache["labels"], task["multi_label"])
    global_completed_correct = sample_correct(
        global_method["completed"], cache["labels"], task["multi_label"]
    )
    global_final_correct = sample_correct(
        global_method["final"], cache["labels"], task["multi_label"]
    )
    hits = retrieved_hit_mask(trace, cache["labels"], task["multi_label"])
    rows = []
    direction_names = {0: "complete", 1: "text_missing", 2: "image_missing"}
    for index in range(len(main)):
        missing_code = int(cache["missing_types"][index].item())
        rows.append(
            {
                "task_index": task["task_index"],
                "setting_id": task["setting_id"],
                "dataset": task["dataset"],
                "setting": task["setting"],
                "sample_id": cache["sample_id"][index],
                "dataset_index": cache["dataset_index"][index],
                "image_index": cache["image_index"][index],
                "text_index": cache["text_index"][index],
                "missing_direction": direction_names[missing_code],
                "ground_truth_json": json_list(cache["labels"][index]),
                "main_logits_json": json_list(main[index]),
                "official_completed_logits_json": json_list(official["completed"][index]),
                "official_final_logits_json": json_list(official["final"][index]),
                "global_completed_logits_json": json_list(global_method["completed"][index]),
                "global_final_logits_json": json_list(global_method["final"][index]),
                "main_prediction_json": json_list(task_predictions(main[index], task["multi_label"])),
                "official_final_prediction_json": json_list(
                    task_predictions(official["final"][index], task["multi_label"])
                ),
                "global_completed_prediction_json": json_list(
                    task_predictions(global_method["completed"][index], task["multi_label"])
                ),
                "global_final_prediction_json": json_list(
                    task_predictions(global_method["final"][index], task["multi_label"])
                ),
                "main_correct": bool(main_correct[index].item()),
                "official_final_correct": bool(official_correct[index].item()),
                "global_completed_correct": bool(global_completed_correct[index].item()),
                "global_final_correct": bool(global_final_correct[index].item()),
                "selected_prototype_indices": trace.selected_indices[index].tolist(),
                "selected_prototype_classes": trace.selected_classes[index].tolist(),
                "raw_cosine_similarities": trace.raw_cosines[index].tolist(),
                "aggregation_weights": trace.aggregation_weights[index].tolist(),
                "retrieved_ground_truth_class_hit": bool(hits[index].item()),
                "retrieval_confidence": float(trace.retrieval_confidence[index].item()),
                "completion_strength": float(selected["alpha"] if missing_code in (1, 2) else 0.0),
                "rho": float(
                    selected["rho_text_missing"]
                    if missing_code == 1
                    else selected["rho_image_missing"] if missing_code == 2 else 0.0
                ),
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def run_one_setting(task, args):
    start_time = time.time()
    setting_dir = Path(task["setting_output_dir"])
    success_path = setting_dir / "result.json"
    if success_path.is_file() and not args.force:
        existing = json.loads(success_path.read_text())
        if existing.get("status") == "success":
            print(f"SKIPPED completed {task['setting_id']}")
            return 0
    setting_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(
        setting_dir / "command.json",
        {"argv": sys.argv, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
    )
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("A per-setting formal run requires CUDA")
    base.seed_everything(args.seed)

    cfg, model, processor, datasets, checkpoint_has_bank = load_model_and_datasets(
        task, args, device
    )
    if str(model.retrieval_completion.prototype_mode) != "label_kmeans":
        raise RuntimeError("Expected label_kmeans retrieval for controlled comparison")
    bank_manifest = build_or_load_bank(
        task, cfg, model, processor, datasets["train"], args, device, checkpoint_has_bank
    )
    router = archived_router(task)
    validation = cache_official_split(
        task, "validation", datasets["val"], model, processor, args, device, router
    )
    test = cache_official_split(
        task, "test", datasets["test"], model, processor, args, device, router
    )
    evaluator = Evaluator(cfg.test)
    main_test_score = formal_score(evaluator, test["main_logits"], test["labels"])
    score_difference = abs(main_test_score - float(task["original_test_main"]))
    logit_difference = max(
        float(validation["main_logits_max_abs_difference"]),
        float(test["main_logits_max_abs_difference"]),
    )
    reproduction = {
        "main_logits_max_abs_difference": logit_difference,
        "recomputed_main_test_metric": main_test_score,
        "archived_main_test_metric": float(task["original_test_main"]),
        "main_test_metric_abs_difference": score_difference,
        "score_tolerance_percentage_points": float(args.score_tolerance),
        "passed": logit_difference <= 1.0e-5 and score_difference <= args.score_tolerance,
    }
    atomic_json(setting_dir / "main_reproduction.json", reproduction)
    if not reproduction["passed"]:
        raise RuntimeError(
            "Main reproduction failed; global comparison was not run: "
            f"logit_diff={logit_difference:.3e}, score_diff={score_difference:.6f} pp"
        )

    validation_trace = retrieve_global(
        validation,
        model.retrieval_completion,
        args,
        device,
        f"[{task['setting_id']}] validation global retrieval",
    )
    validation_completed = {}
    for alpha in ALPHA_GRID:
        validation_completed[alpha_key(alpha)] = global_completed_logits(
            validation,
            validation_trace,
            alpha,
            model,
            args,
            device,
            f"[{task['setting_id']}] validation alpha={alpha:g}",
        )
    selected, _, validation_grid = select_validation_configuration(
        task, validation, validation_completed, evaluator
    )
    validation_grid.insert(0, "task_index", task["task_index"])
    validation_grid.insert(1, "setting_id", task["setting_id"])
    validation_grid.insert(2, "dataset", task["dataset"])
    validation_grid.insert(3, "setting", task["setting"])
    validation_grid.insert(4, "metric", task["metric"])
    validation_grid.to_csv(setting_dir / "validation_grid.csv", index=False)
    atomic_json(setting_dir / "selected_configuration.json", selected)

    test_trace = retrieve_global(
        test,
        model.retrieval_completion,
        args,
        device,
        f"[{task['setting_id']}] test global retrieval",
    )
    test_global_completed = global_completed_logits(
        test,
        test_trace,
        selected["alpha"],
        model,
        args,
        device,
        f"[{task['setting_id']}] test selected alpha={selected['alpha']:g}",
    )
    selected_rhos = {
        "complete": 0.0,
        "text_missing": selected["rho_text_missing"],
        "image_missing": selected["rho_image_missing"],
    }
    test_global_final = fuse_logits(
        test["main_logits"], test_global_completed, test["missing_types"], selected_rhos
    )
    missing = test["missing_types"].ne(0)
    global_strength = torch.zeros(len(missing), dtype=torch.float32)
    global_strength[missing] = float(selected["alpha"])
    methods = {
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
            "rhos": router,
            "alpha": float("nan"),
        },
        "global_fixed": {
            "main": test["main_logits"],
            "completed": test_global_completed,
            "final": test_global_final,
            "confidence": test_trace.retrieval_confidence,
            "strength": global_strength,
            "rhos": selected_rhos,
            "alpha": selected["alpha"],
        },
    }
    test_results = result_rows(task, test, methods, evaluator, test_trace, selected)
    test_results.to_csv(setting_dir / "test_results.csv", index=False)
    selected_frame = pd.DataFrame([{**task, **selected}])
    selected_frame.to_csv(setting_dir / "selected_configuration.csv", index=False)

    logits_cache = {
        "labels": validation["labels"],
        "missing_types": validation["missing_types"],
        "main_logits": validation["main_logits"],
        "official_completed_logits": validation["official_completed_logits"],
        "official_final_logits": validation["official_final_logits"],
        "global_completed_logits_by_alpha": validation_completed,
    }
    torch.save(logits_cache, setting_dir / "validation_logits_cache.pt")
    torch.save(
        {
            "labels": test["labels"],
            "missing_types": test["missing_types"],
            "main_logits": test["main_logits"],
            "official_completed_logits": test["official_completed_logits"],
            "official_final_logits": test["official_final_logits"],
            "global_completed_logits": test_global_completed,
            "global_final_logits": test_global_final,
        },
        setting_dir / "test_logits_cache.pt",
    )
    per_sample_path = args.output_root / "per_sample_diagnostics" / f"{task['task_slug']}.parquet"
    write_per_sample(task, test, test_trace, methods, selected, per_sample_path)
    global_overall = test_results[
        (test_results.method == "global_fixed") & (test_results.group == "overall")
    ].iloc[0]
    official_overall = test_results[
        (test_results.method == "current_official") & (test_results.group == "overall")
    ].iloc[0]
    result = {
        "status": "success",
        "task_index": task["task_index"],
        "setting_id": task["setting_id"],
        "dataset": task["dataset"],
        "setting": task["setting"],
        "metric": task["metric"],
        "gpu_label": args.gpu_label,
        "elapsed_seconds": time.time() - start_time,
        "checkpoint": task["checkpoint"],
        "checkpoint_sha256": task["checkpoint_sha256"],
        "bank_manifest": bank_manifest,
        "main_reproduction": reproduction,
        "selected_configuration": selected,
        "main_test_metric": float(global_overall.main_metric),
        "official_final_test_metric": float(official_overall.final_metric),
        "global_final_test_metric": float(global_overall.final_metric),
        "global_delta_vs_main": float(global_overall.final_metric - global_overall.main_metric),
        "per_sample_diagnostics": str(per_sample_path.resolve()),
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    atomic_json(success_path, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def task_from_identifier(frame, identifier):
    identifier = str(identifier)
    mask = frame.setting_id.eq(identifier) | frame.task_slug.eq(identifier)
    if identifier.isdigit():
        mask |= frame.task_index.eq(int(identifier))
    matches = frame[mask]
    if len(matches) != 1:
        raise ValueError(f"Expected one checkpoint for --setting-id={identifier!r}, found {len(matches)}")
    return matches.iloc[0].to_dict()


def elapsed_text(seconds):
    if not math.isfinite(seconds):
        return "unknown"
    seconds = max(0, int(seconds))
    return f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


def status_paths(output_root):
    return (
        output_root / "run_status.csv",
        output_root / "completed_settings.txt",
        output_root / "failed_settings.txt",
    )


def persist_status(output_root, statuses):
    rows = [statuses[key] for key in sorted(statuses)]
    frame = pd.DataFrame(rows)
    status_path, completed_path, failed_path = status_paths(output_root)
    atomic_csv(status_path, frame)
    completed = frame[
        frame.status.eq("success")
        | (frame.status.eq("skipped") & frame.skip_reason.eq("already_completed"))
    ].setting_id.tolist()
    failed = frame[frame.status.eq("failed")].setting_id.tolist()
    completed_path.write_text("".join(f"{value}\n" for value in completed))
    failed_path.write_text("".join(f"{value}\n" for value in failed))


def print_progress(statuses, start_time, total):
    counts = pd.Series([row["status"] for row in statuses.values()]).value_counts().to_dict()
    finished = counts.get("success", 0) + counts.get("failed", 0) + counts.get("skipped", 0)
    durations = [
        float(row["elapsed_seconds"])
        for row in statuses.values()
        if row["status"] in {"success", "failed"} and float(row.get("elapsed_seconds", 0)) > 0
    ]
    remaining = total - finished
    average = float(np.mean(durations)) if durations else float("nan")
    eta = average * remaining / max(1, min(8, remaining)) if durations else float("nan")
    running = [
        f"{row['setting_id']}@GPU{row['gpu']}" for row in statuses.values() if row["status"] == "running"
    ]
    print(
        f"[{finished}/{total}] pending={counts.get('pending', 0)} "
        f"running={counts.get('running', 0)} success={counts.get('success', 0)} "
        f"failed={counts.get('failed', 0)} skipped={counts.get('skipped', 0)} "
        f"elapsed={elapsed_text(time.time()-start_time)} ETA={elapsed_text(eta)} "
        f"active={','.join(running) or '-'}",
        flush=True,
    )


def run_scheduler(tasks, gpu_labels, args, statuses, overall_total, start_time):
    pending = list(tasks)
    active = {}
    logs_dir = args.output_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    free_gpus = list(gpu_labels)
    while pending or active:
        while pending and free_gpus:
            task = pending.pop(0)
            task_index = int(task["task_index"])
            gpu = free_gpus.pop(0)
            log_path = logs_dir / f"{task['task_slug']}.log"
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--setting-id",
                task["setting_id"],
                "--output-root",
                str(args.output_root),
                "--source-manifest",
                str(args.source_manifest),
                "--gpu",
                "0",
                "--gpu-label",
                str(gpu),
                "--batch-size",
                str(args.batch_size),
                "--num-workers",
                str(args.num_workers),
                "--seed",
                str(args.seed),
                "--kmeans-seed",
                str(args.kmeans_seed),
                "--score-tolerance",
                str(args.score_tolerance),
            ]
            if args.force:
                command.append("--force")
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
            log_handle = log_path.open("a")
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=environment,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
            active[task_index] = {
                "process": process,
                "gpu": gpu,
                "task": task,
                "log_handle": log_handle,
                "start": time.time(),
            }
            statuses[task_index].update(
                {
                    "status": "running",
                    "gpu": str(gpu),
                    "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "log": str(log_path.resolve()),
                }
            )
            print(
                f"[{task_index}/{overall_total}] RUNNING dataset={task['dataset']} "
                f"setting={task['setting']} checkpoint={Path(task['checkpoint']).name} GPU={gpu}",
                flush=True,
            )
            persist_status(args.output_root, statuses)

        time.sleep(2)
        for task_index, item in list(active.items()):
            exit_code = item["process"].poll()
            if exit_code is None:
                continue
            item["log_handle"].close()
            elapsed = time.time() - item["start"]
            task = item["task"]
            result_path = Path(task["setting_output_dir"]) / "result.json"
            success = exit_code == 0 and result_path.is_file()
            statuses[task_index].update(
                {
                    "status": "success" if success else "failed",
                    "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "elapsed_seconds": elapsed,
                    "exit_code": int(exit_code),
                    "error": "" if success else f"exit code {exit_code}; see {statuses[task_index]['log']}",
                }
            )
            print(
                f"[{task_index}/{overall_total}] {'SUCCESS' if success else 'FAILED'} "
                f"dataset={task['dataset']} setting={task['setting']} GPU={item['gpu']} "
                f"elapsed={elapsed_text(elapsed)}",
                flush=True,
            )
            free_gpus.append(item["gpu"])
            del active[task_index]
            persist_status(args.output_root, statuses)
        print_progress(statuses, start_time, overall_total)
    return all(statuses[int(task["task_index"])]["status"] == "success" for task in tasks)


def run_all(frame, args):
    gpu_labels = [value.strip() for value in args.gpus.split(",") if value.strip()]
    if not gpu_labels:
        raise ValueError("--gpus must contain at least one GPU")
    args.output_root.mkdir(parents=True, exist_ok=True)
    previous_status_path = args.output_root / "run_status.csv"
    previous = {}
    if previous_status_path.is_file():
        try:
            previous_frame = pd.read_csv(previous_status_path).fillna("")
            previous = {
                int(row.task_index): row._asdict()
                for row in previous_frame.itertuples(index=False)
            }
        except Exception:
            previous = {}
    statuses = {}
    for task in frame.to_dict("records"):
        result_path = Path(task["setting_output_dir"]) / "result.json"
        completed = False
        if result_path.is_file():
            try:
                completed = json.loads(result_path.read_text()).get("status") == "success"
            except Exception:
                completed = False
        task_index = int(task["task_index"])
        prior_state = str(previous.get(task_index, {}).get("status", ""))
        failure_exists = (Path(task["setting_output_dir"]) / "failure.json").is_file()
        if completed and not args.force:
            initial_status = "skipped"
            skip_reason = "already_completed"
        elif (prior_state in {"failed", "running"} or failure_exists) and not args.resume and not args.force:
            initial_status = "failed"
            skip_reason = "requires_--resume"
        else:
            initial_status = "pending"
            skip_reason = ""
        statuses[task_index] = {
            "task_index": int(task["task_index"]),
            "setting_id": task["setting_id"],
            "dataset": task["dataset"],
            "setting": task["setting"],
            "checkpoint": task["checkpoint"],
            "gpu": "",
            "status": initial_status,
            "skip_reason": skip_reason,
            "started_at": "",
            "finished_at": "",
            "elapsed_seconds": 0.0,
            "exit_code": 0 if completed else "",
            "error": "",
            "log": "",
        }
    persist_status(args.output_root, statuses)
    start_time = time.time()
    representative_ids = [value.strip() for value in args.representatives.split(",") if value.strip()]
    representatives = [task_from_identifier(frame, identifier) for identifier in representative_ids]
    representative_indices = {int(task["task_index"]) for task in representatives}
    representatives_to_run = [
        task for task in representatives if statuses[int(task["task_index"])]["status"] == "pending"
    ]
    run_scheduler(
        representatives_to_run,
        gpu_labels[: min(3, len(gpu_labels))],
        args,
        statuses,
        len(frame),
        start_time,
    )
    sanity_passed = True
    for task in representatives:
        result_path = Path(task["setting_output_dir"]) / "result.json"
        if not result_path.is_file():
            sanity_passed = False
            break
        result = json.loads(result_path.read_text())
        sanity_passed &= bool(result.get("main_reproduction", {}).get("passed", False))
    if not sanity_passed:
        print("Sanity barrier FAILED. Remaining 24 settings were not launched.", flush=True)
    elif args.sanity_only:
        print("Sanity barrier PASSED for all three representative datasets; stopping as requested.")
    else:
        remaining = [
            task
            for task in frame.to_dict("records")
            if int(task["task_index"]) not in representative_indices
            and statuses[int(task["task_index"])]["status"] == "pending"
        ]
        run_scheduler(remaining, gpu_labels, args, statuses, len(frame), start_time)

    summarizer = ROOT / "scripts/analysis/summarize_c2mpb_all_checkpoint_inference.py"
    subprocess.run(
        [sys.executable, str(summarizer), "--output-root", str(args.output_root)],
        cwd=ROOT,
        check=False,
    )
    persist_status(args.output_root, statuses)
    print_progress(statuses, start_time, len(frame))
    failed = [row["setting_id"] for row in statuses.values() if row["status"] == "failed"]
    counts = pd.Series([row["status"] for row in statuses.values()]).value_counts().to_dict()
    print(
        f"FINAL success={counts.get('success', 0)} failed={counts.get('failed', 0)} "
        f"skipped={counts.get('skipped', 0)} pending={counts.get('pending', 0)}"
    )
    if failed:
        print("Failed settings: " + ", ".join(failed))
    return 0 if not failed and sanity_passed else 1


def main():
    args = parse_args()
    args.output_root = args.output_root.resolve()
    args.source_manifest = args.source_manifest.resolve()
    if args.dry_run:
        write_and_print_manifest(args)
        return
    frame = discover_checkpoints(args.source_manifest, args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)
    atomic_csv(args.output_root / "checkpoint_manifest.csv", frame)
    if args.run_all:
        raise SystemExit(run_all(frame, args))
    task = task_from_identifier(frame, args.setting_id)
    try:
        raise SystemExit(run_one_setting(task, args))
    except SystemExit:
        raise
    except Exception as error:
        setting_dir = Path(task["setting_output_dir"])
        failure = {
            "status": "failed",
            "setting_id": task["setting_id"],
            "error": str(error),
            "traceback": traceback.format_exc(),
            "failed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        atomic_json(setting_dir / "failure.json", failure)
        traceback.print_exc()
        raise SystemExit(2)


if __name__ == "__main__":
    main()
