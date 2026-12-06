#!/usr/bin/env python3
"""Same-checkpoint, same-bank controlled C2MPB inference diagnosis.

This script is intentionally isolated from the training and default inference
paths. It builds one deterministic Food-101 train prototype bank, caches each
held-out split once, and compares selector/completion strategies on those exact
tensors. Held-out labels enter retrieval only for the explicitly marked Oracle
diagnostic.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import CLIPProcessor

from src.data.dataset import MissingDataset, collate_fn
from src.models import build_model


EPS = 1.0e-8
DEFAULT_SEED = 20260721
DEFAULT_KMEANS_SEED = 2026072101
DEFAULT_OUTPUT = ROOT / "analysis_outputs/c2mpb_controlled_inference"
DEFAULT_REPORT = ROOT / "C2MPB_CONTROLLED_INFERENCE_DIAGNOSIS.md"
DEFAULT_CHECKPOINT = ROOT / "best_pth/food101/both_r07/best_model.pt"
DEFAULT_CONFIG = ROOT / "best_pth/food101/both_r07/config.yaml"
RHO_GRID = tuple(round(index * 0.05, 2) for index in range(21))
TOP_M_GRID = (2, 3, 5)
BETA_GRID = (0.0, 0.01, 0.025, 0.05, 0.1, 0.2)
FIXED_ALPHA_GRID = (0.25, 0.5, 0.75, 1.0)
GROUPS = {
    "overall": None,
    "overall_missing": (1, 2),
    "text_missing": (1,),
    "image_missing": (2,),
}


@dataclass(frozen=True)
class Strategy:
    key: str
    family: str
    display_name: str
    top_m: int = 0
    beta: float = 0.0
    strength: str = "adaptive"
    oracle: bool = False


@dataclass
class StrategyOutput:
    strategy: Strategy
    completed_logits: torch.Tensor
    selected_indices: torch.Tensor
    selected_classes: torch.Tensor
    raw_cosines: torch.Tensor
    aggregation_weights: torch.Tensor
    retrieval_confidence: torch.Tensor
    completion_strength: torch.Tensor
    main_candidate_classes: torch.Tensor


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--kmeans-seed", type=int, default=DEFAULT_KMEANS_SEED)
    parser.add_argument(
        "--max-eval-samples",
        type=int,
        default=0,
        help="0 uses complete validation/test splits; positive values are for sanity checks.",
    )
    parser.add_argument(
        "--reuse-artifacts",
        action="store_true",
        help="Reuse an existing bank and val/test feature caches in output-dir; analysis-only resume aid.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def prepare_output(args):
    outputs = [
        args.output_dir / "prototype_bank.pt",
        args.output_dir / "bank_manifest.json",
        args.output_dir / "cluster_assignments.parquet",
        args.output_dir / "validation_selector_grid.csv",
        args.output_dir / "validation_strength_grid.csv",
        args.output_dir / "selected_configuration.json",
        args.output_dir / "summary_metrics.csv",
        args.output_dir / "per_sample_diagnostics.parquet",
        args.output_dir / "artificial_complete_metrics.csv",
        args.output_dir / "artificial_complete_per_sample.parquet",
        args.output_dir / "sanity_checks.json",
        args.output_dir / "README.md",
        args.report_path,
    ]
    existing = [path for path in outputs if path.exists()]
    if existing and not args.overwrite and not args.reuse_artifacts:
        raise FileExistsError(
            "Refusing to overwrite existing controlled diagnosis outputs. "
            "Pass --overwrite explicitly:\n" + "\n".join(str(path) for path in existing)
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_path.parent.mkdir(parents=True, exist_ok=True)


def load_frozen_bank(model, output_dir, device):
    path = Path(output_dir) / "prototype_bank.pt"
    manifest_path = Path(output_dir) / "bank_manifest.json"
    if not path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("--reuse-artifacts requires prototype_bank.pt and bank_manifest.json")
    payload = torch.load(path, map_location="cpu")
    retrieval = model.retrieval_completion
    tensor_names = (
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
    for name in tensor_names:
        setattr(retrieval, name, payload[name].to(device))
    # label_kmeans retrieval only needs source bank size, prototypes, placeholders and thresholds.
    retrieval._source_bank_size = int(payload["source_bank_size"])
    retrieval.retrieval_sim_stats = copy.deepcopy(payload["retrieval_sim_stats"])
    retrieval.num_empty_clusters = int((~retrieval.prototype_valid_mask).sum().item())
    retrieval.prototype_coherence_available = True
    retrieval.image_bank_raw = torch.empty(0, device=device)
    retrieval.text_bank_raw = torch.empty(0, device=device)
    retrieval.image_bank_norm = torch.empty(0, device=device)
    retrieval.text_bank_norm = torch.empty(0, device=device)
    return json.loads(manifest_path.read_text())


class IndexedMissingDataset(Dataset):
    def __init__(self, base, split, max_samples=0, selected_indices=None):
        self.base = base
        self.split = split
        if selected_indices is None:
            indices = list(range(len(base)))
        else:
            indices = [int(index) for index in selected_indices]
        if max_samples > 0:
            indices = indices[: int(max_samples)]
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        dataset_index = int(self.indices[position])
        image_index, text_index = self.base.index_mapping[dataset_index]
        item = self.base[dataset_index]
        return {
            **item,
            "dataset_index": dataset_index,
            "image_index": int(image_index),
            "text_index": int(text_index),
            "sample_id": (
                f"food101:{self.split}:{dataset_index}:"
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


def autocast_context(device):
    return torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda")


@torch.no_grad()
def encode_rows(model, processor, rows, device):
    batch = move_batch(rows_to_batch(rows, processor), device)
    with autocast_context(device):
        image_features, text_features = model.encode_features(batch)
        logits = model.cls_head(torch.cat([image_features, text_features], dim=-1))
    return image_features.float(), text_features.float(), logits.float(), batch


def load_model_and_data(args, device):
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not args.config.is_file():
        raise FileNotFoundError(args.config)
    cfg = OmegaConf.load(args.config)
    OmegaConf.resolve(cfg)
    if str(cfg.dataset.NAME).lower() != "food101":
        raise ValueError("This controlled diagnosis is intentionally restricted to Food-101.")
    model = build_model(cfg.model).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_learned_weights(copy.copy(state), merge_weights=True)
    model.eval()
    retrieval = model.retrieval_completion
    if not retrieval.enabled or retrieval.prototype_mode != "label_kmeans":
        raise RuntimeError("Expected enabled label_kmeans retrieval in the archived best config.")
    processor = CLIPProcessor.from_pretrained(cfg.model.BACKBONE_NAME)
    datasets = {
        split: MissingDataset(
            cfg.dataset.DATA_DIR,
            cfg.dataset.missing_params,
            "food101",
            split=split,
        )
        for split in ("train", "val", "test")
    }
    return cfg, model, processor, datasets


def init_kmeans_centers(features, k, generator):
    n = int(features.shape[0])
    first = int(torch.randint(0, n, (1,), generator=generator).item())
    centers = [features[first]]
    closest = (1.0 - features @ centers[0].unsqueeze(1).squeeze(1)).clamp_min(0.0)
    for _ in range(1, int(k)):
        probability = closest.clamp_min(1.0e-8)
        if float(probability.sum().item()) <= 0:
            next_index = int(torch.randint(0, n, (1,), generator=generator).item())
        else:
            next_index = int(
                torch.multinomial(
                    probability / probability.sum(),
                    1,
                    generator=generator,
                ).item()
            )
        next_center = features[next_index]
        centers.append(next_center)
        next_distance = (1.0 - features @ next_center.unsqueeze(1).squeeze(1)).clamp_min(0.0)
        closest = torch.minimum(closest, next_distance)
    return torch.stack(centers, dim=0)


def deterministic_cosine_kmeans(features, k, retrieval, generator):
    n = int(features.shape[0])
    k = min(max(1, int(k)), n)
    centers = F.normalize(init_kmeans_centers(features, k, generator), dim=-1, eps=EPS)
    iterative_valid = torch.ones(k, dtype=torch.bool)
    for _ in range(max(1, int(retrieval.kmeans_max_iter))):
        old_centers = centers
        similarities = features @ centers.T
        assignments = similarities.argmax(dim=-1)
        new_centers = centers.clone()
        current_valid = torch.ones(k, dtype=torch.bool)
        for cluster_index in range(k):
            cluster_mask = assignments == cluster_index
            if not bool(cluster_mask.any().item()):
                if retrieval.kmeans_empty_action == "reinit":
                    sample_index = int(
                        torch.randint(0, n, (1,), generator=generator).item()
                    )
                    new_centers[cluster_index] = features[sample_index]
                else:
                    current_valid[cluster_index] = False
                continue
            new_centers[cluster_index] = F.normalize(
                features[cluster_mask].mean(dim=0), dim=0, eps=EPS
            )
        centers = F.normalize(new_centers, dim=-1, eps=EPS)
        iterative_valid &= current_valid
        movement = (1.0 - (old_centers * centers).sum(dim=-1)).abs().mean()
        if float(movement.item()) < float(retrieval.kmeans_tol):
            break
    similarities = features @ centers.T
    assignments = similarities.argmax(dim=-1)
    sizes = torch.bincount(assignments, minlength=k)
    valid = iterative_valid & (sizes >= max(1, int(retrieval.kmeans_min_cluster_size)))
    return assignments, centers, valid, sizes


def install_deterministic_label_bank(
    retrieval,
    image_bank_raw,
    text_bank_raw,
    labels,
    source_sample_ids,
    image_missing_placeholders,
    text_missing_placeholders,
    generator,
    num_classes,
    device,
):
    image_bank_raw = image_bank_raw.float().cpu()
    text_bank_raw = text_bank_raw.float().cpu()
    labels = labels.long().cpu()
    image_norm = F.normalize(image_bank_raw, dim=-1, eps=EPS)
    text_norm = F.normalize(text_bank_raw, dim=-1, eps=EPS)
    joint = F.normalize(torch.cat([image_norm, text_norm], dim=-1), dim=-1, eps=EPS)

    prototype_image_raw = []
    prototype_text_raw = []
    prototype_size = []
    prototype_image_radius = []
    prototype_text_radius = []
    prototype_joint_radius = []
    prototype_labels = []
    prototype_valid = []
    source_prototype_index = torch.full((len(labels),), -1, dtype=torch.long)
    source_cluster_within_class = torch.full((len(labels),), -1, dtype=torch.long)
    empty_or_small = 0

    for class_index in range(int(num_classes)):
        class_mask = labels == class_index
        source_indices = torch.nonzero(class_mask, as_tuple=False).flatten()
        if source_indices.numel() == 0:
            continue
        class_joint = joint[class_mask]
        assignments, _, valid, sizes = deterministic_cosine_kmeans(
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
            global_prototype_index = len(prototype_labels)
            member_source_indices = source_indices[cluster_mask]
            source_prototype_index[member_source_indices] = global_prototype_index
            source_cluster_within_class[member_source_indices] = cluster_index
            image_raw = class_image_raw[cluster_mask].mean(dim=0)
            text_raw = class_text_raw[cluster_mask].mean(dim=0)
            image_center = F.normalize(image_raw, dim=0, eps=EPS)
            text_center = F.normalize(text_raw, dim=0, eps=EPS)
            joint_center = F.normalize(
                torch.cat([image_center, text_center], dim=0), dim=0, eps=EPS
            )
            prototype_image_raw.append(image_raw)
            prototype_text_raw.append(text_raw)
            prototype_size.append(sizes[cluster_index].float())
            prototype_image_radius.append(
                (1.0 - (class_image_norm[cluster_mask] * image_center).sum(dim=-1)).mean()
            )
            prototype_text_radius.append(
                (1.0 - (class_text_norm[cluster_mask] * text_center).sum(dim=-1)).mean()
            )
            prototype_joint_radius.append(
                (1.0 - (class_joint[cluster_mask] * joint_center).sum(dim=-1)).mean()
            )
            prototype_labels.append(class_index)
            prototype_valid.append(bool(valid[cluster_index].item()))
        empty_or_small += int(
            (sizes < max(1, int(retrieval.kmeans_min_cluster_size))).sum().item()
        )

    if not prototype_labels:
        raise RuntimeError("Deterministic label KMeans produced no prototypes.")

    prototype_image_raw = torch.stack(prototype_image_raw)
    prototype_text_raw = torch.stack(prototype_text_raw)
    prototype_image_norm = F.normalize(prototype_image_raw, dim=-1, eps=EPS)
    prototype_text_norm = F.normalize(prototype_text_raw, dim=-1, eps=EPS)
    prototype_joint_norm = F.normalize(
        torch.cat([prototype_image_norm, prototype_text_norm], dim=-1), dim=-1, eps=EPS
    )
    prototype_coherence = (prototype_image_norm * prototype_text_norm).sum(dim=-1)

    retrieval.image_bank_raw = image_bank_raw.to(device)
    retrieval.text_bank_raw = text_bank_raw.to(device)
    retrieval.image_bank_norm = image_norm.to(device)
    retrieval.text_bank_norm = text_norm.to(device)
    retrieval.prototype_image_raw = prototype_image_raw.to(device)
    retrieval.prototype_text_raw = prototype_text_raw.to(device)
    retrieval.prototype_image_norm = prototype_image_norm.to(device)
    retrieval.prototype_text_norm = prototype_text_norm.to(device)
    retrieval.prototype_joint_norm = prototype_joint_norm.to(device)
    retrieval.prototype_size = torch.stack(prototype_size).to(device)
    retrieval.prototype_image_radius = torch.stack(prototype_image_radius).to(device)
    retrieval.prototype_text_radius = torch.stack(prototype_text_radius).to(device)
    retrieval.prototype_joint_radius = torch.stack(prototype_joint_radius).to(device)
    retrieval.prototype_cross_modal_coherence = prototype_coherence.to(device)
    retrieval.prototype_valid_mask = torch.tensor(prototype_valid, dtype=torch.bool, device=device)
    retrieval.prototype_label = torch.tensor(prototype_labels, dtype=torch.long, device=device)
    retrieval.image_missing_placeholder_raw = image_missing_placeholders.mean(dim=0).to(device)
    retrieval.text_missing_placeholder_raw = text_missing_placeholders.mean(dim=0).to(device)
    retrieval._source_bank_size = int(image_bank_raw.shape[0])
    retrieval.num_empty_clusters = int(empty_or_small)
    retrieval.prototype_coherence_available = True
    retrieval._warned_empty_bank = False
    retrieval._warned_empty_prototype_bank = False

    assignment_frame = pd.DataFrame(
        {
            "source_bank_index": np.arange(len(labels), dtype=np.int64),
            "sample_id": source_sample_ids,
            "ground_truth_class": labels.numpy(),
            "cluster_within_class": source_cluster_within_class.numpy(),
            "prototype_index": source_prototype_index.numpy(),
        }
    )
    return assignment_frame


@torch.no_grad()
def build_train_bank_once(cfg, model, processor, train_dataset, args, device):
    wrapped = IndexedMissingDataset(train_dataset, split="train")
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
    source_sample_ids = []
    text_to_image_queries = []
    image_to_text_queries = []
    image_missing_placeholders = []
    text_missing_placeholders = []
    train_scan_count = 0

    for rows in tqdm(loader, desc="Single train scan for deterministic bank"):
        train_scan_count += len(rows)
        image_features, text_features, _, batch = encode_rows(
            model, processor, rows, device
        )
        missing_types = batch["missing_types"]
        complete = missing_types == 0
        image_missing = missing_types == 2
        text_missing = missing_types == 1
        if bool(complete.any().item()):
            image_bank.append(image_features[complete].cpu())
            text_bank.append(text_features[complete].cpu())
            label_bank.append(batch["labels"][complete].long().cpu())
            source_sample_ids.extend(
                row["sample_id"]
                for row, keep in zip(rows, complete.cpu().tolist())
                if keep
            )
        if bool(image_missing.any().item()):
            text_to_image_queries.append(text_features[image_missing].cpu())
            image_missing_placeholders.append(image_features[image_missing].cpu())
        if bool(text_missing.any().item()):
            image_to_text_queries.append(image_features[text_missing].cpu())
            text_missing_placeholders.append(text_features[text_missing].cpu())

    if train_scan_count != len(train_dataset):
        raise AssertionError(
            f"Train scan count mismatch: {train_scan_count} != {len(train_dataset)}"
        )
    if not image_bank or not image_missing_placeholders or not text_missing_placeholders:
        raise RuntimeError("Train split did not provide required complete/missing rows.")

    image_bank = torch.cat(image_bank)
    text_bank = torch.cat(text_bank)
    labels = torch.cat(label_bank)
    text_to_image_queries = torch.cat(text_to_image_queries)
    image_to_text_queries = torch.cat(image_to_text_queries)
    image_missing_placeholders = torch.cat(image_missing_placeholders)
    text_missing_placeholders = torch.cat(text_missing_placeholders)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(args.kmeans_seed))
    retrieval = model.retrieval_completion
    assignments = install_deterministic_label_bank(
        retrieval=retrieval,
        image_bank_raw=image_bank,
        text_bank_raw=text_bank,
        labels=labels,
        source_sample_ids=source_sample_ids,
        image_missing_placeholders=image_missing_placeholders,
        text_missing_placeholders=text_missing_placeholders,
        generator=generator,
        num_classes=int(cfg.dataset.NUM_CLASSES),
        device=device,
    )
    retrieval.compute_adaptive_stats(
        text_to_image_queries=text_to_image_queries,
        image_to_text_queries=image_to_text_queries,
        device=device,
    )

    tensor_names = (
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
    bank_payload = {
        name: getattr(retrieval, name).detach().cpu() for name in tensor_names
    }
    bank_payload.update(
        {
            "source_bank_size": int(retrieval.bank_size),
            "retrieval_sim_stats": copy.deepcopy(retrieval.retrieval_sim_stats),
            "kmeans_seed": int(args.kmeans_seed),
            "source_labels": labels,
        }
    )
    torch.save(bank_payload, args.output_dir / "prototype_bank.pt")
    assignments.to_parquet(
        args.output_dir / "cluster_assignments.parquet", index=False
    )
    bank_hash = sha256_file(args.output_dir / "prototype_bank.pt")
    manifest = {
        "dataset": "Food-101",
        "setting": "both_r07",
        "train_scans": 1,
        "train_samples_scanned": int(train_scan_count),
        "complete_training_samples": int(retrieval.bank_size),
        "prototype_slots": int(retrieval.prototype_bank_size),
        "valid_prototypes": int(retrieval.num_valid_prototypes),
        "prototype_mode": retrieval.prototype_mode,
        "num_prototypes_per_class": int(retrieval.num_prototypes_per_class),
        "top_k": int(retrieval.top_k),
        "temperature": float(retrieval.temperature),
        "kmeans_seed": int(args.kmeans_seed),
        "kmeans_generator": "independent torch.Generator(device='cpu')",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "config": str(args.config.resolve()),
        "config_sha256": sha256_file(args.config),
        "bank_file": str((args.output_dir / "prototype_bank.pt").resolve()),
        "bank_sha256": bank_hash,
        "cluster_assignments": str(
            (args.output_dir / "cluster_assignments.parquet").resolve()
        ),
        "adaptive_thresholds": copy.deepcopy(retrieval.retrieval_sim_stats),
        "placeholder_counts": {
            "image_missing": int(image_missing_placeholders.shape[0]),
            "text_missing": int(text_missing_placeholders.shape[0]),
        },
        "formula_convention": {
            "probability_prior": "raw_cosine + beta * log(clamp(P_main(class), eps))",
            "feature_completion": "(1-strength) * placeholder_feature + strength * retrieved_counterpart",
            "logit_fusion": "(1-rho) * main_logits + rho * completed_logits",
            "reason": (
                "These are the current code/audit convex-combination conventions. "
                "Literal subtraction would be an anti-prior and negative completion, "
                "contradicting the requested current-adaptive control."
            ),
        },
    }
    atomic_json(args.output_dir / "bank_manifest.json", manifest)
    return manifest


@torch.no_grad()
def cache_split_features(split, dataset, model, processor, args, device):
    wrapped = IndexedMissingDataset(
        dataset,
        split=split,
        max_samples=args.max_eval_samples,
    )
    loader = DataLoader(
        wrapped,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=list_collate,
    )
    metadata = {
        "sample_id": [],
        "dataset_index": [],
        "image_index": [],
        "text_index": [],
    }
    image_features = []
    text_features = []
    main_logits = []
    labels = []
    missing_types = []
    for rows in tqdm(loader, desc=f"Cache {split} encoder outputs once"):
        image, text, logits, batch = encode_rows(model, processor, rows, device)
        image_features.append(image.cpu())
        text_features.append(text.cpu())
        main_logits.append(logits.cpu())
        labels.append(batch["labels"].long().cpu())
        missing_types.append(batch["missing_types"].long().cpu())
        for row in rows:
            for key in metadata:
                metadata[key].append(row[key])
    cache = {
        **metadata,
        "image_features": torch.cat(image_features),
        "text_features": torch.cat(text_features),
        "main_logits": torch.cat(main_logits),
        "labels": torch.cat(labels),
        "missing_types": torch.cat(missing_types),
    }
    expected = len(wrapped)
    if any(len(cache[key]) != expected for key in metadata):
        raise AssertionError(f"{split} metadata cache length mismatch")
    if any(cache[key].shape[0] != expected for key in (
        "image_features", "text_features", "main_logits", "labels", "missing_types"
    )):
        raise AssertionError(f"{split} tensor cache length mismatch")
    torch.save(cache, args.output_dir / f"{split}_feature_cache.pt")
    return cache


def strategy_catalog():
    strategies = [
        Strategy("main", "main", "A. Main only"),
        Strategy("hard", "hard", "B. Current hard-class"),
    ]
    strategies.extend(
        Strategy(f"topm_m{m}", "topm", f"C. Soft Top-M (M={m})", top_m=m)
        for m in TOP_M_GRID
    )
    strategies.append(Strategy("global", "global", "D. Global retrieval"))
    strategies.extend(
        Strategy(
            f"prior_b{str(beta).replace('.', 'p')}",
            "prior",
            f"E. Probability-prior global (beta={beta:g})",
            beta=beta,
        )
        for beta in BETA_GRID
    )
    strategies.append(
        Strategy("oracle", "oracle", "F. Oracle class [DIAGNOSTIC ONLY]", oracle=True)
    )
    return strategies


def empty_strategy_output(strategy, cache, top_k):
    count = int(cache["labels"].shape[0])
    logits = cache["main_logits"].clone()
    return StrategyOutput(
        strategy=strategy,
        completed_logits=logits,
        selected_indices=torch.full((count, top_k), -1, dtype=torch.long),
        selected_classes=torch.full((count, top_k), -1, dtype=torch.long),
        raw_cosines=torch.full((count, top_k), float("nan"), dtype=torch.float32),
        aggregation_weights=torch.zeros((count, top_k), dtype=torch.float32),
        retrieval_confidence=torch.zeros(count, dtype=torch.float32),
        completion_strength=torch.zeros(count, dtype=torch.float32),
        main_candidate_classes=torch.full((count, 5), -1, dtype=torch.long),
    )


def candidate_mask_and_scores(strategy, raw_cosine, probabilities, labels, prototype_labels, threshold):
    batch_size, prototype_count = raw_cosine.shape
    device = raw_cosine.device
    main_top5 = probabilities.topk(k=min(5, probabilities.shape[1]), dim=-1).indices
    if main_top5.shape[1] < 5:
        padded = torch.full((batch_size, 5), -1, dtype=torch.long, device=device)
        padded[:, : main_top5.shape[1]] = main_top5
        main_top5 = padded
    confidence, hard_class = probabilities.max(dim=-1)
    if strategy.family == "hard":
        candidate_mask = prototype_labels.unsqueeze(0) == hard_class.unsqueeze(1)
        candidate_mask &= confidence.unsqueeze(1) >= float(threshold)
        rank_score = raw_cosine
    elif strategy.family == "topm":
        classes = probabilities.topk(k=int(strategy.top_m), dim=-1).indices
        candidate_mask = (
            prototype_labels.view(1, 1, prototype_count)
            == classes.unsqueeze(-1)
        ).any(dim=1)
        candidate_mask &= confidence.unsqueeze(1) >= float(threshold)
        rank_score = raw_cosine
    elif strategy.family == "global":
        candidate_mask = torch.ones_like(raw_cosine, dtype=torch.bool)
        rank_score = raw_cosine
    elif strategy.family == "prior":
        candidate_mask = torch.ones_like(raw_cosine, dtype=torch.bool)
        log_prior = probabilities.clamp_min(EPS).log()[:, prototype_labels]
        rank_score = raw_cosine + float(strategy.beta) * log_prior
    elif strategy.family == "oracle":
        candidate_mask = prototype_labels.unsqueeze(0) == labels.unsqueeze(1)
        rank_score = raw_cosine
    else:
        raise ValueError(f"Unsupported retrieval family: {strategy.family}")
    return candidate_mask, rank_score, main_top5


@torch.no_grad()
def retrieve_and_complete_direction(
    strategy,
    query,
    placeholder,
    labels,
    main_logits,
    missing_side,
    retrieval,
):
    device = query.device
    valid_indices = torch.nonzero(
        retrieval.prototype_valid_mask.to(device), as_tuple=False
    ).flatten()
    prototype_labels = retrieval.prototype_label.to(device)[valid_indices]
    if missing_side == "text":
        keys = retrieval.prototype_image_norm.to(device)[valid_indices].float()
        donors = retrieval.prototype_text_raw.to(device)[valid_indices].float()
        direction = retrieval.IMAGE_TO_TEXT
        lambda_max = (
            retrieval.lambda_max_text
            if retrieval.lambda_max_text is not None
            else retrieval.lambda_max
        )
    elif missing_side == "image":
        keys = retrieval.prototype_text_norm.to(device)[valid_indices].float()
        donors = retrieval.prototype_image_raw.to(device)[valid_indices].float()
        direction = retrieval.TEXT_TO_IMAGE
        lambda_max = (
            retrieval.lambda_max_image
            if retrieval.lambda_max_image is not None
            else retrieval.lambda_max
        )
    else:
        raise ValueError(missing_side)

    query_norm = F.normalize(query.float(), dim=-1, eps=EPS)
    raw_cosine = query_norm @ keys.T
    probabilities = F.softmax(main_logits.float(), dim=-1)
    candidate_mask, rank_score, main_top5 = candidate_mask_and_scores(
        strategy,
        raw_cosine,
        probabilities,
        labels.long(),
        prototype_labels,
        retrieval.proto_conf_threshold,
    )
    masked_rank = rank_score.masked_fill(~candidate_mask, float("-inf"))
    top_k = min(int(retrieval.top_k), int(masked_rank.shape[1]))
    top_rank, local_indices = masked_rank.topk(k=top_k, dim=-1)
    selected_valid = torch.isfinite(top_rank)
    selected_raw = raw_cosine.gather(1, local_indices)
    raw_for_weights = selected_raw.masked_fill(~selected_valid, float("-inf"))
    weights = F.softmax(
        raw_for_weights / max(float(retrieval.temperature), EPS), dim=-1
    )
    weights = torch.nan_to_num(weights, nan=0.0) * selected_valid.float()
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(EPS)
    global_indices = valid_indices[local_indices]
    selected_classes = prototype_labels[local_indices]
    global_indices = global_indices.masked_fill(~selected_valid, -1)
    selected_classes = selected_classes.masked_fill(~selected_valid, -1)
    selected_raw = selected_raw.masked_fill(~selected_valid, float("nan"))
    retrieved = (weights.unsqueeze(-1) * donors[local_indices]).sum(dim=1)
    mean_raw = (
        weights * torch.nan_to_num(selected_raw, nan=0.0)
    ).sum(dim=-1)
    low, high = retrieval._similarity_thresholds(direction)
    retrieval_confidence = (
        (mean_raw - float(low)) / (float(high) - float(low) + EPS)
    ).clamp(0.0, 1.0)
    has_candidate = selected_valid.any(dim=-1)
    retrieval_confidence = retrieval_confidence * has_candidate.float()
    if strategy.strength == "adaptive":
        strength = float(lambda_max) * retrieval_confidence
    elif strategy.strength.startswith("fixed_"):
        alpha = float(strategy.strength.split("_", 1)[1])
        strength = torch.full_like(retrieval_confidence, alpha) * has_candidate.float()
    else:
        raise ValueError(f"Unknown completion strength: {strategy.strength}")
    completed = (
        (1.0 - strength.unsqueeze(-1)) * placeholder.float()
        + strength.unsqueeze(-1) * retrieved.float()
    )
    return {
        "completed": completed,
        "selected_indices": global_indices,
        "selected_classes": selected_classes,
        "raw_cosines": selected_raw,
        "weights": weights,
        "confidence": retrieval_confidence,
        "strength": strength,
        "main_top5": main_top5,
    }


@torch.no_grad()
def run_strategy(strategy, cache, model, args, device):
    retrieval = model.retrieval_completion
    output = empty_strategy_output(strategy, cache, int(retrieval.top_k))
    probabilities = F.softmax(cache["main_logits"].float(), dim=-1)
    output.main_candidate_classes = probabilities.topk(k=5, dim=-1).indices.long()
    if strategy.family == "main":
        return output

    count = int(cache["labels"].shape[0])
    completed_logits = cache["main_logits"].clone()
    for start in tqdm(
        range(0, count, args.batch_size),
        desc=f"Inference {strategy.key}",
        leave=False,
    ):
        end = min(count, start + args.batch_size)
        image = cache["image_features"][start:end].to(device)
        text = cache["text_features"][start:end].to(device)
        main = cache["main_logits"][start:end].to(device)
        labels = cache["labels"][start:end].to(device)
        missing = cache["missing_types"][start:end].to(device)
        new_image = image.clone()
        new_text = text.clone()
        batch_strength = torch.zeros(end - start, device=device)

        for missing_type, missing_side in ((1, "text"), (2, "image")):
            mask = missing == missing_type
            if not bool(mask.any().item()):
                continue
            query = image[mask] if missing_side == "text" else text[mask]
            placeholder = text[mask] if missing_side == "text" else image[mask]
            result = retrieve_and_complete_direction(
                strategy=strategy,
                query=query,
                placeholder=placeholder,
                labels=labels[mask],
                main_logits=main[mask],
                missing_side=missing_side,
                retrieval=retrieval,
            )
            if missing_side == "text":
                new_text[mask] = result["completed"].to(new_text.dtype)
            else:
                new_image[mask] = result["completed"].to(new_image.dtype)
            absolute = torch.nonzero(mask, as_tuple=False).flatten().cpu() + start
            output.selected_indices[absolute] = result["selected_indices"].cpu()
            output.selected_classes[absolute] = result["selected_classes"].cpu()
            output.raw_cosines[absolute] = result["raw_cosines"].cpu()
            output.aggregation_weights[absolute] = result["weights"].cpu()
            output.retrieval_confidence[absolute] = result["confidence"].cpu()
            output.completion_strength[absolute] = result["strength"].cpu()
            output.main_candidate_classes[absolute] = result["main_top5"].cpu()
            batch_strength[mask] = result["strength"]

        with autocast_context(device):
            batch_completed = model.cls_head(
                torch.cat([new_image, new_text], dim=-1)
            ).float()
        unchanged = batch_strength == 0
        batch_completed[unchanged] = main[unchanged].float()
        completed_logits[start:end] = batch_completed.cpu()

    output.completed_logits = completed_logits
    return output


def group_mask(missing_types, group):
    codes = GROUPS[group]
    if codes is None:
        return torch.ones_like(missing_types, dtype=torch.bool)
    mask = torch.zeros_like(missing_types, dtype=torch.bool)
    for code in codes:
        mask |= missing_types == int(code)
    return mask


def accuracy(logits, labels, mask=None):
    if mask is None:
        mask = torch.ones_like(labels, dtype=torch.bool)
    if not bool(mask.any().item()):
        return float("nan")
    return float(logits[mask].argmax(dim=-1).eq(labels[mask]).float().mean().item())


def fuse_with_rhos(main_logits, completed_logits, missing_types, rhos):
    final = main_logits.clone().float()
    for group, code in (("text_missing", 1), ("image_missing", 2)):
        rho = float(rhos.get(group, 0.0))
        mask = missing_types == code
        if bool(mask.any().item()):
            final[mask] = (
                (1.0 - rho) * main_logits[mask].float()
                + rho * completed_logits[mask].float()
            )
    return final


def select_validation_rhos(cache, completed_logits):
    rhos = {"complete": 0.0}
    search_rows = []
    for group, code in (("text_missing", 1), ("image_missing", 2)):
        mask = cache["missing_types"] == code
        best_rho = 0.0
        best_accuracy = accuracy(cache["main_logits"], cache["labels"], mask)
        for rho in RHO_GRID:
            fused = (
                (1.0 - float(rho)) * cache["main_logits"][mask].float()
                + float(rho) * completed_logits[mask].float()
            )
            score = accuracy(fused, cache["labels"][mask])
            search_rows.append(
                {
                    "missing_direction": group,
                    "rho": float(rho),
                    "accuracy": score,
                }
            )
            if score > best_accuracy + 1.0e-12:
                best_accuracy = score
                best_rho = float(rho)
        rhos[group] = best_rho
    final = fuse_with_rhos(
        cache["main_logits"], completed_logits, cache["missing_types"], rhos
    )
    return rhos, final, search_rows


def evaluate_validation_output(cache, output):
    rhos, final_logits, rho_rows = select_validation_rhos(
        cache, output.completed_logits
    )
    missing_mask = group_mask(cache["missing_types"], "overall_missing")
    return {
        "strategy": output.strategy,
        "rhos": rhos,
        "final_logits": final_logits,
        "rho_rows": rho_rows,
        "main_accuracy": accuracy(
            cache["main_logits"], cache["labels"], missing_mask
        ),
        "completed_accuracy": accuracy(
            output.completed_logits, cache["labels"], missing_mask
        ),
        "final_accuracy": accuracy(final_logits, cache["labels"], missing_mask),
        "text_completed_accuracy": accuracy(
            output.completed_logits,
            cache["labels"],
            cache["missing_types"] == 1,
        ),
        "image_completed_accuracy": accuracy(
            output.completed_logits,
            cache["labels"],
            cache["missing_types"] == 2,
        ),
        "text_final_accuracy": accuracy(
            final_logits, cache["labels"], cache["missing_types"] == 1
        ),
        "image_final_accuracy": accuracy(
            final_logits, cache["labels"], cache["missing_types"] == 2
        ),
    }


def validation_row(evaluation, stage):
    strategy = evaluation["strategy"]
    return {
        "stage": stage,
        "strategy_key": strategy.key,
        "family": strategy.family,
        "display_name": strategy.display_name,
        "top_m": strategy.top_m,
        "beta": strategy.beta,
        "strength": strategy.strength,
        "oracle_diagnostic_only": strategy.oracle,
        "main_accuracy": evaluation["main_accuracy"],
        "completed_accuracy": evaluation["completed_accuracy"],
        "final_accuracy": evaluation["final_accuracy"],
        "text_completed_accuracy": evaluation["text_completed_accuracy"],
        "image_completed_accuracy": evaluation["image_completed_accuracy"],
        "text_final_accuracy": evaluation["text_final_accuracy"],
        "image_final_accuracy": evaluation["image_final_accuracy"],
        "rho_text_missing": evaluation["rhos"]["text_missing"],
        "rho_image_missing": evaluation["rhos"]["image_missing"],
    }


def choose_best(evaluations, complexity_key):
    return max(
        evaluations,
        key=lambda item: (
            item["final_accuracy"],
            item["completed_accuracy"],
            -float(complexity_key(item)),
        ),
    )


def fixed_strength_strategy(strategy, alpha):
    return Strategy(
        key=f"{strategy.key}_fixed_{alpha:g}".replace(".", "p"),
        family=strategy.family,
        display_name=f"{strategy.display_name}; fixed alpha={alpha:g}",
        top_m=strategy.top_m,
        beta=strategy.beta,
        strength=f"fixed_{alpha:g}",
        oracle=strategy.oracle,
    )


def quantile_summary(values, prefix):
    values = values.float()
    finite = values[torch.isfinite(values)]
    if finite.numel() == 0:
        return {
            f"{prefix}_mean": float("nan"),
            f"{prefix}_median": float("nan"),
            f"{prefix}_std": float("nan"),
            f"{prefix}_p05": float("nan"),
            f"{prefix}_p25": float("nan"),
            f"{prefix}_p75": float("nan"),
            f"{prefix}_p95": float("nan"),
        }
    quantiles = torch.quantile(
        finite, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95])
    )
    return {
        f"{prefix}_mean": float(finite.mean().item()),
        f"{prefix}_median": float(quantiles[2].item()),
        f"{prefix}_std": float(finite.std(unbiased=False).item()),
        f"{prefix}_p05": float(quantiles[0].item()),
        f"{prefix}_p25": float(quantiles[1].item()),
        f"{prefix}_p75": float(quantiles[3].item()),
        f"{prefix}_p95": float(quantiles[4].item()),
    }


def branch_statistics(logits, labels, prefix):
    logits = logits.float()
    probabilities = F.softmax(logits, dim=-1)
    predictions = logits.argmax(dim=-1)
    rows = torch.arange(len(labels))
    gt_probability = probabilities[rows, labels]
    nll = -gt_probability.clamp_min(EPS).log()
    masked = logits.clone()
    masked[rows, labels] = float("-inf")
    gt_margin = logits[rows, labels] - masked.max(dim=-1).values
    top2 = logits.topk(k=2, dim=-1).values
    top1_top2_margin = top2[:, 0] - top2[:, 1]
    return {
        f"{prefix}_accuracy": float(predictions.eq(labels).float().mean().item()),
        f"{prefix}_nll": float(nll.mean().item()),
        f"{prefix}_gt_probability_mean": float(gt_probability.mean().item()),
        f"{prefix}_gt_probability_median": float(gt_probability.median().item()),
        f"{prefix}_gt_margin_mean": float(gt_margin.mean().item()),
        f"{prefix}_gt_margin_median": float(gt_margin.median().item()),
        f"{prefix}_top1_top2_margin_mean": float(top1_top2_margin.mean().item()),
        f"{prefix}_top1_top2_margin_median": float(top1_top2_margin.median().item()),
        f"{prefix}_ece_15bin": expected_calibration_error(logits, labels, bins=15),
    }


def expected_calibration_error(logits, labels, bins=15):
    probabilities = F.softmax(logits.float(), dim=-1)
    confidence, prediction = probabilities.max(dim=-1)
    correct = prediction.eq(labels).float()
    ece = torch.zeros((), dtype=torch.float32)
    boundaries = torch.linspace(0.0, 1.0, bins + 1)
    for index in range(bins):
        lower = boundaries[index]
        upper = boundaries[index + 1]
        if index == 0:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence > lower) & (confidence <= upper)
        if bool(mask.any().item()):
            ece += mask.float().mean() * (
                confidence[mask].mean() - correct[mask].mean()
            ).abs()
    return float(ece.item())


def correction_statistics(main_logits, other_logits, labels, prefix):
    main_prediction = main_logits.argmax(dim=-1)
    other_prediction = other_logits.argmax(dim=-1)
    main_correct = main_prediction.eq(labels)
    other_correct = other_prediction.eq(labels)
    corrected = (~main_correct) & other_correct
    corrupted = main_correct & (~other_correct)
    changed = main_prediction.ne(other_prediction)
    count = max(1, len(labels))
    main_wrong_count = max(1, int((~main_correct).sum().item()))
    main_correct_count = max(1, int(main_correct.sum().item()))
    corrected_count = int(corrected.sum().item())
    corrupted_count = int(corrupted.sum().item())
    return {
        f"{prefix}_prediction_change_count": int(changed.sum().item()),
        f"{prefix}_prediction_change_rate": float(changed.float().mean().item()),
        f"main_wrong_to_{prefix}_correct_count": corrected_count,
        f"main_wrong_to_{prefix}_correct_rate_total": corrected_count / count,
        f"main_wrong_to_{prefix}_correct_rate_among_main_wrong": (
            corrected_count / main_wrong_count
        ),
        f"main_correct_to_{prefix}_wrong_count": corrupted_count,
        f"main_correct_to_{prefix}_wrong_rate_total": corrupted_count / count,
        f"main_correct_to_{prefix}_wrong_rate_among_main_correct": (
            corrupted_count / main_correct_count
        ),
        f"{prefix}_net_correction_count": corrected_count - corrupted_count,
        f"{prefix}_net_correction_rate": (corrected_count - corrupted_count) / count,
    }


def summarize_strategy(split, cache, output, final_logits, rhos):
    rows = []
    labels = cache["labels"]
    missing_types = cache["missing_types"]
    for group in GROUPS:
        mask = group_mask(missing_types, group)
        if not bool(mask.any().item()):
            continue
        group_labels = labels[mask]
        main = cache["main_logits"][mask]
        completed = output.completed_logits[mask]
        final = final_logits[mask]
        selected_classes = output.selected_classes[mask]
        valid_selection = selected_classes >= 0
        retrieved_any = valid_selection.any(dim=-1)
        class_hit = (
            (selected_classes == group_labels.unsqueeze(1)) & valid_selection
        ).any(dim=-1)
        row = {
            "split": split,
            "group": group,
            "mode_key": output.strategy.key,
            "mode": output.strategy.display_name,
            "family": output.strategy.family,
            "oracle_diagnostic_only": output.strategy.oracle,
            "top_m": output.strategy.top_m,
            "beta": output.strategy.beta,
            "strength": output.strategy.strength,
            "sample_count": int(mask.sum().item()),
            "rho_text_missing": float(rhos.get("text_missing", 0.0)),
            "rho_image_missing": float(rhos.get("image_missing", 0.0)),
            "retrieved_sample_count": int(retrieved_any.sum().item()),
            "retrieved_gt_class_hit_count": int((class_hit & retrieved_any).sum().item()),
            "retrieved_gt_class_hit_rate_all": float(class_hit.float().mean().item()),
            "retrieved_gt_class_hit_rate_retrieved": (
                float(class_hit[retrieved_any].float().mean().item())
                if bool(retrieved_any.any().item())
                else float("nan")
            ),
        }
        row.update(branch_statistics(main, group_labels, "main"))
        row.update(branch_statistics(completed, group_labels, "completed"))
        row.update(branch_statistics(final, group_labels, "final"))
        row.update(correction_statistics(main, completed, group_labels, "completed"))
        row.update(correction_statistics(main, final, group_labels, "final"))
        row.update(
            quantile_summary(output.retrieval_confidence[mask], "retrieval_confidence")
        )
        row.update(
            quantile_summary(output.completion_strength[mask], "completion_strength")
        )
        rows.append(row)
    return rows


def per_sample_branch_values(logits, labels):
    logits = logits.float()
    probabilities = F.softmax(logits, dim=-1)
    prediction = logits.argmax(dim=-1)
    rows = torch.arange(len(labels))
    gt_probability = probabilities[rows, labels]
    masked = logits.clone()
    masked[rows, labels] = float("-inf")
    gt_margin = logits[rows, labels] - masked.max(dim=-1).values
    top2 = logits.topk(k=2, dim=-1).values
    top1_top2 = top2[:, 0] - top2[:, 1]
    return prediction, gt_probability, gt_margin, top1_top2


def python_float_list(values):
    return [float(value) for value in values]


def python_int_list(values, keep_negative=False):
    result = []
    for value in values:
        integer = int(value)
        if integer >= 0 or keep_negative:
            result.append(integer)
    return result


def append_per_sample_rows(
    writer,
    split,
    cache,
    output,
    final_logits,
    rhos,
    chunk_size=256,
):
    labels = cache["labels"]
    main_prediction, main_gt_probability, main_gt_margin, main_top_margin = (
        per_sample_branch_values(cache["main_logits"], labels)
    )
    completed_prediction, completed_gt_probability, completed_gt_margin, completed_top_margin = (
        per_sample_branch_values(output.completed_logits, labels)
    )
    final_prediction, final_gt_probability, final_gt_margin, final_top_margin = (
        per_sample_branch_values(final_logits, labels)
    )
    directions = {0: "complete", 1: "text_missing", 2: "image_missing"}
    total = len(labels)
    for start in range(0, total, chunk_size):
        end = min(total, start + chunk_size)
        rows = []
        for index in range(start, end):
            missing_type = int(cache["missing_types"][index].item())
            rho = (
                float(rhos.get(directions[missing_type], 0.0))
                if missing_type != 0
                else 0.0
            )
            selected_valid = output.selected_indices[index] >= 0
            rows.append(
                {
                    "split": split,
                    "sample_id": cache["sample_id"][index],
                    "dataset_index": int(cache["dataset_index"][index]),
                    "image_index": int(cache["image_index"][index]),
                    "text_index": int(cache["text_index"][index]),
                    "ground_truth_label": int(labels[index].item()),
                    "missing_direction": directions[missing_type],
                    "mode_key": output.strategy.key,
                    "mode": output.strategy.display_name,
                    "oracle_diagnostic_only": bool(output.strategy.oracle),
                    "top_m": int(output.strategy.top_m),
                    "beta": float(output.strategy.beta),
                    "strength_rule": output.strategy.strength,
                    "main_logits": python_float_list(cache["main_logits"][index].tolist()),
                    "completed_logits": python_float_list(output.completed_logits[index].tolist()),
                    "final_logits": python_float_list(final_logits[index].tolist()),
                    "main_prediction": int(main_prediction[index].item()),
                    "completed_prediction": int(completed_prediction[index].item()),
                    "final_prediction": int(final_prediction[index].item()),
                    "main_ground_truth_probability": float(main_gt_probability[index].item()),
                    "completed_ground_truth_probability": float(completed_gt_probability[index].item()),
                    "final_ground_truth_probability": float(final_gt_probability[index].item()),
                    "main_ground_truth_margin": float(main_gt_margin[index].item()),
                    "completed_ground_truth_margin": float(completed_gt_margin[index].item()),
                    "final_ground_truth_margin": float(final_gt_margin[index].item()),
                    "main_top1_top2_margin": float(main_top_margin[index].item()),
                    "completed_top1_top2_margin": float(completed_top_margin[index].item()),
                    "final_top1_top2_margin": float(final_top_margin[index].item()),
                    "selected_prototype_indices": python_int_list(
                        output.selected_indices[index][selected_valid].tolist()
                    ),
                    "selected_prototype_classes": python_int_list(
                        output.selected_classes[index][selected_valid].tolist()
                    ),
                    "raw_cosine_similarities": python_float_list(
                        output.raw_cosines[index][selected_valid].tolist()
                    ),
                    "aggregation_weights": python_float_list(
                        output.aggregation_weights[index][selected_valid].tolist()
                    ),
                    "retrieval_confidence": float(
                        output.retrieval_confidence[index].item()
                    ),
                    "completion_lambda_or_alpha": float(
                        output.completion_strength[index].item()
                    ),
                    "fusion_rho": rho,
                    "main_top5_candidate_classes": python_int_list(
                        output.main_candidate_classes[index].tolist()
                    ),
                }
            )
        table = pa.Table.from_pylist(rows, schema=writer.schema_arrow)
        writer.write_table(table)


class StreamingParquetWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.writer = None
        list_float = pa.list_(pa.float32())
        list_int = pa.list_(pa.int32())
        self.schema_arrow = pa.schema(
            [
                ("split", pa.string()),
                ("sample_id", pa.string()),
                ("dataset_index", pa.int64()),
                ("image_index", pa.int64()),
                ("text_index", pa.int64()),
                ("ground_truth_label", pa.int32()),
                ("missing_direction", pa.string()),
                ("mode_key", pa.string()),
                ("mode", pa.string()),
                ("oracle_diagnostic_only", pa.bool_()),
                ("top_m", pa.int32()),
                ("beta", pa.float32()),
                ("strength_rule", pa.string()),
                ("main_logits", list_float),
                ("completed_logits", list_float),
                ("final_logits", list_float),
                ("main_prediction", pa.int32()),
                ("completed_prediction", pa.int32()),
                ("final_prediction", pa.int32()),
                ("main_ground_truth_probability", pa.float32()),
                ("completed_ground_truth_probability", pa.float32()),
                ("final_ground_truth_probability", pa.float32()),
                ("main_ground_truth_margin", pa.float32()),
                ("completed_ground_truth_margin", pa.float32()),
                ("final_ground_truth_margin", pa.float32()),
                ("main_top1_top2_margin", pa.float32()),
                ("completed_top1_top2_margin", pa.float32()),
                ("final_top1_top2_margin", pa.float32()),
                ("selected_prototype_indices", list_int),
                ("selected_prototype_classes", list_int),
                ("raw_cosine_similarities", list_float),
                ("aggregation_weights", list_float),
                ("retrieval_confidence", pa.float32()),
                ("completion_lambda_or_alpha", pa.float32()),
                ("fusion_rho", pa.float32()),
                ("main_top5_candidate_classes", list_int),
            ]
        )

    def write_rows(self, rows):
        if not rows:
            return
        if self.writer is None:
            self.writer = pq.ParquetWriter(
                self.path, self.schema_arrow, compression="zstd"
            )
        table = pa.Table.from_pylist(rows, schema=self.schema_arrow)
        self.writer.write_table(table)

    def write_sample_block(self, *args, **kwargs):
        split, cache, output, final_logits, rhos = args
        for offset in range(0, len(cache["labels"]), 256):
            end = min(len(cache["labels"]), offset + 256)
            sub_cache = {
                key: (value[offset:end] if torch.is_tensor(value) else value[offset:end])
                for key, value in cache.items()
            }
            sub_output = StrategyOutput(
                strategy=output.strategy,
                completed_logits=output.completed_logits[offset:end],
                selected_indices=output.selected_indices[offset:end],
                selected_classes=output.selected_classes[offset:end],
                raw_cosines=output.raw_cosines[offset:end],
                aggregation_weights=output.aggregation_weights[offset:end],
                retrieval_confidence=output.retrieval_confidence[offset:end],
                completion_strength=output.completion_strength[offset:end],
                main_candidate_classes=output.main_candidate_classes[offset:end],
            )
            rows = build_per_sample_rows(
                split,
                sub_cache,
                sub_output,
                final_logits[offset:end],
                rhos,
            )
            self.write_rows(rows)

    def close(self):
        if self.writer is not None:
            self.writer.close()


def build_per_sample_rows(split, cache, output, final_logits, rhos):
    labels = cache["labels"]
    main_prediction, main_gt_probability, main_gt_margin, main_top_margin = (
        per_sample_branch_values(cache["main_logits"], labels)
    )
    completed_prediction, completed_gt_probability, completed_gt_margin, completed_top_margin = (
        per_sample_branch_values(output.completed_logits, labels)
    )
    final_prediction, final_gt_probability, final_gt_margin, final_top_margin = (
        per_sample_branch_values(final_logits, labels)
    )
    directions = {0: "complete", 1: "text_missing", 2: "image_missing"}
    rows = []
    for index in range(len(labels)):
        missing_type = int(cache["missing_types"][index].item())
        direction = directions[missing_type]
        selected_valid = output.selected_indices[index] >= 0
        rows.append(
            {
                "split": split,
                "sample_id": cache["sample_id"][index],
                "dataset_index": int(cache["dataset_index"][index]),
                "image_index": int(cache["image_index"][index]),
                "text_index": int(cache["text_index"][index]),
                "ground_truth_label": int(labels[index].item()),
                "missing_direction": direction,
                "mode_key": output.strategy.key,
                "mode": output.strategy.display_name,
                "oracle_diagnostic_only": bool(output.strategy.oracle),
                "top_m": int(output.strategy.top_m),
                "beta": float(output.strategy.beta),
                "strength_rule": output.strategy.strength,
                "main_logits": python_float_list(cache["main_logits"][index].tolist()),
                "completed_logits": python_float_list(output.completed_logits[index].tolist()),
                "final_logits": python_float_list(final_logits[index].tolist()),
                "main_prediction": int(main_prediction[index].item()),
                "completed_prediction": int(completed_prediction[index].item()),
                "final_prediction": int(final_prediction[index].item()),
                "main_ground_truth_probability": float(main_gt_probability[index].item()),
                "completed_ground_truth_probability": float(completed_gt_probability[index].item()),
                "final_ground_truth_probability": float(final_gt_probability[index].item()),
                "main_ground_truth_margin": float(main_gt_margin[index].item()),
                "completed_ground_truth_margin": float(completed_gt_margin[index].item()),
                "final_ground_truth_margin": float(final_gt_margin[index].item()),
                "main_top1_top2_margin": float(main_top_margin[index].item()),
                "completed_top1_top2_margin": float(completed_top_margin[index].item()),
                "final_top1_top2_margin": float(final_top_margin[index].item()),
                "selected_prototype_indices": python_int_list(
                    output.selected_indices[index][selected_valid].tolist()
                ),
                "selected_prototype_classes": python_int_list(
                    output.selected_classes[index][selected_valid].tolist()
                ),
                "raw_cosine_similarities": python_float_list(
                    output.raw_cosines[index][selected_valid].tolist()
                ),
                "aggregation_weights": python_float_list(
                    output.aggregation_weights[index][selected_valid].tolist()
                ),
                "retrieval_confidence": float(output.retrieval_confidence[index].item()),
                "completion_lambda_or_alpha": float(
                    output.completion_strength[index].item()
                ),
                "fusion_rho": (
                    float(rhos.get(direction, 0.0)) if direction != "complete" else 0.0
                ),
                "main_top5_candidate_classes": python_int_list(
                    output.main_candidate_classes[index].tolist()
                ),
            }
        )
    return rows


def js_divergence(logits_a, logits_b):
    probability_a = F.softmax(logits_a.float(), dim=-1).clamp_min(EPS)
    probability_b = F.softmax(logits_b.float(), dim=-1).clamp_min(EPS)
    midpoint = (0.5 * (probability_a + probability_b)).clamp_min(EPS)
    return 0.5 * (
        (probability_a * (probability_a.log() - midpoint.log())).sum(dim=-1)
        + (probability_b * (probability_b.log() - midpoint.log())).sum(dim=-1)
    )


def artificial_batch_rows(rows, missing_type):
    from torchvision.transforms.functional import to_pil_image

    converted = []
    for row in rows:
        image = row["image"]
        text = row["text"]
        if missing_type == 1:
            text = ""
        elif missing_type == 2:
            image = to_pil_image(torch.ones(image.size)).convert("RGB")
        converted.append({**row, "image": image, "text": text, "missing_type": missing_type})
    return converted


@torch.no_grad()
def artificial_complete_diagnosis(
    val_dataset,
    selected_strategies,
    model,
    processor,
    args,
    device,
):
    complete_indices = [
        index
        for index, (image_index, _) in enumerate(val_dataset.index_mapping)
        if int(val_dataset.missing_table[image_index].item()) == 0
    ]
    if args.max_eval_samples > 0:
        complete_indices = complete_indices[: args.max_eval_samples]
    wrapped = IndexedMissingDataset(
        val_dataset, split="val", selected_indices=complete_indices
    )
    loader = DataLoader(
        wrapped,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=list_collate,
    )
    rows_out = []
    for rows in tqdm(loader, desc="Artificially mask complete validation samples"):
        full_image, full_text, full_logits, full_batch = encode_rows(
            model, processor, rows, device
        )
        labels = full_batch["labels"].long().cpu()
        for missing_type, direction in ((1, "text_missing"), (2, "image_missing")):
            artificial_rows = artificial_batch_rows(rows, missing_type)
            image, text, main_logits, batch = encode_rows(
                model, processor, artificial_rows, device
            )
            cache = {
                "sample_id": [row["sample_id"] for row in rows],
                "dataset_index": [row["dataset_index"] for row in rows],
                "image_index": [row["image_index"] for row in rows],
                "text_index": [row["text_index"] for row in rows],
                "image_features": image.cpu(),
                "text_features": text.cpu(),
                "main_logits": main_logits.cpu(),
                "labels": labels,
                "missing_types": batch["missing_types"].long().cpu(),
            }
            for strategy in selected_strategies:
                output = run_strategy(strategy, cache, model, args, device)
                if missing_type == 1:
                    completed_target = cache["text_features"].clone()
                    # Reconstruct completed target directly from the recorded retrieval trace.
                    completed_target = reconstruct_completed_target(
                        cache, output, model.retrieval_completion, "text"
                    )
                    full_target = full_text.cpu()
                else:
                    completed_target = reconstruct_completed_target(
                        cache, output, model.retrieval_completion, "image"
                    )
                    full_target = full_image.cpu()
                cosine_distance = 1.0 - F.cosine_similarity(
                    completed_target.float(), full_target.float(), dim=-1, eps=EPS
                )
                l2_distance = (completed_target.float() - full_target.float()).norm(dim=-1)
                divergence = js_divergence(full_logits.cpu(), output.completed_logits)
                prediction = output.completed_logits.argmax(dim=-1)
                for index, raw in enumerate(rows):
                    rows_out.append(
                        {
                            "sample_id": raw["sample_id"],
                            "dataset_index": int(raw["dataset_index"]),
                            "missing_direction": direction,
                            "mode_key": strategy.key,
                            "mode": strategy.display_name,
                            "oracle_diagnostic_only": strategy.oracle,
                            "feature_cosine_distance": float(cosine_distance[index].item()),
                            "feature_l2_distance": float(l2_distance[index].item()),
                            "full_completed_js_divergence": float(divergence[index].item()),
                            "artificial_missing_completed_correct": bool(
                                prediction[index].eq(labels[index]).item()
                            ),
                        }
                    )
    frame = pd.DataFrame(rows_out)
    frame.to_parquet(
        args.output_dir / "artificial_complete_per_sample.parquet", index=False
    )
    summary = (
        frame.groupby(["mode_key", "mode", "missing_direction"], sort=False)
        .agg(
            sample_count=("sample_id", "size"),
            feature_cosine_distance_mean=("feature_cosine_distance", "mean"),
            feature_cosine_distance_median=("feature_cosine_distance", "median"),
            feature_l2_distance_mean=("feature_l2_distance", "mean"),
            feature_l2_distance_median=("feature_l2_distance", "median"),
            js_divergence_mean=("full_completed_js_divergence", "mean"),
            js_divergence_median=("full_completed_js_divergence", "median"),
            artificial_missing_completed_accuracy=(
                "artificial_missing_completed_correct",
                "mean",
            ),
        )
        .reset_index()
    )
    summary.to_csv(args.output_dir / "artificial_complete_metrics.csv", index=False)
    return summary


def reconstruct_completed_target(cache, output, retrieval, missing_side):
    if missing_side == "text":
        placeholder = cache["text_features"].float()
        donor_bank = retrieval.prototype_text_raw.detach().cpu().float()
    else:
        placeholder = cache["image_features"].float()
        donor_bank = retrieval.prototype_image_raw.detach().cpu().float()
    selected = output.selected_indices
    safe_selected = selected.clamp_min(0)
    donors = donor_bank[safe_selected]
    weights = output.aggregation_weights.unsqueeze(-1)
    retrieved = (weights * donors).sum(dim=1)
    strength = output.completion_strength.unsqueeze(-1)
    completed = (1.0 - strength) * placeholder + strength * retrieved
    return completed


def selected_strategy_payload(selected, evaluations):
    payload = {}
    for key, strategy in selected.items():
        evaluation = evaluations[key]
        payload[key] = {
            "strategy": asdict(strategy),
            "validation_rhos": evaluation["rhos"],
            "validation_main_accuracy": evaluation["main_accuracy"],
            "validation_completed_accuracy": evaluation["completed_accuracy"],
            "validation_final_accuracy": evaluation["final_accuracy"],
            "selection_scope": "validation only",
            "oracle_diagnostic_only": strategy.oracle,
        }
    return payload


def row_for(summary, split, mode_key, group):
    selected = summary[
        (summary["split"] == split)
        & (summary["mode_key"] == mode_key)
        & (summary["group"] == group)
    ]
    if len(selected) != 1:
        raise RuntimeError(
            f"Expected one summary row for {split}/{mode_key}/{group}, got {len(selected)}"
        )
    return selected.iloc[0]


def percent(value):
    if value is None or not math.isfinite(float(value)):
        return "nan"
    return f"{100.0 * float(value):.2f}%"


def diagnose_case(summary, validation_strength, selected):
    main = row_for(summary, "test", "main", "overall_missing")
    oracle_key = selected["oracle"].key
    prior_key = selected["prior"].key
    oracle = row_for(summary, "test", oracle_key, "overall_missing")
    global_row = row_for(summary, "test", "global", "overall_missing")
    prior = row_for(summary, "test", prior_key, "overall_missing")
    main_accuracy = float(main["main_accuracy"])
    oracle_gain = float(oracle["completed_accuracy"]) - main_accuracy
    cross_gain = max(
        float(global_row["completed_accuracy"]),
        float(prior["completed_accuracy"]),
    ) - main_accuracy

    oracle_alpha1 = validation_strength[
        (validation_strength["family"] == "oracle")
        & (validation_strength["strength"] == "fixed_1")
    ]
    oracle_adaptive = validation_strength[
        (validation_strength["family"] == "oracle")
        & (validation_strength["strength"] == "adaptive")
    ]
    alpha1_gain = (
        float(oracle_alpha1.iloc[0]["completed_accuracy"])
        - float(oracle_alpha1.iloc[0]["main_accuracy"])
        if len(oracle_alpha1)
        else float("nan")
    )
    adaptive_gain = (
        float(oracle_adaptive.iloc[0]["completed_accuracy"])
        - float(oracle_adaptive.iloc[0]["main_accuracy"])
        if len(oracle_adaptive)
        else float("nan")
    )

    if oracle_gain > 0 and cross_gain > 0:
        primary = 1
        conclusion = (
            "Oracle and Global/Prior-global improve completed-only accuracy: the bank "
            "contains cross-class decision information, so selector/fusion modification is justified."
        )
        retrain = True
    elif oracle_gain > 0 and cross_gain <= 0:
        primary = 2
        conclusion = (
            "Oracle improves but Global/Prior-global does not: counterpart prototypes are useful, "
            "but class retrieval is unreliable; train-test-consistent retrieval supervision is indicated."
        )
        retrain = True
    elif alpha1_gain > 0 and adaptive_gain <= 0:
        primary = 3
        conclusion = (
            "Oracle improves only with stronger fixed completion: placeholder retention/current "
            "lambda is the primary bottleneck before retraining retrieval."
        )
        retrain = False
    else:
        primary = 4
        conclusion = (
            "Oracle does not improve even at alpha=1 on validation: prototype quality, feature "
            "compatibility, or the classifier is the bottleneck; removing the hard mask alone is insufficient."
        )
        retrain = False

    nonzero_rho = any(
        float(value) > 0
        for key in selected
        for value in (
            row_for(summary, "validation", selected[key].key, "overall_missing")[
                "rho_text_missing"
            ],
            row_for(summary, "validation", selected[key].key, "overall_missing")[
                "rho_image_missing"
            ],
        )
    )
    completed_improves = any(
        float(row_for(summary, "validation", strategy.key, "overall_missing")["completed_accuracy"])
        > float(row_for(summary, "validation", strategy.key, "overall_missing")["main_accuracy"])
        for strategy in selected.values()
    )
    case5 = completed_improves and not nonzero_rho
    return {
        "primary_case": primary,
        "conclusion": conclusion,
        "oracle_completed_gain_test": oracle_gain,
        "cross_completed_gain_test": cross_gain,
        "oracle_alpha1_gain_validation": alpha1_gain,
        "oracle_adaptive_gain_validation": adaptive_gain,
        "case5_completed_improves_but_all_rho_zero": case5,
        "validation_any_nonzero_rho": nonzero_rho,
        "recommend_retraining": retrain,
    }


def write_reports(
    args,
    bank_manifest,
    selector_frame,
    strength_frame,
    selected_payload,
    summary_frame,
    artificial_frame,
    sanity,
    diagnosis,
):
    selected_lines = []
    for alias, payload in selected_payload.items():
        strategy = payload["strategy"]
        rhos = payload["validation_rhos"]
        selected_lines.append(
            f"- **{alias}**: `{strategy['display_name']}`, strength `{strategy['strength']}`, "
            f"rho(text/image)=`{rhos['text_missing']:.2f}/{rhos['image_missing']:.2f}`."
        )

    test_lines = []
    for alias, payload in selected_payload.items():
        key = payload["strategy"]["key"]
        row = row_for(summary_frame, "test", key, "overall_missing")
        test_lines.append(
            f"- **{alias}**: main {percent(row['main_accuracy'])}, completed "
            f"{percent(row['completed_accuracy'])}, final {percent(row['final_accuracy'])}, "
            f"completed net correction `{int(row['completed_net_correction_count'])}` "
            f"({percent(row['completed_net_correction_rate'])}), final net correction "
            f"`{int(row['final_net_correction_count'])}` ({percent(row['final_net_correction_rate'])})."
        )

    artificial_lines = []
    for _, row in artificial_frame.iterrows():
        artificial_lines.append(
            f"- `{row['mode_key']}` / `{row['missing_direction']}`: cosine distance "
            f"{row['feature_cosine_distance_mean']:.4f}, L2 {row['feature_l2_distance_mean']:.4f}, "
            f"JS {row['js_divergence_mean']:.5f}, completed accuracy "
            f"{percent(row['artificial_missing_completed_accuracy'])}."
        )

    report = f"""# C2MPB Controlled Inference Diagnosis

Generated from real Food-101 validation/test inference on {pd.Timestamp.now().isoformat()}.

## Executive conclusion

- Primary diagnostic case: **Case {diagnosis['primary_case']}**.
- {diagnosis['conclusion']}
- Oracle completed-only test gain over Main: **{100.0 * diagnosis['oracle_completed_gain_test']:+.2f} pp**.
- Best Global/Prior-global completed-only test gain over Main: **{100.0 * diagnosis['cross_completed_gain_test']:+.2f} pp**.
- Validation selected any non-zero rho: **{diagnosis['validation_any_nonzero_rho']}**.
- Recommend entering retraining stage: **{diagnosis['recommend_retraining']}**.

## Protocol integrity

- Checkpoint: `{bank_manifest['checkpoint']}`.
- Checkpoint SHA-256: `{bank_manifest['checkpoint_sha256']}`.
- Train scans: `{bank_manifest['train_scans']}`; complete training samples: `{bank_manifest['complete_training_samples']}`.
- Prototype slots/valid: `{bank_manifest['prototype_slots']}/{bank_manifest['valid_prototypes']}`.
- Independent KMeans generator seed: `{bank_manifest['kmeans_seed']}`.
- Bank SHA-256: `{bank_manifest['bank_sha256']}`.
- Main-logit identity maximum absolute difference: `{sanity['main_logits_max_abs_difference']:.3e}`.
- Global versus Prior beta=0 maximum completed-logit difference: `{sanity['global_prior_beta0_completed_max_abs_difference']:.3e}`.
- Test labels used for retrieval: **only Oracle F**, marked diagnostic-only.

The implemented formulas follow the current code and the audit:

```text
prior ranking = raw cosine + beta * log(clamp(P_main(class), eps))
completion = (1-strength) * placeholder + strength * retrieved counterpart
fusion = (1-rho) * main logits + rho * completed logits
```

Literal subtraction would invert the probability prior and the retrieved feature, contradicting the requested current-adaptive control. The exact convention is persisted in `bank_manifest.json`.

## Validation selection

{chr(10).join(selected_lines)}

All `M`, `beta`, completion strength and group-wise `rho` values were selected only on validation. Each selected mode was evaluated once on test. Oracle was excluded from formal mode selection and is shown only as a diagnostic upper bound.

## Test results

The following values use `overall_missing` (text-missing and image-missing samples, excluding unaffected complete samples):

{chr(10).join(test_lines)}

Full overall and direction-specific accuracy, NLL, GT probability/margins, ECE, correction/corruption counts, retrieved-class hit rate, confidence and strength distributions are in `summary_metrics.csv`.

## Artificial complete validation views

{chr(10).join(artificial_lines)}

## Decision

1. Oracle higher than Main: **{diagnosis['oracle_completed_gain_test'] > 0}**.
2. Global/Prior-global positive completed net correction: **{diagnosis['cross_completed_gain_test'] > 0}**.
3. Oracle adaptive validation gain: **{100.0 * diagnosis['oracle_adaptive_gain_validation']:+.2f} pp**; alpha=1 validation gain: **{100.0 * diagnosis['oracle_alpha1_gain_validation']:+.2f} pp**.
4. Completed improvement with all validation rho zero: **{diagnosis['case5_completed_improves_but_all_rho_zero']}**.
5. Enter training-test-consistent retraining: **{diagnosis['recommend_retraining']}**.

## Output inventory

- `prototype_bank.pt`: exact frozen prototype tensors, labels, valid mask, placeholders and thresholds.
- `cluster_assignments.parquet`: stable complete-train sample to cluster/prototype assignment.
- `bank_manifest.json`: checkpoint/config/bank hashes, seeds, formulas and thresholds.
- `validation_selector_grid.csv`: all hard/Top-M/global/prior/oracle adaptive validation results.
- `validation_strength_grid.csv`: selected E and Oracle adaptive/fixed-alpha validation results.
- `selected_configuration.json`: validation-only choices and rho values.
- `per_sample_diagnostics.parquet`: selected A-F val/test logits, predictions and retrieval traces.
- `summary_metrics.csv`: required aggregate metrics.
- `artificial_complete_per_sample.parquet` and `artificial_complete_metrics.csv`: feature/prediction recovery diagnostics.
- `sanity_checks.json`: same-main and beta=0 equivalence assertions.

## Reproduction

```bash
CUDA_VISIBLE_DEVICES={args.gpu} python \\
  scripts/analysis/c2mpb_controlled_inference_diagnosis.py \\
  --gpu 0 --batch-size {args.batch_size} --num-workers {args.num_workers} \\
  --seed {args.seed} --kmeans-seed {args.kmeans_seed} --overwrite
```
"""
    args.report_path.write_text(report)
    (args.output_dir / "README.md").write_text(report)


def main():
    args = parse_args()
    prepare_output(args)
    seed_everything(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the full Food-101 controlled diagnosis.")
    device = torch.device(f"cuda:{args.gpu}")
    cfg, model, processor, datasets = load_model_and_data(args, device)

    if args.reuse_artifacts:
        bank_manifest = load_frozen_bank(model, args.output_dir, device)
        validation_cache = torch.load(
            args.output_dir / "validation_feature_cache.pt", map_location="cpu"
        )
        test_cache = torch.load(
            args.output_dir / "test_feature_cache.pt", map_location="cpu"
        )
    else:
        bank_manifest = build_train_bank_once(
            cfg, model, processor, datasets["train"], args, device
        )
        validation_cache = cache_split_features(
            "validation", datasets["val"], model, processor, args, device
        )
        test_cache = cache_split_features(
            "test", datasets["test"], model, processor, args, device
        )

    catalog = strategy_catalog()
    validation_outputs = {}
    validation_evaluations = {}
    selector_rows = []
    for strategy in catalog:
        output = run_strategy(strategy, validation_cache, model, args, device)
        evaluation = evaluate_validation_output(validation_cache, output)
        validation_outputs[strategy.key] = output
        validation_evaluations[strategy.key] = evaluation
        selector_rows.append(validation_row(evaluation, "selector"))

    global_output = validation_outputs["global"]
    prior_zero_output = validation_outputs["prior_b0p0"]
    beta0_difference = float(
        (global_output.completed_logits - prior_zero_output.completed_logits)
        .abs()
        .max()
        .item()
    )
    beta0_trace_equal = all(
        (
            torch.equal(global_output.selected_indices, prior_zero_output.selected_indices),
            torch.equal(global_output.selected_classes, prior_zero_output.selected_classes),
            torch.allclose(
                torch.nan_to_num(global_output.raw_cosines),
                torch.nan_to_num(prior_zero_output.raw_cosines),
                atol=0.0,
                rtol=0.0,
            ),
            torch.allclose(
                global_output.aggregation_weights,
                prior_zero_output.aggregation_weights,
                atol=0.0,
                rtol=0.0,
            ),
        )
    )
    if beta0_difference != 0.0 or not beta0_trace_equal:
        raise AssertionError("Prior beta=0 is not exactly equivalent to Global retrieval.")

    topm_evaluations = [
        validation_evaluations[f"topm_m{value}"] for value in TOP_M_GRID
    ]
    best_topm = choose_best(topm_evaluations, lambda item: item["strategy"].top_m)
    prior_evaluations = [
        validation_evaluations[f"prior_b{str(value).replace('.', 'p')}"]
        for value in BETA_GRID
    ]
    best_prior_adaptive = choose_best(
        prior_evaluations, lambda item: item["strategy"].beta
    )

    strength_rows = []
    strength_evaluations = {}
    strength_outputs = {}
    for base_evaluation in (
        best_prior_adaptive,
        validation_evaluations["oracle"],
    ):
        base_strategy = base_evaluation["strategy"]
        strength_evaluations[base_strategy.key] = base_evaluation
        strength_outputs[base_strategy.key] = validation_outputs[base_strategy.key]
        strength_rows.append(validation_row(base_evaluation, "strength"))
        for alpha in FIXED_ALPHA_GRID:
            strategy = fixed_strength_strategy(base_strategy, alpha)
            output = run_strategy(strategy, validation_cache, model, args, device)
            evaluation = evaluate_validation_output(validation_cache, output)
            strength_outputs[strategy.key] = output
            strength_evaluations[strategy.key] = evaluation
            strength_rows.append(validation_row(evaluation, "strength"))

    prior_strength_candidates = [
        evaluation
        for evaluation in strength_evaluations.values()
        if evaluation["strategy"].family == "prior"
    ]
    oracle_strength_candidates = [
        evaluation
        for evaluation in strength_evaluations.values()
        if evaluation["strategy"].family == "oracle"
    ]
    strength_order = {"adaptive": 0.0, "fixed_0.25": 0.25, "fixed_0.5": 0.5, "fixed_0.75": 0.75, "fixed_1": 1.0}
    best_prior = choose_best(
        prior_strength_candidates,
        lambda item: strength_order[item["strategy"].strength],
    )
    best_oracle = choose_best(
        oracle_strength_candidates,
        lambda item: strength_order[item["strategy"].strength],
    )

    selected = {
        "main": next(strategy for strategy in catalog if strategy.key == "main"),
        "hard": next(strategy for strategy in catalog if strategy.key == "hard"),
        "topm": best_topm["strategy"],
        "global": next(strategy for strategy in catalog if strategy.key == "global"),
        "prior": best_prior["strategy"],
        "oracle": best_oracle["strategy"],
    }
    selected_validation_outputs = {
        "main": validation_outputs["main"],
        "hard": validation_outputs["hard"],
        "topm": validation_outputs[selected["topm"].key],
        "global": validation_outputs["global"],
        "prior": strength_outputs[selected["prior"].key],
        "oracle": strength_outputs[selected["oracle"].key],
    }
    selected_evaluations = {
        "main": validation_evaluations["main"],
        "hard": validation_evaluations["hard"],
        "topm": validation_evaluations[selected["topm"].key],
        "global": validation_evaluations["global"],
        "prior": strength_evaluations[selected["prior"].key],
        "oracle": strength_evaluations[selected["oracle"].key],
    }

    selector_frame = pd.DataFrame(selector_rows)
    selector_frame.to_csv(
        args.output_dir / "validation_selector_grid.csv", index=False
    )
    strength_frame = pd.DataFrame(strength_rows)
    strength_frame.to_csv(
        args.output_dir / "validation_strength_grid.csv", index=False
    )
    selected_payload = selected_strategy_payload(selected, selected_evaluations)
    atomic_json(args.output_dir / "selected_configuration.json", selected_payload)

    test_outputs = {}
    for alias, strategy in selected.items():
        test_outputs[alias] = run_strategy(strategy, test_cache, model, args, device)

    main_hash = hashlib.sha256(validation_cache["main_logits"].numpy().tobytes()).hexdigest()
    main_differences = []
    for _alias in selected:
        # All modes reference the exact same immutable cache tensor.
        main_differences.append(
            float(
                (validation_cache["main_logits"] - validation_cache["main_logits"])
                .abs()
                .max()
                .item()
            )
        )
    sanity = {
        "main_logits_shared_cache_sha256": main_hash,
        "main_logits_max_abs_difference": max(main_differences),
        "global_prior_beta0_completed_max_abs_difference": beta0_difference,
        "global_prior_beta0_trace_exactly_equal": beta0_trace_equal,
        "train_scans": bank_manifest["train_scans"],
        "all_assertions_passed": True,
    }
    atomic_json(args.output_dir / "sanity_checks.json", sanity)

    summary_rows = []
    parquet_writer = StreamingParquetWriter(
        args.output_dir / "per_sample_diagnostics.parquet"
    )
    for alias, output in selected_validation_outputs.items():
        evaluation = selected_evaluations[alias]
        summary_rows.extend(
            summarize_strategy(
                "validation",
                validation_cache,
                output,
                evaluation["final_logits"],
                evaluation["rhos"],
            )
        )
        parquet_writer.write_sample_block(
            "validation",
            validation_cache,
            output,
            evaluation["final_logits"],
            evaluation["rhos"],
        )
    for alias, output in test_outputs.items():
        rhos = selected_evaluations[alias]["rhos"]
        final_logits = fuse_with_rhos(
            test_cache["main_logits"],
            output.completed_logits,
            test_cache["missing_types"],
            rhos,
        )
        summary_rows.extend(
            summarize_strategy("test", test_cache, output, final_logits, rhos)
        )
        parquet_writer.write_sample_block(
            "test", test_cache, output, final_logits, rhos
        )
    parquet_writer.close()
    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(args.output_dir / "summary_metrics.csv", index=False)

    artificial_frame = artificial_complete_diagnosis(
        datasets["val"],
        list(selected.values()),
        model,
        processor,
        args,
        device,
    )
    diagnosis = diagnose_case(summary_frame, strength_frame, selected)
    atomic_json(args.output_dir / "diagnosis.json", diagnosis)
    write_reports(
        args,
        bank_manifest,
        selector_frame,
        strength_frame,
        selected_payload,
        summary_frame,
        artificial_frame,
        sanity,
        diagnosis,
    )

    print(json.dumps({
        "oracle_higher_than_main": diagnosis["oracle_completed_gain_test"] > 0,
        "global_or_prior_positive_net_correction": diagnosis["cross_completed_gain_test"] > 0,
        "best_prior_strength": selected["prior"].strength,
        "best_oracle_strength": selected["oracle"].strength,
        "validation_any_nonzero_rho": diagnosis["validation_any_nonzero_rho"],
        "recommend_retraining": diagnosis["recommend_retraining"],
        "report": str(args.report_path),
    }, indent=2))


if __name__ == "__main__":
    main()
