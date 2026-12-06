import copy
import hashlib
import json
import math
import os
import time

import nni
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from torch.amp import GradScaler, autocast
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from utils import AverageMeter, ProgressMeter

from .evaluator import Evaluator


class Trainer:
    def __init__(self, cfg, dataloaders, model):
        super().__init__()

        self.cfg = cfg
        self.current_epoch = 0
        self.current_iter = 0
        self.epochs = cfg.train.EPOCHS
        self.dataloaders = dataloaders

        if cfg.train.GPU is None:
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(f"cuda:{cfg.train.GPU[0]}") if isinstance(cfg.train.GPU, list) else torch.device(f"cuda:{cfg.train.GPU}")

        self.model = model.to(self.device)
        self.use_counterfactual_prototype_guidance = bool(
            cfg.model.get("USE_COUNTERFACTUAL_PROTOTYPE_GUIDANCE", False)
        )
        self.use_causal_shared_specific = bool(cfg.model.get("USE_CAUSAL_SHARED_SPECIFIC", False))
        self.prototype_loss_weight = float(
            cfg.model.get("PROTOTYPE_LOSS_WEIGHT", cfg.model.get("INVARIANCE_LOSS_WEIGHT", 0.0))
        )
        self.prototype_warmup_epochs = int(cfg.model.get("PROTOTYPE_WARMUP_EPOCHS", 0))
        self.prototype_ramp_epochs = int(cfg.model.get("PROTOTYPE_RAMP_EPOCHS", 1))
        self.invariance_loss_weight = float(cfg.model.get("INVARIANCE_LOSS_WEIGHT", 0.0))
        self.separation_loss_weight = float(cfg.model.get("SEPARATION_LOSS_WEIGHT", 0.0))
        retrieval_cfg = cfg.model.get("retrieval_completion", {})
        self.retrieval_mode = str(retrieval_cfg.get("MODE", "direct"))
        self.cf_loss_weight = float(
            retrieval_cfg.get(
                "CF_KL_LOSS_WEIGHT",
                retrieval_cfg.get(
                    "PROTOTYPE_CONSISTENCY_LOSS_WEIGHT",
                    retrieval_cfg.get("RET_LOGIT_LOSS_WEIGHT", 0.0),
                ),
            )
        )
        self.cf_label_loss_weight = float(retrieval_cfg.get("CF_LABEL_LOSS_WEIGHT", 0.0))
        self.cf_detach_teacher = bool(retrieval_cfg.get("CF_DETACH_TEACHER", True))
        self.cf_real_missing_kl_weight = float(
            retrieval_cfg.get("CF_REAL_MISSING_KL_WEIGHT", 0.0)
        )
        self.proto_conf_threshold = float(retrieval_cfg.get("PROTO_CONF_THRESHOLD", 0.5))
        self.ret_logit_loss_weight = float(retrieval_cfg.get("RET_LOGIT_LOSS_WEIGHT", 0.0))
        self.ret_feat_loss_weight = float(retrieval_cfg.get("RET_FEAT_LOSS_WEIGHT", 0.0))
        self.use_ema_teacher = bool(retrieval_cfg.get("USE_EMA_TEACHER", True))
        self.ema_decay = float(retrieval_cfg.get("EMA_DECAY", 0.999))
        self.enable_validation_router = bool(retrieval_cfg.get("ENABLE_VALIDATION_ROUTER", False))
        self.router_rho_grid = [float(v) for v in retrieval_cfg.get("ROUTER_RHO_GRID", [0.0])]
        self.router_select_by_missing_type = bool(retrieval_cfg.get("ROUTER_SELECT_BY_MISSING_TYPE", True))
        self.router_min_improvement = float(retrieval_cfg.get("ROUTER_MIN_IMPROVEMENT", 0.0))
        self.save_bank_artifacts = bool(
            retrieval_cfg.get("SAVE_BANK_ARTIFACTS", False)
        )
        self.current_router_config = None
        self.sensitivity_gradient_targets = {
            str(value)
            for value in cfg.train.get("SENSITIVITY_GRADIENT_TARGETS", [])
        }
        self.sensitivity_gradient_audited = set()
        self.sensitivity_gradient_attempts = {
            name: 0 for name in self.sensitivity_gradient_targets
        }

        # Build criterion
        if cfg.dataset.MULTI_LABEL:
            self.criterion = nn.BCEWithLogitsLoss()
        else:
            self.criterion = nn.CrossEntropyLoss()

        # Optimizer and LR scheduler
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=cfg.train.LR,
            weight_decay=cfg.train.WEIGHT_DECAY,
            eps=1e-8, 
            betas=(0.9, 0.98),
        )
        num_training_steps = len(dataloaders["train"]) * self.epochs
        num_warmup_steps = int(num_training_steps * cfg.train.WARMUP_RATIO)
        self.lr_scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )

        # Fp16 training
        self.scaler = GradScaler()

        # Build evaluator
        self.evaluator = Evaluator(cfg.test)
        
        # Initialize best score and best epoch
        self.best_score = 0.0
        self.best_epoch = -1
        self.num_no_improvement = 0

        retrieval_completion = self._retrieval_completion()
        if retrieval_completion is not None and retrieval_completion.enabled:
            logger.info(
                "Retrieval completion config: "
                f"mode={retrieval_completion.mode}, use_in_eval={retrieval_completion.use_in_eval}, "
                f"cf_weight={self.cf_loss_weight}, ret_logit_weight={self.ret_logit_loss_weight}, "
                f"ret_feat_weight={self.ret_feat_loss_weight}, "
                f"real_missing_weight={self.cf_real_missing_kl_weight}"
            )

        self.ema_model = None
        if retrieval_completion is not None and retrieval_completion.enabled and self.use_ema_teacher:
            self._init_ema_model()

    def _init_ema_model(self):
        self.ema_model = copy.deepcopy(self.model).to(self.device)
        self.ema_model.eval()
        for param in self.ema_model.parameters():
            param.requires_grad_(False)
        logger.info(f"EMA teacher initialized for retrieval/prototype features (decay={self.ema_decay}).")

    @torch.no_grad()
    def _update_ema_model(self):
        if self.ema_model is None:
            return
        for ema_param, param in zip(self.ema_model.parameters(), self.model.parameters()):
            ema_param.data.mul_(self.ema_decay).add_(param.data, alpha=1.0 - self.ema_decay)

    @torch.no_grad()
    def _ema_main_logits(self, batch):
        if self.ema_model is None:
            return None
        was_training = self.ema_model.training
        self.ema_model.eval()
        image_features, text_features = self.ema_model.encode_features(batch)
        logits = self.ema_model.cls_head(torch.cat([image_features, text_features], dim=1))
        if was_training:
            self.ema_model.train()
        return logits

    def train(self):
        for epoch in range(self.epochs):
            self.current_epoch = epoch
            self._set_model_epoch(epoch)
            self._maybe_rebuild_retrieval_bank(reason=f"epoch {epoch+1} start")
            self.train_loop()
            if (epoch + 1) % self.cfg.train.EVAL_FREQ == 0:
                score = self.evaluate(self.dataloaders["val"], split_name="Val")
                logger.info(f"Validation score: {score:.2f}")

                if "hparams_search" in self.cfg:
                    nni.report_intermediate_result(score)

                if self.best_score < score:
                    self.best_score = score
                    self.best_epoch = epoch
                    self.num_no_improvement = 0
                    logger.info(f"New best score: {self.best_score:.2f} at epoch {self.best_epoch+1}")
                    if "hparams_search" not in self.cfg:
                        self.save_checkpoint()
                else:
                    self.num_no_improvement += 1
                    if self.num_no_improvement >= self.cfg.train.EARLY_STOPPING:
                        logger.info(f"Early stopping at epoch {epoch+1}")
                        break

        # Only evaluate at the end if no evaluation was done during training
        if self.best_score == 0.0:
            self.best_score = self.evaluate(self.dataloaders["val"], split_name="Val")
            self.best_epoch = self.current_epoch
            logger.info(f"Validation score: {self.best_score:.2f}")
            if "nni" not in self.cfg:
                self.save_checkpoint()
        
        if "hparams_search" not in self.cfg:
            if bool(self.cfg.test.get("DEFER_FINAL_TEST", False)):
                logger.info(
                    "Per-run final test deferred. The batch reproduction pipeline will run "
                    "the unified validation-gated Global/Main evaluation after all checkpoints exist."
                )
            elif bool(self.cfg.test.get("UNIFIED_FINAL_EVAL", False)):
                logger.info(
                    "Legacy per-run test skipped. src/main.py will load the best checkpoint "
                    "through the unified validation-gated Main/Global Final evaluator."
                )
            else:
                ckpt_path = os.path.join(self.cfg.OUTPUT_DIR, "checkpoints", "best_model.pt")
                state_dict = torch.load(ckpt_path, map_location=self.device)
                self.model.load_learned_weights(state_dict)
                self._maybe_rebuild_retrieval_bank(reason="before final test", force_eval=True)
                test_score = self.evaluate(self.dataloaders["test"], split_name="Test")
                logger.info(f"Test score: {test_score:.2f}")

    def _set_model_epoch(self, epoch):
        if hasattr(self.model, "set_epoch"):
            self.model.set_epoch(epoch)

    def _retrieval_completion(self):
        return getattr(self.model, "retrieval_completion", None)

    def _retrieval_aux_enabled(self):
        retrieval_completion = self._retrieval_completion()
        return (
            retrieval_completion is not None
            and retrieval_completion.enabled
            and retrieval_completion.mode == "train_aux"
        )

    def _prototype_warmup_factor(self):
        epoch = int(self.current_epoch)
        if epoch < self.prototype_warmup_epochs:
            return 0.0
        return min(1.0, (epoch - self.prototype_warmup_epochs + 1) / max(1, self.prototype_ramp_epochs))

    def _audit_sensitivity_loss_gradients(self, components):
        pending = self.sensitivity_gradient_targets - self.sensitivity_gradient_audited
        if not pending:
            return

        trainable = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        audit_path = os.path.join(self.cfg.OUTPUT_DIR, "sensitivity_loss_gradient_audit.jsonl")
        for name in sorted(pending):
            if name not in components:
                continue
            raw_loss, weighted_loss = components[name]
            if (
                raw_loss is None
                or weighted_loss is None
                or not weighted_loss.requires_grad
                or not torch.isfinite(raw_loss.detach()).item()
                or not torch.isfinite(weighted_loss.detach()).item()
                or abs(float(raw_loss.detach().item())) <= 0.0
                or abs(float(weighted_loss.detach().item())) <= 0.0
            ):
                continue
            if name == "prototype" and self._prototype_warmup_factor() < 1.0:
                continue
            if self.sensitivity_gradient_attempts.get(name, 0) >= 5:
                continue

            self.sensitivity_gradient_attempts[name] = (
                self.sensitivity_gradient_attempts.get(name, 0) + 1
            )
            gradients = torch.autograd.grad(
                weighted_loss,
                trainable,
                retain_graph=True,
                allow_unused=True,
            )
            squared_norm = 0.0
            nonzero_tensors = 0
            for gradient in gradients:
                if gradient is None:
                    continue
                value = float(gradient.detach().float().pow(2).sum().item())
                if value > 0.0:
                    nonzero_tensors += 1
                    squared_norm += value
            gradient_l2 = squared_norm ** 0.5
            if not math.isfinite(gradient_l2) or gradient_l2 <= 0.0:
                continue

            record = {
                "loss": name,
                "epoch": int(self.current_epoch + 1),
                "iteration": int(self.current_iter),
                "raw_loss": float(raw_loss.detach().item()),
                "weighted_contribution": float(weighted_loss.detach().item()),
                "gradient_l2": gradient_l2,
                "nonzero_gradient_tensors": int(nonzero_tensors),
            }
            with open(audit_path, "a") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
            logger.info(
                "SENSITIVITY_LOSS_AUDIT "
                f"loss={name} raw={record['raw_loss']:.8g} "
                f"weighted={record['weighted_contribution']:.8g} "
                f"gradient_l2={gradient_l2:.8g} "
                f"nonzero_tensors={nonzero_tensors}"
            )
            self.sensitivity_gradient_audited.add(name)

    def _compute_counterfactual_prototype_consistency_loss(self, outputs):
        logits_key = "cf_logits" if "cf_logits" in outputs else "ret_logits"
        if logits_key not in outputs:
            return None

        if self.cfg.dataset.MULTI_LABEL:
            teacher_logits = (
                outputs["logits"].detach()
                if self.cf_detach_teacher
                else outputs["logits"]
            )
            target = torch.sigmoid(teacher_logits)
            per_sample = F.binary_cross_entropy_with_logits(
                outputs[logits_key],
                target,
                reduction="none",
            ).mean(dim=-1)
        else:
            teacher_logits = (
                outputs["logits"].detach()
                if self.cf_detach_teacher
                else outputs["logits"]
            )
            target = F.softmax(teacher_logits, dim=-1)
            log_prob = F.log_softmax(outputs[logits_key], dim=-1)
            per_sample = F.kl_div(log_prob, target, reduction="none").sum(dim=-1)

        proto_conf = outputs.get("proto_conf", outputs.get("retrieval_conf", None))
        if proto_conf is not None:
            weights = proto_conf.detach().to(per_sample.device).float().view(-1)
            if weights.numel() == per_sample.numel():
                return (per_sample * weights).sum() / (weights.sum() + 1e-6)

        return per_sample.mean()

    def _compute_retrieval_logit_loss(self, outputs):
        return self._compute_counterfactual_prototype_consistency_loss(outputs)

    def _per_sample_consistency_loss(self, student_logits, teacher_logits):
        teacher_logits = (
            teacher_logits.detach()
            if self.cf_detach_teacher
            else teacher_logits
        )
        if self.cfg.dataset.MULTI_LABEL:
            target = torch.sigmoid(teacher_logits)
            return F.binary_cross_entropy_with_logits(
                student_logits,
                target,
                reduction="none",
            ).mean(dim=-1)

        target = F.softmax(teacher_logits, dim=-1)
        log_prob = F.log_softmax(student_logits, dim=-1)
        return F.kl_div(log_prob, target, reduction="none").sum(dim=-1)

    def _compute_complete_cf_losses(self, outputs):
        if "cf_complete_logits" not in outputs:
            return None, None

        cf_logits = outputs["cf_complete_logits"]
        teacher_logits = outputs["cf_complete_teacher_logits"]
        cf_labels = outputs["cf_complete_labels"]
        consistency_loss = self._per_sample_consistency_loss(cf_logits, teacher_logits).mean()
        label_loss = self.criterion(cf_logits, cf_labels)
        return consistency_loss, label_loss

    def _compute_real_missing_cf_loss(self, outputs, batch, ema_logits=None):
        if "cf_logits" not in outputs or "missing_types" not in batch:
            return None

        missing_types = batch["missing_types"].to(outputs["logits"].device).view(-1)
        missing_mask = missing_types != 0
        if not bool(missing_mask.any().item()):
            return None

        confidence = outputs.get("proto_conf", outputs.get("retrieval_conf", None))
        if confidence is None or confidence.numel() != missing_mask.numel():
            return None
        confidence = confidence.detach().to(outputs["logits"].device).float().view(-1)
        high_confidence = missing_mask & (confidence > self.proto_conf_threshold)
        if not bool(high_confidence.any().item()):
            return None

        teacher_logits = ema_logits if ema_logits is not None else outputs["logits"].detach()
        per_sample = self._per_sample_consistency_loss(
            outputs["cf_logits"][high_confidence],
            teacher_logits.detach()[high_confidence],
        )
        weights = confidence[high_confidence]
        return (per_sample * weights).sum() / (weights.sum() + 1e-6)

    def _weighted_real_missing_cf_loss(self, outputs, batch):
        zero = outputs["logits"].float().new_zeros(())
        if self.cf_real_missing_kl_weight <= 0.0:
            return zero, zero

        ema_logits = self._ema_main_logits(batch) if self.ema_model is not None else None
        real_missing_loss = self._compute_real_missing_cf_loss(
            outputs,
            batch,
            ema_logits=ema_logits,
        )
        if real_missing_loss is None:
            return zero, zero
        return real_missing_loss, self.cf_real_missing_kl_weight * real_missing_loss

    def _maybe_rebuild_retrieval_bank(self, reason, force_eval=False):
        retrieval_completion = self._retrieval_completion()
        if retrieval_completion is None or not retrieval_completion.enabled:
            return

        if force_eval and not retrieval_completion.use_in_eval and not self.enable_validation_router:
            return

        rebuild_each_epoch = (
            retrieval_completion.should_rebuild_each_epoch()
            if hasattr(retrieval_completion, "should_rebuild_each_epoch")
            else retrieval_completion.rebuild_bank_each_epoch
        )
        should_rebuild = (
            force_eval
            or rebuild_each_epoch
            or retrieval_completion.bank_size <= 0
        )
        if not should_rebuild:
            return

        feature_model = self.ema_model if (self.ema_model is not None and not force_eval) else None
        logger.info(
            f"Building retrieval completion bank ({reason})"
            f"{' with EMA features' if feature_model is not None else ''}."
        )
        previous = None
        if retrieval_completion.num_valid_prototypes > 0:
            valid = retrieval_completion.prototype_valid_mask.bool()
            previous = {
                "joint": retrieval_completion.prototype_joint_norm[
                    valid
                ].detach().float().cpu(),
                "labels": retrieval_completion.prototype_label[
                    valid
                ].detach().long().cpu(),
            }
        started = time.perf_counter()
        self.model.build_retrieval_bank(
            self.dataloaders["train"],
            device=self.device,
            feature_model=feature_model,
        )
        elapsed = time.perf_counter() - started
        build_stats = dict(getattr(self.model, "last_bank_build_stats", {}))
        drift = float("nan")
        if previous is not None and retrieval_completion.num_valid_prototypes > 0:
            valid = retrieval_completion.prototype_valid_mask.bool()
            current_joint = retrieval_completion.prototype_joint_norm[
                valid
            ].detach().float().cpu()
            current_labels = retrieval_completion.prototype_label[
                valid
            ].detach().long().cpu()
            distances = []
            for label in torch.unique(current_labels).tolist():
                current_mask = current_labels == int(label)
                previous_mask = previous["labels"] == int(label)
                if not bool(previous_mask.any()):
                    continue
                similarity = (
                    current_joint[current_mask]
                    @ previous["joint"][previous_mask].T
                )
                distances.append(1.0 - similarity.max(dim=1).values)
            if distances:
                drift = float(torch.cat(distances).mean().item())
        event = {
            "epoch": int(self.current_epoch + 1),
            "reason": str(reason),
            "total_seconds": float(elapsed),
            "prototype_drift": drift,
            **build_stats,
        }
        if self.save_bank_artifacts:
            bank_dir = os.path.join(self.cfg.OUTPUT_DIR, "prototype_banks")
            os.makedirs(bank_dir, exist_ok=True)
            slug = (
                str(reason).lower().replace(" ", "_").replace("/", "_")
            )
            bank_path = os.path.join(
                bank_dir,
                f"epoch_{self.current_epoch + 1:03d}_{slug}.pt",
            )
            torch.save(retrieval_completion.export_bank_state(), bank_path)
            event["bank_path"] = bank_path
            audit_path = os.path.join(
                self.cfg.OUTPUT_DIR,
                "prototype_bank_lifecycle.jsonl",
            )
            with open(audit_path, "a") as handle:
                handle.write(json.dumps(event, sort_keys=True) + "\n")
        logger.info(
            "Prototype bank lifecycle: "
            f"scan={event.get('scan_seconds', float('nan')):.3f}s "
            f"kmeans={event.get('kmeans_seconds', float('nan')):.3f}s "
            f"total={elapsed:.3f}s drift={drift:.6f}"
        )

    def _router_enabled(self):
        retrieval_completion = self._retrieval_completion()
        return (
            retrieval_completion is not None
            and retrieval_completion.enabled
            and self.enable_validation_router
        )

    def _router_group_codes(self):
        return {
            "complete": 0,
            "text_missing": 1,
            "image_missing": 2,
        }

    def _router_config_paths(self):
        output_path = os.path.join(self.cfg.OUTPUT_DIR, "router_config.json")
        checkpoint_path = os.path.join(self.cfg.OUTPUT_DIR, "checkpoints", "router_config.json")
        return output_path, checkpoint_path

    def _save_router_config(self, router_config):
        output_path, _ = self._router_config_paths()
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as handle:
            json.dump(router_config, handle, indent=2, sort_keys=True)
        self.current_router_config = router_config
        logger.info(f"Validation router saved to {output_path}: {router_config}")

    def _load_router_config(self):
        output_path, checkpoint_path = self._router_config_paths()
        paths = []
        configured_checkpoint = self.cfg.test.get("CHECKPOINT_PATH", None)
        if configured_checkpoint:
            paths.append(
                os.path.join(os.path.dirname(configured_checkpoint), "router_config.json")
            )
        paths.extend((checkpoint_path, output_path))
        for path in dict.fromkeys(paths):
            if os.path.exists(path):
                with open(path, "r") as handle:
                    router_config = json.load(handle)
                logger.info(f"Loaded router config from {path}: {router_config}")
                return router_config
        logger.warning("Router config not found; routed evaluation falls back to main logits.")
        return None

    def _fuse_logits_with_router(self, logits, cf_logits, missing_types, router_config):
        if cf_logits is None or missing_types is None or router_config is None:
            return logits
        fused = logits.clone()
        for group_name, group_code in self._router_group_codes().items():
            rho = float(router_config.get(group_name, 0.0))
            if rho <= 0:
                continue
            group_mask = missing_types == group_code
            if bool(group_mask.any().item()):
                fused[group_mask] = (1.0 - rho) * logits[group_mask] + rho * cf_logits[group_mask]
        return fused

    def _calibrate_router(self, logits, cf_logits, labels, missing_types, split_name):
        if cf_logits is None or missing_types is None:
            return None, logits

        router_config = {}
        for group_name, group_code in self._router_group_codes().items():
            group_mask = missing_types == group_code
            if not bool(group_mask.any().item()):
                router_config[group_name] = 0.0
                continue

            main_score = self.evaluator(logits[group_mask], labels[group_mask]).item() * 100.0
            best_rho = 0.0
            best_score = main_score
            for rho in self.router_rho_grid:
                rho = float(rho)
                fused = (1.0 - rho) * logits[group_mask] + rho * cf_logits[group_mask]
                score = self.evaluator(fused, labels[group_mask]).item() * 100.0
                if score > best_score:
                    best_score = score
                    best_rho = rho

            if best_score - main_score < self.router_min_improvement:
                best_rho = 0.0
                best_score = main_score

            router_config[group_name] = float(best_rho)
            logger.info(
                f"{split_name} router {group_name}: main={main_score:.2f} "
                f"best={best_score:.2f} rho={best_rho}"
            )

        self._save_router_config(router_config)
        return router_config, self._fuse_logits_with_router(logits, cf_logits, missing_types, router_config)
        
    def train_loop(self):
        batch_time = AverageMeter('Time', ':6.3f')
        data_time = AverageMeter('Data', ':6.3f')
        losses = AverageMeter('Loss', ':6.3f')
        progress_meters = [batch_time, data_time, losses]
        use_aux_logging = (
            self.use_counterfactual_prototype_guidance
            or self.use_causal_shared_specific
            or self._retrieval_aux_enabled()
        )
        if use_aux_logging:
            cls_losses = AverageMeter('Cls', ':6.3f')
            progress_meters.append(cls_losses)
        else:
            cls_losses = None

        if self.use_counterfactual_prototype_guidance:
            prototype_losses = AverageMeter('Proto', ':6.3f')
            prototype_weighted_losses = AverageMeter('Proto_w', ':6.3f')
            invariance_losses = AverageMeter('Inv', ':6.3f')
            progress_meters.extend([prototype_losses, prototype_weighted_losses, invariance_losses])
        elif self.use_causal_shared_specific:
            prototype_losses = None
            prototype_weighted_losses = None
            invariance_losses = AverageMeter('Inv', ':6.3f')
            progress_meters.append(invariance_losses)
        else:
            prototype_losses = invariance_losses = None
            prototype_weighted_losses = None

        if self.use_counterfactual_prototype_guidance or self.use_causal_shared_specific:
            separation_losses = AverageMeter('Sep', ':6.3f')
            separation_weighted_losses = AverageMeter('Sep_w', ':6.3f')
            progress_meters.extend([separation_losses, separation_weighted_losses])
        else:
            separation_losses = None
            separation_weighted_losses = None

        if self._retrieval_aux_enabled():
            counterfactual_losses = AverageMeter('CF', ':6.3f')
            retrieval_losses = AverageMeter('Ret', ':6.3f')
            cf_kl_weighted_losses = AverageMeter('CF_KL_w', ':6.3f')
            cf_label_losses = AverageMeter('CF_Label', ':6.3f')
            cf_label_weighted_losses = AverageMeter('CF_Label_w', ':6.3f')
            cf_real_losses = AverageMeter('CF_Real', ':6.3f')
            cf_real_weighted_losses = AverageMeter('CF_Real_w', ':6.3f')
            progress_meters.extend([
                counterfactual_losses,
                cf_kl_weighted_losses,
                cf_label_losses,
                cf_label_weighted_losses,
                cf_real_losses,
                cf_real_weighted_losses,
                retrieval_losses,
            ])
        else:
            counterfactual_losses = retrieval_losses = None
            cf_kl_weighted_losses = None
            cf_label_losses = cf_label_weighted_losses = None
            cf_real_losses = cf_real_weighted_losses = None

        retrieval_completion = self._retrieval_completion()
        if retrieval_completion is not None and retrieval_completion.enabled:
            retrieval_lambda = AverageMeter('R-Lambda', ':.4f')
            retrieval_lambda_image = AverageMeter('R-LambdaImg', ':.4f')
            retrieval_lambda_text = AverageMeter('R-LambdaTxt', ':.4f')
            retrieval_applied = AverageMeter('R-Applied', ':.4f')
            retrieval_bank = AverageMeter('R-Bank', ':.1f')
            donor_agreement_image = AverageMeter('DonorAgreeImg', ':.4f')
            donor_agreement_text = AverageMeter('DonorAgreeTxt', ':.4f')
            proto_conf = AverageMeter('P-Conf', ':.4f')
            proto_lambda = AverageMeter('P-Lambda', ':.4f')
            proto_applied = AverageMeter('P-Applied', ':.4f')
            proto_bank = AverageMeter('P-Bank', ':.1f')
            proto_num = AverageMeter('P-NumProto', ':.1f')
            proto_empty = AverageMeter('P-Empty', ':.1f')
            proto_density = AverageMeter('P-Density', ':.4f')
            proto_compact = AverageMeter('P-Compact', ':.4f')
            proto_coherence = AverageMeter('P-Coherence', ':.4f')
            proto_agree = AverageMeter('P-Agree', ':.4f')
            progress_meters.extend([
                retrieval_lambda,
                retrieval_lambda_image,
                retrieval_lambda_text,
                retrieval_applied,
                retrieval_bank,
                donor_agreement_image,
                donor_agreement_text,
                proto_conf,
                proto_lambda,
                proto_applied,
                proto_bank,
                proto_num,
                proto_empty,
                proto_density,
                proto_compact,
                proto_coherence,
                proto_agree,
            ])
        else:
            retrieval_lambda = retrieval_lambda_image = retrieval_lambda_text = None
            retrieval_applied = retrieval_bank = None
            donor_agreement_image = donor_agreement_text = None
            proto_conf = proto_lambda = proto_applied = proto_bank = None
            proto_num = proto_empty = None
            proto_density = proto_compact = proto_coherence = proto_agree = None

        progress = ProgressMeter(
            len(self.dataloaders["train"]),
            progress_meters,
            prefix="Epoch: [{}/{}]".format(self.current_epoch+1, self.epochs),
        )

        self.model.train()
        end = time.perf_counter()
        for it, batch in enumerate(self.dataloaders["train"]):
            self.current_iter += 1
            batch = move_to_device(batch, self.device)
            data_time.update(time.perf_counter() - end)

            self.optimizer.zero_grad()

            with autocast(device_type="cuda"):
                outputs = self.model(batch)
                cls_loss = self.criterion(outputs["logits"], batch["labels"])
                loss = cls_loss
                prototype_loss = outputs["logits"].float().new_zeros(())
                invariance_loss = outputs["logits"].float().new_zeros(())
                separation_loss = outputs["logits"].float().new_zeros(())
                counterfactual_loss = outputs["logits"].float().new_zeros(())
                weighted_prototype_loss = outputs["logits"].float().new_zeros(())
                weighted_separation_loss = outputs["logits"].float().new_zeros(())
                cf_label_loss = outputs["logits"].float().new_zeros(())
                cf_real_loss = outputs["logits"].float().new_zeros(())
                weighted_cf_loss = outputs["logits"].float().new_zeros(())
                weighted_cf_label_loss = outputs["logits"].float().new_zeros(())
                weighted_cf_real_loss = outputs["logits"].float().new_zeros(())

                if self.use_counterfactual_prototype_guidance and "prototype_loss" in outputs:
                    prototype_loss = outputs["prototype_loss"]
                    invariance_loss = outputs.get("invariance_loss", prototype_loss)
                    weighted_prototype_loss = (
                        self._prototype_warmup_factor()
                        * self.prototype_loss_weight
                        * prototype_loss
                    )
                    loss = loss + weighted_prototype_loss
                elif self.use_causal_shared_specific and "invariance_loss" in outputs:
                    invariance_loss = outputs["invariance_loss"]
                    loss = loss + self.invariance_loss_weight * invariance_loss

                if (
                    (self.use_counterfactual_prototype_guidance or self.use_causal_shared_specific)
                    and "separation_loss" in outputs
                ):
                    separation_loss = outputs["separation_loss"]
                    weighted_separation_loss = self.separation_loss_weight * separation_loss
                    loss = loss + weighted_separation_loss

                complete_cf_loss, complete_cf_label_loss = self._compute_complete_cf_losses(outputs)
                if complete_cf_loss is not None:
                    counterfactual_loss = complete_cf_loss
                    cf_label_loss = complete_cf_label_loss
                    weighted_cf_loss = self.cf_loss_weight * counterfactual_loss
                    weighted_cf_label_loss = self.cf_label_loss_weight * cf_label_loss
                    loss = loss + weighted_cf_loss + weighted_cf_label_loss
                else:
                    computed_cf_loss = self._compute_counterfactual_prototype_consistency_loss(outputs)
                    if computed_cf_loss is not None:
                        counterfactual_loss = computed_cf_loss
                        weighted_cf_loss = self.cf_loss_weight * counterfactual_loss
                        loss = loss + weighted_cf_loss

                cf_real_loss, weighted_cf_real_loss = self._weighted_real_missing_cf_loss(
                    outputs,
                    batch,
                )
                loss = loss + weighted_cf_real_loss

                if (
                    self.ret_feat_loss_weight > 0
                    and ("cf_features" in outputs or "ret_features" in outputs)
                    and "main_features" in outputs
                ):
                    aux_features = outputs.get("cf_features", outputs.get("ret_features"))
                    feature_loss = F.mse_loss(
                        aux_features,
                        outputs["main_features"].detach(),
                        reduction="mean",
                    )
                    loss = loss + self.ret_feat_loss_weight * feature_loss

                self._audit_sensitivity_loss_gradients(
                    {
                        "prototype": (prototype_loss, weighted_prototype_loss),
                        "separation": (separation_loss, weighted_separation_loss),
                        "cf_kl": (counterfactual_loss, weighted_cf_loss),
                        "cf_label": (cf_label_loss, weighted_cf_label_loss),
                        "cf_real": (cf_real_loss, weighted_cf_real_loss),
                    }
                )

            losses.update(loss.item(), len(batch["labels"]))
            if cls_losses is not None:
                cls_losses.update(cls_loss.item(), len(batch["labels"]))
            if prototype_losses is not None:
                prototype_losses.update(prototype_loss.item(), len(batch["labels"]))
            if prototype_weighted_losses is not None:
                prototype_weighted_losses.update(weighted_prototype_loss.item(), len(batch["labels"]))
            if invariance_losses is not None:
                invariance_losses.update(invariance_loss.item(), len(batch["labels"]))
            if separation_losses is not None:
                separation_losses.update(separation_loss.item(), len(batch["labels"]))
            if separation_weighted_losses is not None:
                separation_weighted_losses.update(weighted_separation_loss.item(), len(batch["labels"]))
            if counterfactual_losses is not None:
                counterfactual_losses.update(counterfactual_loss.item(), len(batch["labels"]))
            if cf_kl_weighted_losses is not None:
                cf_kl_weighted_losses.update(weighted_cf_loss.item(), len(batch["labels"]))
            if cf_label_losses is not None:
                cf_label_losses.update(cf_label_loss.item(), len(batch["labels"]))
            if cf_label_weighted_losses is not None:
                cf_label_weighted_losses.update(weighted_cf_label_loss.item(), len(batch["labels"]))
            if cf_real_losses is not None:
                cf_real_losses.update(cf_real_loss.item(), len(batch["labels"]))
            if cf_real_weighted_losses is not None:
                cf_real_weighted_losses.update(weighted_cf_real_loss.item(), len(batch["labels"]))
            if retrieval_losses is not None:
                retrieval_losses.update(
                    (weighted_cf_loss + weighted_cf_label_loss + weighted_cf_real_loss).item(),
                    len(batch["labels"]),
                )
            retrieval_stats = outputs.get("counterfactual_stats", outputs.get("retrieval_stats", None))
            if retrieval_stats and retrieval_lambda is not None:
                retrieval_lambda.update(float(retrieval_stats.get("retrieval_lambda_mean", 0.0)), len(batch["labels"]))
                retrieval_lambda_image.update(
                    float(retrieval_stats.get("retrieval_lambda_image_missing_mean", 0.0)),
                    len(batch["labels"]),
                )
                retrieval_lambda_text.update(
                    float(retrieval_stats.get("retrieval_lambda_text_missing_mean", 0.0)),
                    len(batch["labels"]),
                )
                retrieval_applied.update(float(retrieval_stats.get("retrieval_applied_ratio", 0.0)), len(batch["labels"]))
                retrieval_bank.update(float(retrieval_stats.get("retrieval_bank_size", 0.0)), len(batch["labels"]))
                donor_agreement_image.update(
                    float(retrieval_stats.get("donor_agreement_image_missing_mean", 0.0)),
                    len(batch["labels"]),
                )
                donor_agreement_text.update(
                    float(retrieval_stats.get("donor_agreement_text_missing_mean", 0.0)),
                    len(batch["labels"]),
                )
                proto_conf.update(float(retrieval_stats.get("proto_conf_mean", 0.0)), len(batch["labels"]))
                proto_lambda.update(float(retrieval_stats.get("counterfactual_lambda", 0.0)), len(batch["labels"]))
                proto_applied.update(
                    float(retrieval_stats.get("counterfactual_applied_ratio", 0.0)),
                    len(batch["labels"]),
                )
                proto_bank.update(float(retrieval_stats.get("retrieval_bank_size", 0.0)), len(batch["labels"]))
                proto_num.update(float(retrieval_stats.get("num_valid_prototypes", 0.0)), len(batch["labels"]))
                proto_empty.update(float(retrieval_stats.get("num_empty_clusters", 0.0)), len(batch["labels"]))
                proto_density.update(float(retrieval_stats.get("prototype_density_conf", 0.0)), len(batch["labels"]))
                proto_compact.update(
                    float(retrieval_stats.get("prototype_compactness_conf", 0.0)),
                    len(batch["labels"]),
                )
                proto_coherence.update(
                    float(retrieval_stats.get("prototype_coherence_conf", 0.0)),
                    len(batch["labels"]),
                )
                proto_agree.update(
                    float(retrieval_stats.get("prototype_donor_agreement_conf", 0.0)),
                    len(batch["labels"]),
                )
            
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.lr_scheduler.step()
            self._update_ema_model()

            batch_time.update(time.perf_counter() - end)
            end = time.perf_counter()

            if (it+1) % self.cfg.train.PRINT_FREQ == 0:
                progress.display(it+1)

    @torch.no_grad()
    def evaluate(self, dataloader, split_name="Eval"):
        self.model.eval()
        logits = []
        cf_logits = []
        labels = []
        missing_types = []
        for it, batch in tqdm(enumerate(dataloader), desc=f"Evaluating", total=len(dataloader)):
            batch = move_to_device(batch, self.device)
            with autocast(device_type="cuda"):
                outputs = self.model(batch)
            logits.append(outputs["logits"].cpu())
            if "cf_logits" in outputs:
                cf_logits.append(outputs["cf_logits"].cpu())
            labels.append(batch["labels"].cpu())
            if "missing_types" in batch:
                missing_types.append(batch["missing_types"].cpu())
        logits = torch.vstack(logits)
        cf_logits = torch.vstack(cf_logits) if cf_logits else None
        if len(labels[0].shape) == 1:
            labels = torch.hstack(labels)
        else:
            # One-hot
            labels = torch.vstack(labels)
        if missing_types:
            missing_types = torch.hstack(missing_types)
        else:
            missing_types = None

        grouped_scores = self._evaluate_missing_groups(
            logits=logits,
            labels=labels,
            missing_types=missing_types,
            split_name=f"{split_name} main",
        )
        routed_scores = None
        if self._router_enabled() and cf_logits is not None and missing_types is not None:
            if split_name.lower().startswith("val"):
                _, routed_logits = self._calibrate_router(
                    logits=logits,
                    cf_logits=cf_logits,
                    labels=labels,
                    missing_types=missing_types,
                    split_name=split_name,
                )
            elif split_name.lower().startswith("test"):
                router_config = self._load_router_config()
                routed_logits = self._fuse_logits_with_router(
                    logits=logits,
                    cf_logits=cf_logits,
                    missing_types=missing_types,
                    router_config=router_config,
                )
            else:
                routed_logits = logits

            if routed_logits is not logits:
                routed_scores = self._evaluate_missing_groups(
                    logits=routed_logits,
                    labels=labels,
                    missing_types=missing_types,
                    split_name=f"{split_name} routed",
                )
                logger.info(
                    f"{split_name} main overall: {grouped_scores['overall']:.2f}; "
                    f"routed overall: {routed_scores['overall']:.2f}"
                )

        self.last_evaluation_scores = grouped_scores
        if routed_scores is not None:
            self.last_routed_evaluation_scores = routed_scores
            return routed_scores["overall"]
        return grouped_scores["overall"]

    def _evaluate_missing_groups(self, logits, labels, missing_types, split_name):
        overall_score = self.evaluator(logits, labels).item() * 100.
        grouped_scores = {"overall": overall_score}
        logger.info(f"{split_name} overall: {overall_score:.2f} (n={len(logits)})")

        if missing_types is None:
            logger.warning(
                f"{split_name} grouped evaluation skipped: batches do not contain missing_types."
            )
            return grouped_scores

        if len(missing_types) != len(logits):
            logger.warning(
                f"{split_name} grouped evaluation skipped: missing_types count "
                f"{len(missing_types)} does not match logits count {len(logits)}."
            )
            return grouped_scores

        group_codes = {
            "complete": 0,
            "text_missing": 1,
            "image_missing": 2,
        }
        for group_name, group_code in group_codes.items():
            group_mask = missing_types == group_code
            group_count = int(group_mask.sum().item())
            if group_count == 0:
                grouped_scores[group_name] = float("nan")
                logger.info(f"{split_name} {group_name}: nan (n=0)")
                continue

            group_score = self.evaluator(logits[group_mask], labels[group_mask]).item() * 100.
            grouped_scores[group_name] = group_score
            logger.info(f"{split_name} {group_name}: {group_score:.2f} (n={group_count})")

        return grouped_scores
    
    def save_checkpoint(self):
        best_model_path = os.path.join(self.cfg.OUTPUT_DIR, "checkpoints", "best_model.pt")
        torch.save(self.model.get_learned_weights(), best_model_path)
        retrieval_completion = self._retrieval_completion()
        if (
            self.save_bank_artifacts
            and retrieval_completion is not None
            and retrieval_completion.bank_size > 0
        ):
            bank_path = os.path.join(
                self.cfg.OUTPUT_DIR,
                "checkpoints",
                "prototype_bank.pt",
            )
            torch.save(retrieval_completion.export_bank_state(), bank_path)

            def file_sha256(path):
                digest = hashlib.sha256()
                with open(path, "rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
                return digest.hexdigest()

            config_path = os.path.join(self.cfg.OUTPUT_DIR, ".hydra", "config.yaml")
            manifest = {
                "format": "retrieval_completion.export_bank_state.v1",
                "checkpoint": os.path.abspath(best_model_path),
                "checkpoint_sha256": file_sha256(best_model_path),
                "config": os.path.abspath(config_path),
                "config_sha256": (
                    file_sha256(config_path) if os.path.isfile(config_path) else None
                ),
                "dataset": str(self.cfg.dataset.NAME).lower(),
                "num_classes": int(self.cfg.dataset.NUM_CLASSES),
                "multi_label": bool(self.cfg.dataset.MULTI_LABEL),
                "train_split_only": True,
                "train_scans": 1,
                "complete_training_samples": int(
                    retrieval_completion.bank_size
                ),
                "prototype_slots": int(
                    retrieval_completion.prototype_bank_size
                ),
                "valid_prototypes": int(
                    retrieval_completion.num_valid_prototypes
                ),
                "bank_file": os.path.abspath(bank_path),
                "bank_sha256": file_sha256(bank_path),
                "saved_epoch": int(self.current_epoch + 1),
            }
            with open(
                os.path.join(
                    self.cfg.OUTPUT_DIR,
                    "checkpoints",
                    "bank_manifest.json",
                ),
                "w",
            ) as handle:
                json.dump(manifest, handle, indent=2, sort_keys=True)
        if self.current_router_config is not None:
            router_path = os.path.join(self.cfg.OUTPUT_DIR, "checkpoints", "router_config.json")
            with open(router_path, "w") as handle:
                json.dump(self.current_router_config, handle, indent=2, sort_keys=True)
            logger.info(f"Router config saved at {router_path}")
        
        # Save a metadata file with information about the best model
        metadata_path = os.path.join(self.cfg.OUTPUT_DIR, "checkpoints", "best_model_info.txt")
        with open(metadata_path, 'w') as f:
            f.write(f"Epoch: {self.best_epoch+1}\n")
            f.write(f"Score: {self.best_score:.4f}\n")
            f.write(f"Saved at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        logger.info(f"Best model saved at {best_model_path} (epoch {self.best_epoch+1}, score {self.best_score:.2f})")
    
    def load_checkpoint(self):
        logger.info(f"Model loaded from {self.cfg.test.CHECKPOINT_PATH}")
        state_dict = torch.load(self.cfg.test.CHECKPOINT_PATH, map_location=self.device)
        self.model.load_learned_weights(state_dict)
        self._set_model_epoch(max(self.current_epoch, self.epochs))
        self._maybe_rebuild_retrieval_bank(reason="after checkpoint load", force_eval=True)


def move_to_device(batch, device):
    for k, v in batch.items():
        if hasattr(v, "to"):
            batch[k] = v.to(device)
    return batch
