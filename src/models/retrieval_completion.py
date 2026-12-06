import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger


class RetrievalCompletion(nn.Module):
    """No-parameter completion/guidance module for missing modalities.

    PROTOTYPE_MODE="local_topk" keeps the previous instance-retrieval behavior.
    PROTOTYPE_MODE="kmeans" builds paired cross-modal prototypes from complete samples.
    PROTOTYPE_MODE="label_kmeans" builds class-conditioned paired prototypes from
    complete training samples and uses labels or main-branch predictions only as
    prototype selectors.
    """

    TEXT_TO_IMAGE = "text_to_image"
    IMAGE_TO_TEXT = "image_to_text"

    def __init__(self, cfg):
        super().__init__()
        self.enabled = bool(cfg.get("ENABLED", False)) if cfg is not None else False
        self.mode = str(cfg.get("MODE", "direct")) if cfg is not None else "direct"
        self.prototype_mode = str(cfg.get("PROTOTYPE_MODE", "local_topk")) if cfg is not None else "local_topk"
        self.num_prototypes = int(cfg.get("NUM_PROTOTYPES", 128)) if cfg is not None else 128
        self.num_prototypes_per_class = (
            int(cfg.get("NUM_PROTOTYPES_PER_CLASS", 16)) if cfg is not None else 16
        )
        self.kmeans_max_iter = int(cfg.get("KMEANS_MAX_ITER", 20)) if cfg is not None else 20
        self.kmeans_tol = float(cfg.get("KMEANS_TOL", 1e-4)) if cfg is not None else 1e-4
        self.kmeans_init = str(cfg.get("KMEANS_INIT", "kmeans++")) if cfg is not None else "kmeans++"
        self.kmeans_rebuild_each_epoch = (
            bool(cfg.get("KMEANS_REBUILD_EACH_EPOCH", True)) if cfg is not None else True
        )
        self.kmeans_min_cluster_size = int(cfg.get("KMEANS_MIN_CLUSTER_SIZE", 2)) if cfg is not None else 2
        self.kmeans_empty_action = str(cfg.get("KMEANS_EMPTY_ACTION", "reinit")) if cfg is not None else "reinit"

        self.top_k = int(cfg.get("TOP_K", 5)) if cfg is not None else 5
        self.temperature = float(cfg.get("TEMPERATURE", 0.07)) if cfg is not None else 0.07
        self.lambda_max = float(cfg.get("LAMBDA_MAX", 0.5)) if cfg is not None else 0.5
        self.lambda_max_text = self._optional_float(cfg.get("LAMBDA_MAX_TEXT", None)) if cfg is not None else None
        self.lambda_max_image = self._optional_float(cfg.get("LAMBDA_MAX_IMAGE", None)) if cfg is not None else None
        self.proto_conf_threshold = float(cfg.get("PROTO_CONF_THRESHOLD", 0.5)) if cfg is not None else 0.5
        self.sim_low = float(cfg.get("SIM_LOW", 0.2)) if cfg is not None else 0.2
        self.sim_high = float(cfg.get("SIM_HIGH", 0.6)) if cfg is not None else 0.6
        self.bank_ref_size = int(cfg.get("BANK_REF_SIZE", 3000)) if cfg is not None else 3000
        self.dropout = float(cfg.get("DROPOUT", 0.2)) if cfg is not None else 0.2
        self.prototype_dropout = float(cfg.get("PROTOTYPE_DROPOUT", 0.0)) if cfg is not None else 0.0
        self.warmup_epochs = int(cfg.get("WARMUP_EPOCHS", 1)) if cfg is not None else 1
        self.ramp_epochs = int(cfg.get("RAMP_EPOCHS", 2)) if cfg is not None else 2
        self.use_in_eval = bool(cfg.get("USE_IN_EVAL", False)) if cfg is not None else False
        self.rebuild_bank_each_epoch = bool(cfg.get("REBUILD_BANK_EACH_EPOCH", True)) if cfg is not None else True
        self.return_retrieval_trace = (
            bool(cfg.get("RETURN_RETRIEVAL_TRACE", False)) if cfg is not None else False
        )
        self.enable_text_completion = bool(cfg.get("ENABLE_TEXT_COMPLETION", True)) if cfg is not None else True
        self.enable_image_completion = bool(cfg.get("ENABLE_IMAGE_COMPLETION", True)) if cfg is not None else True
        self.adaptive_sim_threshold = bool(cfg.get("ADAPTIVE_SIM_THRESHOLD", True)) if cfg is not None else True
        self.adaptive_sigma_low = float(cfg.get("ADAPTIVE_SIGMA_LOW", 0.0)) if cfg is not None else 0.0
        self.adaptive_sigma_high = float(cfg.get("ADAPTIVE_SIGMA_HIGH", 2.0)) if cfg is not None else 2.0
        self.adaptive_min_std = float(cfg.get("ADAPTIVE_MIN_STD", 1e-4)) if cfg is not None else 1e-4
        self.use_donor_agreement = bool(cfg.get("USE_DONOR_AGREEMENT", True)) if cfg is not None else True
        self.donor_agreement_min = float(cfg.get("DONOR_AGREEMENT_MIN", 0.0)) if cfg is not None else 0.0
        self.donor_agreement_max = float(cfg.get("DONOR_AGREEMENT_MAX", 0.5)) if cfg is not None else 0.5

        self.use_cluster_density_conf = (
            bool(cfg.get("USE_CLUSTER_DENSITY_CONF", True)) if cfg is not None else True
        )
        self.use_cluster_compactness_conf = (
            bool(cfg.get("USE_CLUSTER_COMPACTNESS_CONF", True)) if cfg is not None else True
        )
        self.use_cross_modal_coherence_conf = (
            bool(cfg.get("USE_CROSS_MODAL_COHERENCE_CONF", True)) if cfg is not None else True
        )
        self.cluster_density_ref = int(cfg.get("CLUSTER_DENSITY_REF", 10)) if cfg is not None else 10
        self.cluster_compactness_temp = (
            float(cfg.get("CLUSTER_COMPACTNESS_TEMP", 0.5)) if cfg is not None else 0.5
        )
        self.cross_modal_coherence_low = (
            float(cfg.get("CROSS_MODAL_COHERENCE_LOW", 0.0)) if cfg is not None else 0.0
        )
        self.cross_modal_coherence_high = (
            float(cfg.get("CROSS_MODAL_COHERENCE_HIGH", 0.5)) if cfg is not None else 0.5
        )
        self.cf_kl_loss_weight = float(cfg.get("CF_KL_LOSS_WEIGHT", 0.05)) if cfg is not None else 0.05
        self.cf_label_loss_weight = float(cfg.get("CF_LABEL_LOSS_WEIGHT", 0.05)) if cfg is not None else 0.05
        self.cf_real_missing_kl_weight = (
            float(cfg.get("CF_REAL_MISSING_KL_WEIGHT", 0.0)) if cfg is not None else 0.0
        )
        self.use_full_view_teacher = bool(cfg.get("USE_FULL_VIEW_TEACHER", True)) if cfg is not None else True
        self.use_ema_teacher = bool(cfg.get("USE_EMA_TEACHER", True)) if cfg is not None else True
        self.ema_decay = float(cfg.get("EMA_DECAY", 0.999)) if cfg is not None else 0.999
        self.enable_validation_router = (
            bool(cfg.get("ENABLE_VALIDATION_ROUTER", True)) if cfg is not None else True
        )
        self.router_rho_grid = list(cfg.get("ROUTER_RHO_GRID", [0.0, 0.05, 0.1, 0.2, 0.3, 0.5])) if cfg is not None else [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
        self.router_select_by_missing_type = (
            bool(cfg.get("ROUTER_SELECT_BY_MISSING_TYPE", True)) if cfg is not None else True
        )
        self.router_min_improvement = (
            float(cfg.get("ROUTER_MIN_IMPROVEMENT", 0.0)) if cfg is not None else 0.0
        )

        self.register_buffer("image_bank_raw", torch.empty(0), persistent=False)
        self.register_buffer("text_bank_raw", torch.empty(0), persistent=False)
        self.register_buffer("image_bank_norm", torch.empty(0), persistent=False)
        self.register_buffer("text_bank_norm", torch.empty(0), persistent=False)

        self.register_buffer("prototype_image_raw", torch.empty(0), persistent=False)
        self.register_buffer("prototype_text_raw", torch.empty(0), persistent=False)
        self.register_buffer("prototype_image_norm", torch.empty(0), persistent=False)
        self.register_buffer("prototype_text_norm", torch.empty(0), persistent=False)
        self.register_buffer("prototype_joint_norm", torch.empty(0), persistent=False)
        self.register_buffer("prototype_size", torch.empty(0), persistent=False)
        self.register_buffer("prototype_image_radius", torch.empty(0), persistent=False)
        self.register_buffer("prototype_text_radius", torch.empty(0), persistent=False)
        self.register_buffer("prototype_joint_radius", torch.empty(0), persistent=False)
        self.register_buffer("prototype_cross_modal_coherence", torch.empty(0), persistent=False)
        self.register_buffer("prototype_valid_mask", torch.empty(0, dtype=torch.bool), persistent=False)
        self.register_buffer("prototype_label", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("image_missing_placeholder_raw", torch.empty(0), persistent=False)
        self.register_buffer("text_missing_placeholder_raw", torch.empty(0), persistent=False)

        self.retrieval_sim_stats = {}
        self._source_bank_size = 0
        self.num_empty_clusters = 0
        self.prototype_coherence_available = False
        self._warned_empty_bank = False
        self._warned_empty_prototype_bank = False

        if self.mode not in {"direct", "train_aux"}:
            raise ValueError(f"retrieval_completion.MODE must be 'direct' or 'train_aux', got {self.mode!r}.")
        if self.prototype_mode not in {"local_topk", "kmeans", "label_kmeans"}:
            raise ValueError(
                "retrieval_completion.PROTOTYPE_MODE must be 'local_topk', 'kmeans', or 'label_kmeans', "
                f"got {self.prototype_mode!r}."
            )
        if self.kmeans_init not in {"random", "kmeans++"}:
            raise ValueError(f"KMEANS_INIT must be 'random' or 'kmeans++', got {self.kmeans_init!r}.")
        if self.kmeans_empty_action not in {"reinit", "drop"}:
            raise ValueError(
                f"KMEANS_EMPTY_ACTION must be 'reinit' or 'drop', got {self.kmeans_empty_action!r}."
            )

    @staticmethod
    def _optional_float(value):
        if value is None:
            return None
        return float(value)

    @property
    def bank_size(self):
        banks = (
            self.image_bank_raw,
            self.text_bank_raw,
            self.image_bank_norm,
            self.text_bank_norm,
        )
        if all(bank.dim() == 2 for bank in banks):
            live_size = min(bank.shape[0] for bank in banks)
            if live_size > 0:
                return live_size
        if self.num_valid_prototypes > 0:
            return int(self._source_bank_size)
        return 0

    @property
    def num_valid_prototypes(self):
        if self.prototype_valid_mask.numel() == 0:
            return 0
        return int(self.prototype_valid_mask.sum().item())

    @property
    def prototype_bank_size(self):
        if self.prototype_valid_mask.numel() == 0:
            return 0
        return int(self.prototype_valid_mask.numel())

    def should_rebuild_each_epoch(self):
        if self.prototype_mode in {"kmeans", "label_kmeans"}:
            return self.kmeans_rebuild_each_epoch
        return self.rebuild_bank_each_epoch

    def clear_bank(self):
        device = self.image_bank_raw.device
        self.image_bank_raw = torch.empty(0, device=device)
        self.text_bank_raw = torch.empty(0, device=device)
        self.image_bank_norm = torch.empty(0, device=device)
        self.text_bank_norm = torch.empty(0, device=device)
        self.image_missing_placeholder_raw = torch.empty(0, device=device)
        self.text_missing_placeholder_raw = torch.empty(0, device=device)
        self._clear_prototype_bank(device=device)
        self.retrieval_sim_stats = {}
        self._source_bank_size = 0

    def export_bank_state(self):
        """Return a portable CPU snapshot of the active retrieval bank."""
        tensor_names = (
            "image_bank_raw",
            "text_bank_raw",
            "image_bank_norm",
            "text_bank_norm",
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
        return {
            "format_version": 1,
            "prototype_mode": self.prototype_mode,
            "source_bank_size": int(self._source_bank_size),
            "num_empty_clusters": int(self.num_empty_clusters),
            "prototype_coherence_available": bool(
                self.prototype_coherence_available
            ),
            "retrieval_sim_stats": self.retrieval_sim_stats,
            "tensors": {
                name: getattr(self, name).detach().cpu()
                for name in tensor_names
            },
        }

    def load_bank_state(self, payload, device=None):
        """Install a bank exported by :meth:`export_bank_state`."""
        if int(payload.get("format_version", -1)) != 1:
            raise ValueError("Unsupported prototype-bank artifact format.")
        if str(payload.get("prototype_mode")) != self.prototype_mode:
            raise ValueError(
                "Prototype mode mismatch while loading bank: "
                f"{payload.get('prototype_mode')} != {self.prototype_mode}"
            )
        tensors = payload.get("tensors", {})
        required = (
            "prototype_image_raw",
            "prototype_text_raw",
            "prototype_valid_mask",
            "prototype_label",
            "image_missing_placeholder_raw",
            "text_missing_placeholder_raw",
        )
        missing = [name for name in required if name not in tensors]
        if missing:
            raise ValueError(f"Prototype-bank artifact is missing tensors: {missing}")
        if device is None:
            device = self.prototype_valid_mask.device
        for name, value in tensors.items():
            if not hasattr(self, name):
                raise ValueError(f"Unknown prototype-bank tensor: {name}")
            setattr(self, name, value.detach().to(device))
        self._source_bank_size = int(payload.get("source_bank_size", 0))
        self.num_empty_clusters = int(payload.get("num_empty_clusters", 0))
        self.prototype_coherence_available = bool(
            payload.get("prototype_coherence_available", False)
        )
        self.retrieval_sim_stats = dict(payload.get("retrieval_sim_stats", {}))
        return self.bank_size

    def _clear_prototype_bank(self, device=None):
        if device is None:
            device = self.prototype_valid_mask.device
        self.prototype_image_raw = torch.empty(0, device=device)
        self.prototype_text_raw = torch.empty(0, device=device)
        self.prototype_image_norm = torch.empty(0, device=device)
        self.prototype_text_norm = torch.empty(0, device=device)
        self.prototype_joint_norm = torch.empty(0, device=device)
        self.prototype_size = torch.empty(0, device=device)
        self.prototype_image_radius = torch.empty(0, device=device)
        self.prototype_text_radius = torch.empty(0, device=device)
        self.prototype_joint_radius = torch.empty(0, device=device)
        self.prototype_cross_modal_coherence = torch.empty(0, device=device)
        self.prototype_valid_mask = torch.empty(0, dtype=torch.bool, device=device)
        self.prototype_label = torch.empty(0, dtype=torch.long, device=device)
        self.num_empty_clusters = 0
        self.prototype_coherence_available = False

    def set_bank(
        self,
        image_bank_raw,
        text_bank_raw,
        labels=None,
        num_classes=None,
        multi_label=False,
        image_missing_placeholder_raw=None,
        text_missing_placeholder_raw=None,
        device=None,
    ):
        if image_bank_raw.numel() == 0 or text_bank_raw.numel() == 0:
            self.clear_bank()
            return 0

        image_bank_raw = image_bank_raw.detach().float()
        text_bank_raw = text_bank_raw.detach().float()
        if device is not None:
            image_bank_raw = image_bank_raw.to(device)
            text_bank_raw = text_bank_raw.to(device)

        self.image_bank_raw = image_bank_raw
        self.text_bank_raw = text_bank_raw
        self.image_bank_norm = F.normalize(image_bank_raw, dim=-1)
        self.text_bank_norm = F.normalize(text_bank_raw, dim=-1)
        self._source_bank_size = int(image_bank_raw.shape[0])
        self.image_missing_placeholder_raw = self._prepare_placeholder(
            image_missing_placeholder_raw,
            image_bank_raw,
        )
        self.text_missing_placeholder_raw = self._prepare_placeholder(
            text_missing_placeholder_raw,
            text_bank_raw,
        )
        self.retrieval_sim_stats = {}
        self._warned_empty_bank = False
        self._warned_empty_prototype_bank = False

        if self.prototype_mode == "kmeans":
            self._build_kmeans_prototype_bank()
        elif self.prototype_mode == "label_kmeans":
            if labels is None or num_classes is None:
                logger.warning(
                    "label_kmeans prototype bank requires labels and num_classes; clearing prototype bank."
                )
                self._clear_prototype_bank(device=image_bank_raw.device)
            else:
                labels = labels.detach()
                if device is not None:
                    labels = labels.to(device)
                self._build_label_kmeans_prototype_bank(
                    labels=labels,
                    num_classes=int(num_classes),
                    multi_label=bool(multi_label),
                )
        else:
            self._clear_prototype_bank(device=image_bank_raw.device)

        return self.bank_size

    @staticmethod
    def _prepare_placeholder(placeholder_raw, fallback_bank_raw):
        if placeholder_raw is None or placeholder_raw.numel() == 0:
            return fallback_bank_raw.detach().float().mean(dim=0)
        if placeholder_raw.dim() == 1:
            return placeholder_raw.detach().float()
        return placeholder_raw.detach().float().mean(dim=0)

    def warmup_factor(self, epoch):
        epoch = int(epoch)
        if epoch < self.warmup_epochs:
            return 0.0
        return min(1.0, (epoch - self.warmup_epochs + 1) / max(1, self.ramp_epochs))

    @torch.no_grad()
    def _init_kmeans_centers(self, features, k):
        n = features.shape[0]
        if self.kmeans_init == "random" or n == 1:
            index = torch.randperm(n, device=features.device)[:k]
            return features[index].clone()

        first = torch.randint(0, n, (1,), device=features.device)
        centers = [features[first.item()]]
        closest_distance = (1.0 - (features @ centers[0].unsqueeze(1)).squeeze(1)).clamp_min(0.0)
        for _ in range(1, k):
            prob = closest_distance.clamp_min(1e-8)
            if float(prob.sum().item()) <= 0:
                next_index = torch.randint(0, n, (1,), device=features.device)
            else:
                next_index = torch.multinomial(prob / prob.sum(), 1)
            next_center = features[next_index.item()]
            centers.append(next_center)
            next_distance = (1.0 - (features @ next_center.unsqueeze(1)).squeeze(1)).clamp_min(0.0)
            closest_distance = torch.minimum(closest_distance, next_distance)
        return torch.stack(centers, dim=0)

    @torch.no_grad()
    def _run_cosine_kmeans(self, joint_features, k_override=None):
        n = joint_features.shape[0]
        requested_k = self.num_prototypes if k_override is None else int(k_override)
        k = min(max(1, requested_k), n)
        centers = F.normalize(self._init_kmeans_centers(joint_features, k), dim=-1)
        valid_mask = torch.ones(k, dtype=torch.bool, device=joint_features.device)

        for _ in range(max(1, self.kmeans_max_iter)):
            old_centers = centers
            sim = joint_features @ centers.T
            assignments = sim.argmax(dim=-1)
            new_centers = centers.clone()
            iter_valid = torch.ones(k, dtype=torch.bool, device=joint_features.device)
            for cluster_idx in range(k):
                cluster_mask = assignments == cluster_idx
                if not bool(cluster_mask.any().item()):
                    if self.kmeans_empty_action == "reinit":
                        sample_idx = torch.randint(0, n, (1,), device=joint_features.device)
                        new_centers[cluster_idx] = joint_features[sample_idx.item()]
                    else:
                        iter_valid[cluster_idx] = False
                    continue
                new_centers[cluster_idx] = F.normalize(
                    joint_features[cluster_mask].mean(dim=0),
                    dim=0,
                    eps=1e-8,
                )

            centers = F.normalize(new_centers, dim=-1, eps=1e-8)
            valid_mask &= iter_valid
            movement = (1.0 - (old_centers * centers).sum(dim=-1)).abs().mean()
            if float(movement.item()) < self.kmeans_tol:
                break

        sim = joint_features @ centers.T
        assignments = sim.argmax(dim=-1)
        sizes = torch.bincount(assignments, minlength=k).to(device=joint_features.device)
        valid_mask &= sizes >= max(1, self.kmeans_min_cluster_size)
        return assignments, centers, valid_mask, sizes

    @torch.no_grad()
    def _build_kmeans_prototype_bank(self):
        if self.bank_size <= 0:
            self._clear_prototype_bank(device=self.image_bank_raw.device)
            return 0

        image_norm = self.image_bank_norm.float()
        text_norm = self.text_bank_norm.float()
        joint_features = F.normalize(torch.cat([image_norm, text_norm], dim=-1), dim=-1, eps=1e-8)

        assignments, _, valid_mask, sizes = self._run_cosine_kmeans(joint_features)
        k = sizes.numel()
        device = image_norm.device
        image_dim = self.image_bank_raw.shape[-1]
        text_dim = self.text_bank_raw.shape[-1]

        prototype_image_raw = torch.zeros(k, image_dim, device=device)
        prototype_text_raw = torch.zeros(k, text_dim, device=device)
        prototype_image_radius = torch.zeros(k, device=device)
        prototype_text_radius = torch.zeros(k, device=device)
        prototype_joint_radius = torch.zeros(k, device=device)

        for cluster_idx in range(k):
            cluster_mask = assignments == cluster_idx
            if not bool(cluster_mask.any().item()):
                continue

            prototype_image_raw[cluster_idx] = self.image_bank_raw[cluster_mask].mean(dim=0)
            prototype_text_raw[cluster_idx] = self.text_bank_raw[cluster_mask].mean(dim=0)

        prototype_image_norm = F.normalize(prototype_image_raw, dim=-1, eps=1e-8)
        prototype_text_norm = F.normalize(prototype_text_raw, dim=-1, eps=1e-8)
        prototype_joint_norm = F.normalize(
            torch.cat([prototype_image_norm, prototype_text_norm], dim=-1),
            dim=-1,
            eps=1e-8,
        )

        for cluster_idx in range(k):
            cluster_mask = assignments == cluster_idx
            if not bool(cluster_mask.any().item()):
                continue
            prototype_image_radius[cluster_idx] = (
                1.0 - (image_norm[cluster_mask] * prototype_image_norm[cluster_idx]).sum(dim=-1)
            ).mean()
            prototype_text_radius[cluster_idx] = (
                1.0 - (text_norm[cluster_mask] * prototype_text_norm[cluster_idx]).sum(dim=-1)
            ).mean()
            prototype_joint_radius[cluster_idx] = (
                1.0 - (joint_features[cluster_mask] * prototype_joint_norm[cluster_idx]).sum(dim=-1)
            ).mean()

        if image_dim == text_dim:
            prototype_cross_modal_coherence = (prototype_image_norm * prototype_text_norm).sum(dim=-1)
            self.prototype_coherence_available = True
        else:
            prototype_cross_modal_coherence = torch.ones(k, device=device)
            self.prototype_coherence_available = False

        self.prototype_image_raw = prototype_image_raw
        self.prototype_text_raw = prototype_text_raw
        self.prototype_image_norm = prototype_image_norm
        self.prototype_text_norm = prototype_text_norm
        self.prototype_joint_norm = prototype_joint_norm
        self.prototype_size = sizes.float()
        self.prototype_image_radius = prototype_image_radius
        self.prototype_text_radius = prototype_text_radius
        self.prototype_joint_radius = prototype_joint_radius
        self.prototype_cross_modal_coherence = prototype_cross_modal_coherence
        self.prototype_valid_mask = valid_mask
        self.num_empty_clusters = int((sizes < max(1, self.kmeans_min_cluster_size)).sum().item())

        logger.info(
            "KMeans prototype bank built: "
            f"complete_samples={self.bank_size} requested={self.num_prototypes} actual={k} "
            f"valid={self.num_valid_prototypes} empty_or_small={self.num_empty_clusters} "
            f"mean_cluster_size={self._mean_valid_cluster_size():.4f} "
            f"image_radius={self._mean_valid(self.prototype_image_radius):.6f} "
            f"text_radius={self._mean_valid(self.prototype_text_radius):.6f} "
            f"joint_radius={self._mean_valid(self.prototype_joint_radius):.6f} "
            f"coherence={self._mean_valid(self.prototype_cross_modal_coherence):.6f}"
        )
        return self.num_valid_prototypes

    @torch.no_grad()
    def _build_label_kmeans_prototype_bank(self, labels, num_classes, multi_label=False):
        if self.bank_size <= 0:
            self._clear_prototype_bank(device=self.image_bank_raw.device)
            return 0

        device = self.image_bank_raw.device
        labels = labels.to(device)
        image_norm = self.image_bank_norm.float()
        text_norm = self.text_bank_norm.float()
        joint_features = F.normalize(torch.cat([image_norm, text_norm], dim=-1), dim=-1, eps=1e-8)

        image_prototypes = []
        text_prototypes = []
        image_radii = []
        text_radii = []
        joint_radii = []
        prototype_sizes = []
        prototype_labels = []
        valid_masks = []
        class_counts = []
        empty_or_small = 0

        image_dim = self.image_bank_raw.shape[-1]
        text_dim = self.text_bank_raw.shape[-1]

        for class_idx in range(int(num_classes)):
            if multi_label:
                if labels.dim() != 2 or class_idx >= labels.shape[1]:
                    continue
                class_mask = labels[:, class_idx] > 0
            else:
                class_mask = labels.long().view(-1) == class_idx

            sample_count = int(class_mask.sum().item())
            if sample_count <= 0:
                continue

            class_joint = joint_features[class_mask]
            assignments, _, valid_mask, sizes = self._run_cosine_kmeans(
                class_joint,
                k_override=min(self.num_prototypes_per_class, sample_count),
            )
            k = sizes.numel()
            class_image_raw = self.image_bank_raw[class_mask]
            class_text_raw = self.text_bank_raw[class_mask]
            class_image_norm = image_norm[class_mask]
            class_text_norm = text_norm[class_mask]

            for cluster_idx in range(k):
                cluster_mask = assignments == cluster_idx
                if not bool(cluster_mask.any().item()):
                    empty_or_small += 1
                    continue

                proto_image_raw = class_image_raw[cluster_mask].mean(dim=0)
                proto_text_raw = class_text_raw[cluster_mask].mean(dim=0)
                proto_image_norm = F.normalize(proto_image_raw, dim=0, eps=1e-8)
                proto_text_norm = F.normalize(proto_text_raw, dim=0, eps=1e-8)
                proto_joint_norm = F.normalize(
                    torch.cat([proto_image_norm, proto_text_norm], dim=0),
                    dim=0,
                    eps=1e-8,
                )

                image_prototypes.append(proto_image_raw)
                text_prototypes.append(proto_text_raw)
                image_radii.append(
                    (1.0 - (class_image_norm[cluster_mask] * proto_image_norm).sum(dim=-1)).mean()
                )
                text_radii.append(
                    (1.0 - (class_text_norm[cluster_mask] * proto_text_norm).sum(dim=-1)).mean()
                )
                joint_radii.append(
                    (1.0 - (class_joint[cluster_mask] * proto_joint_norm).sum(dim=-1)).mean()
                )
                prototype_sizes.append(sizes[cluster_idx].float())
                prototype_labels.append(torch.tensor(class_idx, device=device, dtype=torch.long))
                valid_masks.append(valid_mask[cluster_idx])

            empty_or_small += int((sizes < max(1, self.kmeans_min_cluster_size)).sum().item())
            class_counts.append((class_idx, sample_count, int(valid_mask.sum().item()), k))

        if not image_prototypes:
            self._clear_prototype_bank(device=device)
            logger.warning("Label-conditioned prototype bank has no valid class prototypes.")
            return 0

        self.prototype_image_raw = torch.stack(image_prototypes, dim=0)
        self.prototype_text_raw = torch.stack(text_prototypes, dim=0)
        self.prototype_image_norm = F.normalize(self.prototype_image_raw, dim=-1, eps=1e-8)
        self.prototype_text_norm = F.normalize(self.prototype_text_raw, dim=-1, eps=1e-8)
        self.prototype_joint_norm = F.normalize(
            torch.cat([self.prototype_image_norm, self.prototype_text_norm], dim=-1),
            dim=-1,
            eps=1e-8,
        )
        self.prototype_size = torch.stack(prototype_sizes, dim=0)
        self.prototype_image_radius = torch.stack(image_radii, dim=0)
        self.prototype_text_radius = torch.stack(text_radii, dim=0)
        self.prototype_joint_radius = torch.stack(joint_radii, dim=0)
        if image_dim == text_dim:
            self.prototype_cross_modal_coherence = (
                self.prototype_image_norm * self.prototype_text_norm
            ).sum(dim=-1)
            self.prototype_coherence_available = True
        else:
            self.prototype_cross_modal_coherence = torch.ones(
                len(image_prototypes),
                device=device,
            )
            self.prototype_coherence_available = False
        self.prototype_valid_mask = torch.stack(valid_masks, dim=0).bool()
        self.prototype_label = torch.stack(prototype_labels, dim=0)
        self.num_empty_clusters = int(empty_or_small)

        preview = ", ".join(
            f"c{c}:n{n}/valid{v}/k{k}" for c, n, v, k in class_counts[:12]
        )
        if len(class_counts) > 12:
            preview += ", ..."
        logger.info(
            "Label-conditioned KMeans prototype bank built: "
            f"complete_samples={self.bank_size} classes_with_samples={len(class_counts)} "
            f"per_class={self.num_prototypes_per_class} total={self.prototype_bank_size} "
            f"valid={self.num_valid_prototypes} empty_or_small={self.num_empty_clusters} "
            f"class_counts=[{preview}]"
        )
        return self.num_valid_prototypes

    def _mean_valid(self, values):
        if values.numel() == 0 or self.prototype_valid_mask.numel() == 0:
            return 0.0
        valid_values = values[self.prototype_valid_mask]
        if valid_values.numel() == 0:
            return 0.0
        return float(valid_values.float().mean().detach().item())

    def _mean_valid_cluster_size(self):
        return self._mean_valid(self.prototype_size)

    def _valid_prototype_indices(self, device):
        if self.prototype_valid_mask.numel() == 0:
            return torch.empty(0, dtype=torch.long, device=device)
        return torch.nonzero(self.prototype_valid_mask.to(device=device), as_tuple=False).view(-1)

    def _weighted_mean_similarity(self, query_raw, bank_norm):
        bank_size = bank_norm.shape[0]
        if bank_size <= 0:
            return torch.zeros(query_raw.shape[0], device=query_raw.device, dtype=torch.float32)
        top_k = min(max(1, self.top_k), bank_size)
        temperature = max(self.temperature, 1e-6)
        query_norm = F.normalize(query_raw.float(), dim=-1)
        sim = query_norm @ bank_norm.T
        topk_sim, _ = sim.topk(k=top_k, dim=-1)
        weights = F.softmax(topk_sim / temperature, dim=-1)
        return (weights * topk_sim).sum(dim=-1)

    def _adaptive_search_bank(self, direction, device):
        if self.prototype_mode in {"kmeans", "label_kmeans"} and self.num_valid_prototypes > 0:
            valid_idx = self._valid_prototype_indices(device)
            if direction == self.TEXT_TO_IMAGE:
                return self.prototype_text_norm.to(device=device)[valid_idx]
            return self.prototype_image_norm.to(device=device)[valid_idx]
        if direction == self.TEXT_TO_IMAGE:
            return self.text_bank_norm.to(device=device)
        return self.image_bank_norm.to(device=device)

    @torch.no_grad()
    def compute_adaptive_stats(
        self,
        text_to_image_queries=None,
        image_to_text_queries=None,
        device=None,
        chunk_size=1024,
    ):
        self.retrieval_sim_stats = {}
        if not self.adaptive_sim_threshold or self.bank_size <= 0:
            return self.retrieval_sim_stats

        if device is None:
            device = self.image_bank_norm.device

        direction_specs = {
            self.TEXT_TO_IMAGE: (
                text_to_image_queries,
                self.enable_image_completion,
            ),
            self.IMAGE_TO_TEXT: (
                image_to_text_queries,
                self.enable_text_completion,
            ),
        }

        for direction, (queries, direction_enabled) in direction_specs.items():
            if not direction_enabled:
                logger.info(f"Adaptive prototype stats {direction}: completion direction disabled.")
                continue

            search_bank_norm = self._adaptive_search_bank(direction, device=device)
            if search_bank_norm.numel() == 0:
                logger.warning(
                    f"Adaptive prototype stats {direction}: empty search bank; "
                    f"falling back to fixed thresholds [{self.sim_low:.6f}, {self.sim_high:.6f}]."
                )
                continue

            if queries is None or queries.numel() == 0:
                logger.warning(
                    f"Adaptive prototype stats {direction}: no missing samples; "
                    f"falling back to fixed thresholds [{self.sim_low:.6f}, {self.sim_high:.6f}]."
                )
                continue

            mean_sim_chunks = []
            for query_chunk in queries.split(max(1, int(chunk_size))):
                query_chunk = query_chunk.to(device=device, dtype=torch.float32)
                mean_sim_chunks.append(
                    self._weighted_mean_similarity(query_chunk, search_bank_norm).cpu()
                )

            mean_sim = torch.cat(mean_sim_chunks)
            mu = float(mean_sim.mean().item())
            std = max(float(mean_sim.std(unbiased=False).item()), self.adaptive_min_std)
            low = mu + self.adaptive_sigma_low * std
            high = mu + self.adaptive_sigma_high * std
            if high <= low:
                logger.warning(
                    f"Adaptive prototype stats {direction}: high threshold <= low threshold; "
                    f"using high=low+ADAPTIVE_MIN_STD."
                )
                high = low + self.adaptive_min_std

            self.retrieval_sim_stats[direction] = {
                "mu": mu,
                "std": std,
                "low": low,
                "high": high,
                "count": int(mean_sim.numel()),
            }
            logger.info(
                f"Adaptive prototype stats {direction}: count={mean_sim.numel()} "
                f"mean={mu:.6f} std={std:.6f} low={low:.6f} high={high:.6f}"
            )

        return self.retrieval_sim_stats

    def _similarity_thresholds(self, direction):
        if self.adaptive_sim_threshold and direction in self.retrieval_sim_stats:
            stats = self.retrieval_sim_stats[direction]
            return stats["low"], stats["high"]
        return self.sim_low, self.sim_high

    def _prototype_static_stats(self):
        return {
            "num_valid_prototypes": float(self.num_valid_prototypes),
            "num_empty_clusters": float(self.num_empty_clusters),
            "mean_cluster_size": self._mean_valid_cluster_size(),
            "prototype_image_radius_mean": self._mean_valid(self.prototype_image_radius),
            "prototype_text_radius_mean": self._mean_valid(self.prototype_text_radius),
            "prototype_joint_radius_mean": self._mean_valid(self.prototype_joint_radius),
            "prototype_cross_modal_coherence_mean": self._mean_valid(self.prototype_cross_modal_coherence),
        }

    def _empty_stats(self, batch_size=None, device=None):
        retrieval_conf = None
        if batch_size is not None:
            retrieval_conf = torch.zeros(int(batch_size), device=device, dtype=torch.float32)
        stats = {
            "retrieval_bank_size": float(self.bank_size),
            "retrieval_lambda_mean": 0.0,
            "retrieval_lambda_image_missing_mean": 0.0,
            "retrieval_lambda_text_missing_mean": 0.0,
            "retrieval_applied_ratio": 0.0,
            "retrieval_conf_per_sample": retrieval_conf,
            "proto_conf_per_sample": retrieval_conf,
            "proto_conf_mean": 0.0,
            "counterfactual_lambda": 0.0,
            "counterfactual_lambda_image_missing_mean": 0.0,
            "counterfactual_lambda_text_missing_mean": 0.0,
            "counterfactual_applied_ratio": 0.0,
            "prototype_topk_sim": 0.0,
            "prototype_density_conf": 0.0,
            "prototype_compactness_conf": 0.0,
            "prototype_coherence_conf": 0.0,
            "prototype_donor_agreement_conf": 0.0,
            "donor_agreement_image_missing_mean": 0.0,
            "donor_agreement_text_missing_mean": 0.0,
            "image_raw_norm_mean": 0.0,
            "text_raw_norm_mean": 0.0,
            "retrieved_image_raw_norm_mean": 0.0,
            "retrieved_text_raw_norm_mean": 0.0,
        }
        stats.update(self._prototype_static_stats())
        return stats

    def _donor_agreement(self, donor_bank_norm, topk_idx):
        if not self.use_donor_agreement or topk_idx.shape[-1] <= 1:
            return torch.ones(topk_idx.shape[0], device=topk_idx.device)

        donor_feats = donor_bank_norm[topk_idx]
        pair_sim = donor_feats @ donor_feats.transpose(-1, -2)
        k = pair_sim.shape[-1]
        off_diag_mask = ~torch.eye(k, dtype=torch.bool, device=pair_sim.device)
        agreement = pair_sim[:, off_diag_mask].mean(dim=-1)
        denom = self.donor_agreement_max - self.donor_agreement_min + 1e-6
        return ((agreement - self.donor_agreement_min) / denom).clamp(0.0, 1.0)

    def _retrieve_local_topk(
        self,
        query_features,
        search_bank_norm,
        value_bank_raw,
        donor_bank_norm,
        direction,
        lambda_max,
        epoch,
        is_training,
    ):
        bank_size = search_bank_norm.shape[0]
        top_k = min(max(1, self.top_k), bank_size)
        temperature = max(self.temperature, 1e-6)

        query_norm = F.normalize(query_features.float(), dim=-1)
        sim = query_norm @ search_bank_norm.T
        topk_sim, topk_idx = sim.topk(k=top_k, dim=-1)
        weights = F.softmax(topk_sim / temperature, dim=-1)

        gathered = value_bank_raw[topk_idx]
        retrieved = (weights.unsqueeze(-1) * gathered).sum(dim=1)

        mean_sim = (weights * topk_sim).sum(dim=-1)
        low, high = self._similarity_thresholds(direction)
        sim_conf = ((mean_sim - low) / (high - low + 1e-6)).clamp(0.0, 1.0)
        donor_agreement_conf = self._donor_agreement(donor_bank_norm, topk_idx)
        sample_conf = sim_conf * donor_agreement_conf

        bank_conf = min(1.0, bank_size / max(1, self.bank_ref_size))
        lambda_i = lambda_max * bank_conf * sample_conf * self.warmup_factor(epoch)

        if is_training and self.dropout > 0:
            keep = torch.rand_like(lambda_i) > self.dropout
            lambda_i = lambda_i * keep.float()

        term_stats = {
            "topk_sim": mean_sim,
            "density_conf": torch.ones_like(sample_conf),
            "compactness_conf": torch.ones_like(sample_conf),
            "coherence_conf": torch.ones_like(sample_conf),
            "donor_agreement_conf": donor_agreement_conf,
        }
        return retrieved, lambda_i, sample_conf, term_stats

    def _retrieve_prototype(
        self,
        query_features,
        key_bank_norm,
        donor_bank_raw,
        donor_bank_norm,
        direction,
        missing_side,
        lambda_max,
        epoch,
        is_training,
    ):
        valid_idx = self._valid_prototype_indices(query_features.device)
        key_bank_norm = key_bank_norm.to(device=query_features.device)[valid_idx]
        donor_bank_raw = donor_bank_raw.to(device=query_features.device)
        donor_bank_norm = donor_bank_norm.to(device=query_features.device)
        num_valid = key_bank_norm.shape[0]
        top_k = min(max(1, self.top_k), num_valid)
        temperature = max(self.temperature, 1e-6)

        query_norm = F.normalize(query_features.float(), dim=-1)
        sim = query_norm @ key_bank_norm.T
        topk_sim, topk_local_idx = sim.topk(k=top_k, dim=-1)
        topk_idx = valid_idx[topk_local_idx]
        weights = F.softmax(topk_sim / temperature, dim=-1)

        gathered = donor_bank_raw[topk_idx]
        retrieved = (weights.unsqueeze(-1) * gathered).sum(dim=1)

        mean_sim = (weights * topk_sim).sum(dim=-1)
        low, high = self._similarity_thresholds(direction)
        sim_conf = ((mean_sim - low) / (high - low + 1e-6)).clamp(0.0, 1.0)

        if self.use_cluster_density_conf:
            density_values = (
                self.prototype_size.to(device=query_features.device)[topk_idx]
                / max(1, self.cluster_density_ref)
            ).clamp(0.0, 1.0)
            density_conf = (weights * density_values).sum(dim=-1)
        else:
            density_conf = torch.ones_like(sim_conf)

        if self.use_cluster_compactness_conf:
            if missing_side == "image":
                radius = self.prototype_image_radius.to(device=query_features.device)[topk_idx]
            else:
                radius = self.prototype_text_radius.to(device=query_features.device)[topk_idx]
            compact_values = torch.exp(-radius / max(self.cluster_compactness_temp, 1e-6))
            compactness_conf = (weights * compact_values).sum(dim=-1).clamp(0.0, 1.0)
        else:
            compactness_conf = torch.ones_like(sim_conf)

        if self.use_cross_modal_coherence_conf and self.prototype_coherence_available:
            coherence = self.prototype_cross_modal_coherence.to(device=query_features.device)[topk_idx]
            denom = self.cross_modal_coherence_high - self.cross_modal_coherence_low + 1e-6
            coherence_values = (
                (coherence - self.cross_modal_coherence_low) / denom
            ).clamp(0.0, 1.0)
            coherence_conf = (weights * coherence_values).sum(dim=-1)
        else:
            coherence_conf = torch.ones_like(sim_conf)

        donor_agreement_conf = self._donor_agreement(donor_bank_norm, topk_idx)
        sample_conf = (
            sim_conf
            * density_conf
            * compactness_conf
            * coherence_conf
            * donor_agreement_conf
        ).clamp(0.0, 1.0)

        bank_conf = min(1.0, num_valid / max(1, self.num_prototypes))
        lambda_i = lambda_max * bank_conf * sample_conf * self.warmup_factor(epoch)

        if is_training and self.dropout > 0:
            keep = torch.rand_like(lambda_i) > self.dropout
            lambda_i = lambda_i * keep.float()

        term_stats = {
            "topk_sim": mean_sim,
            "density_conf": density_conf,
            "compactness_conf": compactness_conf,
            "coherence_conf": coherence_conf,
            "donor_agreement_conf": donor_agreement_conf,
        }
        return retrieved, lambda_i, sample_conf, term_stats

    def _candidate_labels_for_sample(self, labels, query_logits, sample_idx, multi_label):
        if labels is not None:
            if labels.dim() == 1:
                return labels[sample_idx].long().view(1)
            positives = torch.nonzero(labels[sample_idx] > 0, as_tuple=False).view(-1)
            return positives.long()

        if query_logits is None:
            return torch.empty(0, dtype=torch.long, device=self.prototype_label.device)

        logits_i = query_logits[sample_idx]
        if multi_label:
            probs = torch.sigmoid(logits_i.float())
            if probs.numel() == 0 or float(probs.max().item()) < self.proto_conf_threshold:
                return torch.empty(0, dtype=torch.long, device=logits_i.device)
            top_m = min(max(1, self.top_k), probs.numel())
            _, idx = probs.topk(k=top_m, dim=-1)
            return idx.long()

        probs = F.softmax(logits_i.float(), dim=-1)
        confidence, class_idx = probs.max(dim=-1)
        if float(confidence.item()) < self.proto_conf_threshold:
            return torch.empty(0, dtype=torch.long, device=logits_i.device)
        return class_idx.long().view(1)

    def _label_candidate_mask(self, class_ids, device):
        if class_ids is None or class_ids.numel() == 0 or self.prototype_label.numel() == 0:
            return torch.zeros_like(self.prototype_valid_mask, dtype=torch.bool, device=device)
        labels = self.prototype_label.to(device=device)
        class_ids = class_ids.to(device=device).long().view(-1)
        label_match = (labels.unsqueeze(0) == class_ids.unsqueeze(1)).any(dim=0)
        return self.prototype_valid_mask.to(device=device) & label_match

    def _retrieve_label_prototype(
        self,
        query_features,
        labels,
        query_logits,
        direction,
        missing_side,
        lambda_max,
        is_training,
        multi_label=False,
    ):
        device = query_features.device
        if missing_side == "image":
            key_all = self.prototype_text_norm.to(device=device)
            donor_raw_all = self.prototype_image_raw.to(device=device)
            donor_dim = donor_raw_all.shape[-1] if donor_raw_all.numel() else query_features.shape[-1]
        else:
            key_all = self.prototype_image_norm.to(device=device)
            donor_raw_all = self.prototype_text_raw.to(device=device)
            donor_dim = donor_raw_all.shape[-1] if donor_raw_all.numel() else query_features.shape[-1]

        batch_size = query_features.shape[0]
        retrieved = query_features.new_zeros((batch_size, donor_dim))
        lambda_i = query_features.new_zeros(batch_size, dtype=torch.float32)
        sample_conf = query_features.new_zeros(batch_size, dtype=torch.float32)
        mean_sims = query_features.new_zeros(batch_size, dtype=torch.float32)
        trace_width = max(1, self.top_k)
        trace_indices = torch.full(
            (batch_size, trace_width), -1, dtype=torch.long, device=device
        )
        trace_classes = torch.full_like(trace_indices, -1)
        trace_similarities = query_features.new_full(
            (batch_size, trace_width), float("nan"), dtype=torch.float32
        )
        trace_weights = query_features.new_zeros(
            (batch_size, trace_width), dtype=torch.float32
        )
        trace_counts = torch.zeros(batch_size, dtype=torch.long, device=device)
        max_similarity_conf = torch.zeros_like(sample_conf)
        inverse_entropy_conf = torch.zeros_like(sample_conf)

        if key_all.numel() == 0 or donor_raw_all.numel() == 0:
            term_stats = {
                "topk_sim": mean_sims,
                "density_conf": torch.ones_like(sample_conf),
                "compactness_conf": torch.ones_like(sample_conf),
                "coherence_conf": torch.ones_like(sample_conf),
                "donor_agreement_conf": torch.ones_like(sample_conf),
                "selected_indices": trace_indices,
                "selected_classes": trace_classes,
                "selected_similarities": trace_similarities,
                "selected_weights": trace_weights,
                "selected_counts": trace_counts,
                "max_similarity_conf": max_similarity_conf,
                "inverse_entropy_conf": inverse_entropy_conf,
            }
            return retrieved, lambda_i, sample_conf, term_stats

        labels = labels.to(device) if labels is not None else None
        query_logits = query_logits.to(device) if query_logits is not None else None
        query_norm = F.normalize(query_features.float(), dim=-1, eps=1e-8)
        low, high = self._similarity_thresholds(direction)
        temperature = max(self.temperature, 1e-6)

        for sample_idx in range(batch_size):
            class_ids = self._candidate_labels_for_sample(
                labels=labels,
                query_logits=query_logits,
                sample_idx=sample_idx,
                multi_label=multi_label,
            )
            candidate_mask = self._label_candidate_mask(class_ids, device=device)
            candidate_idx = torch.nonzero(candidate_mask, as_tuple=False).view(-1)
            if candidate_idx.numel() == 0:
                continue

            keys = key_all[candidate_idx]
            top_k = min(max(1, self.top_k), keys.shape[0])
            sim = query_norm[sample_idx].unsqueeze(0) @ keys.T
            topk_sim, topk_local_idx = sim.topk(k=top_k, dim=-1)
            topk_sim = topk_sim.squeeze(0)
            topk_idx = candidate_idx[topk_local_idx.squeeze(0)]
            weights = F.softmax(topk_sim / temperature, dim=-1)

            retrieved[sample_idx] = (
                weights.unsqueeze(-1) * donor_raw_all[topk_idx].float()
            ).sum(dim=0).to(dtype=retrieved.dtype)
            mean_sim = (weights * topk_sim).sum()
            sim_conf = ((mean_sim - low) / (high - low + 1e-6)).clamp(0.0, 1.0)

            mean_sims[sample_idx] = mean_sim.detach()
            sample_conf[sample_idx] = sim_conf.detach()
            lambda_i[sample_idx] = lambda_max * sim_conf
            count = int(topk_idx.numel())
            trace_counts[sample_idx] = count
            trace_indices[sample_idx, :count] = topk_idx
            trace_classes[sample_idx, :count] = self.prototype_label.to(device)[
                topk_idx
            ]
            trace_similarities[sample_idx, :count] = topk_sim.detach().float()
            trace_weights[sample_idx, :count] = weights.detach().float()
            max_similarity = topk_sim.max()
            # The reliability ablation named "maximum selected similarity"
            # uses the selected raw cosine itself, bounded to the loss-weight
            # domain. It intentionally does not reuse Eq. (10)'s thresholds.
            max_similarity_conf[sample_idx] = max_similarity.clamp(0.0, 1.0)
            if count <= 1:
                inverse_entropy_conf[sample_idx] = 1.0
            else:
                entropy = -(weights * weights.clamp_min(1e-8).log()).sum()
                inverse_entropy_conf[sample_idx] = (
                    1.0
                    - entropy
                    / torch.log(torch.tensor(float(count), device=device))
                ).clamp(0.0, 1.0)

        if is_training and self.prototype_dropout > 0:
            keep = torch.rand_like(lambda_i) > self.prototype_dropout
            lambda_i = lambda_i * keep.float()

        term_stats = {
            "topk_sim": mean_sims,
            "density_conf": torch.ones_like(sample_conf),
            "compactness_conf": torch.ones_like(sample_conf),
            "coherence_conf": torch.ones_like(sample_conf),
            "donor_agreement_conf": torch.ones_like(sample_conf),
            "selected_indices": trace_indices,
            "selected_classes": trace_classes,
            "selected_similarities": trace_similarities,
            "selected_weights": trace_weights,
            "selected_counts": trace_counts,
            "max_similarity_conf": max_similarity_conf,
            "inverse_entropy_conf": inverse_entropy_conf,
        }
        return retrieved, lambda_i, sample_conf, term_stats

    @staticmethod
    def _direction_trace_to_batch(terms, direction_mask, batch_size, device):
        if not terms or "selected_indices" not in terms:
            return {}
        width = int(terms["selected_indices"].shape[1])
        trace = {
            "selected_prototype_indices": torch.full(
                (batch_size, width), -1, dtype=torch.long, device=device
            ),
            "selected_prototype_classes": torch.full(
                (batch_size, width), -1, dtype=torch.long, device=device
            ),
            "selected_raw_similarities": torch.full(
                (batch_size, width), float("nan"), dtype=torch.float32, device=device
            ),
            "selected_aggregation_weights": torch.zeros(
                (batch_size, width), dtype=torch.float32, device=device
            ),
            "selected_prototype_counts": torch.zeros(
                batch_size, dtype=torch.long, device=device
            ),
            "max_similarity_conf_per_sample": torch.zeros(
                batch_size, dtype=torch.float32, device=device
            ),
            "inverse_entropy_conf_per_sample": torch.zeros(
                batch_size, dtype=torch.float32, device=device
            ),
        }
        trace["selected_prototype_indices"][direction_mask] = terms[
            "selected_indices"
        ]
        trace["selected_prototype_classes"][direction_mask] = terms[
            "selected_classes"
        ]
        trace["selected_raw_similarities"][direction_mask] = terms[
            "selected_similarities"
        ]
        trace["selected_aggregation_weights"][direction_mask] = terms[
            "selected_weights"
        ]
        trace["selected_prototype_counts"][direction_mask] = terms[
            "selected_counts"
        ]
        trace["max_similarity_conf_per_sample"][direction_mask] = terms[
            "max_similarity_conf"
        ]
        trace["inverse_entropy_conf_per_sample"][direction_mask] = terms[
            "inverse_entropy_conf"
        ]
        return trace

    @staticmethod
    def _mean_tensor_or_zero(tensor):
        if tensor is None or tensor.numel() == 0:
            return 0.0
        return float(tensor.float().mean().detach().item())

    def _aggregate_stats(
        self,
        missing_types,
        retrieval_conf_per_sample,
        lambda_values,
        image_lambda,
        text_lambda,
        image_terms,
        text_terms,
        applied_count,
        image_features,
        text_features,
        retrieved_image_norm_mean,
        retrieved_text_norm_mean,
    ):
        if lambda_values:
            lambda_mean = float(torch.cat(lambda_values).mean().detach().item())
        else:
            lambda_mean = 0.0

        all_terms = {}
        for key in (
            "topk_sim",
            "density_conf",
            "compactness_conf",
            "coherence_conf",
            "donor_agreement_conf",
        ):
            values = []
            if image_terms and key in image_terms:
                values.append(image_terms[key])
            if text_terms and key in text_terms:
                values.append(text_terms[key])
            all_terms[key] = self._mean_tensor_or_zero(torch.cat(values) if values else None)

        image_donor = self._mean_tensor_or_zero(
            image_terms.get("donor_agreement_conf") if image_terms else None
        )
        text_donor = self._mean_tensor_or_zero(
            text_terms.get("donor_agreement_conf") if text_terms else None
        )

        stats = {
            "retrieval_bank_size": float(self.bank_size),
            "retrieval_lambda_mean": lambda_mean,
            "retrieval_lambda_image_missing_mean": self._mean_tensor_or_zero(image_lambda),
            "retrieval_lambda_text_missing_mean": self._mean_tensor_or_zero(text_lambda),
            "retrieval_applied_ratio": applied_count / max(1, int(missing_types.numel())),
            "retrieval_conf_per_sample": retrieval_conf_per_sample,
            "proto_conf_per_sample": retrieval_conf_per_sample,
            "proto_conf_mean": self._mean_tensor_or_zero(retrieval_conf_per_sample),
            "counterfactual_lambda": lambda_mean,
            "counterfactual_lambda_image_missing_mean": self._mean_tensor_or_zero(image_lambda),
            "counterfactual_lambda_text_missing_mean": self._mean_tensor_or_zero(text_lambda),
            "counterfactual_applied_ratio": applied_count / max(1, int(missing_types.numel())),
            "prototype_topk_sim": all_terms["topk_sim"],
            "prototype_density_conf": all_terms["density_conf"],
            "prototype_compactness_conf": all_terms["compactness_conf"],
            "prototype_coherence_conf": all_terms["coherence_conf"],
            "prototype_donor_agreement_conf": all_terms["donor_agreement_conf"],
            "donor_agreement_image_missing_mean": image_donor,
            "donor_agreement_text_missing_mean": text_donor,
            "image_raw_norm_mean": float(image_features.float().norm(dim=-1).mean().detach().item()),
            "text_raw_norm_mean": float(text_features.float().norm(dim=-1).mean().detach().item()),
            "retrieved_image_raw_norm_mean": retrieved_image_norm_mean,
            "retrieved_text_raw_norm_mean": retrieved_text_norm_mean,
        }
        stats.update(self._prototype_static_stats())
        return stats

    def forward(
        self,
        image_features,
        text_features,
        missing_types,
        is_training,
        epoch,
        labels=None,
        query_logits=None,
        multi_label=False,
        force=False,
    ):
        if not self.enabled:
            return image_features, text_features, {}

        if not force and not is_training and not self.use_in_eval:
            return image_features, text_features, self._empty_stats(
                batch_size=image_features.shape[0],
                device=image_features.device,
            )

        if missing_types is None:
            logger.warning("retrieval_completion is enabled, but batch has no missing_types; skipping retrieval.")
            return image_features, text_features, self._empty_stats(
                batch_size=image_features.shape[0],
                device=image_features.device,
            )

        if self.bank_size <= 0:
            if not self._warned_empty_bank:
                logger.warning("retrieval_completion has no complete-sample bank; skipping retrieval.")
                self._warned_empty_bank = True
            return image_features, text_features, self._empty_stats(
                batch_size=image_features.shape[0],
                device=image_features.device,
            )

        if self.prototype_mode in {"kmeans", "label_kmeans"} and self.num_valid_prototypes <= 0:
            if not self._warned_empty_prototype_bank:
                logger.warning("KMeans prototype bank has no valid prototypes; skipping prototype guidance.")
                self._warned_empty_prototype_bank = True
            return image_features, text_features, self._empty_stats(
                batch_size=image_features.shape[0],
                device=image_features.device,
            )

        missing_types = missing_types.to(image_features.device)
        image_missing = missing_types == 2
        text_missing = missing_types == 1
        new_image_features = image_features
        new_text_features = text_features
        lambda_values = []
        image_lambda = None
        text_lambda = None
        image_terms = None
        text_terms = None
        retrieved_image_norm_mean = 0.0
        retrieved_text_norm_mean = 0.0
        applied_count = 0
        retrieval_conf_per_sample = torch.zeros(
            missing_types.shape[0],
            device=image_features.device,
            dtype=torch.float32,
        )

        if self.enable_image_completion and image_missing.any():
            if self.prototype_mode == "label_kmeans":
                image_labels = labels[image_missing] if labels is not None else None
                image_logits = query_logits[image_missing] if query_logits is not None else None
                retrieved_image, lambda_image, conf_image, image_terms = self._retrieve_label_prototype(
                    query_features=text_features[image_missing],
                    labels=image_labels,
                    query_logits=image_logits,
                    direction=self.TEXT_TO_IMAGE,
                    missing_side="image",
                    lambda_max=self.lambda_max_image if self.lambda_max_image is not None else self.lambda_max,
                    is_training=is_training,
                    multi_label=multi_label,
                )
            elif self.prototype_mode == "kmeans":
                retrieved_image, lambda_image, conf_image, image_terms = self._retrieve_prototype(
                    query_features=text_features[image_missing],
                    key_bank_norm=self.prototype_text_norm,
                    donor_bank_raw=self.prototype_image_raw,
                    donor_bank_norm=self.prototype_image_norm,
                    direction=self.TEXT_TO_IMAGE,
                    missing_side="image",
                    lambda_max=self.lambda_max_image if self.lambda_max_image is not None else self.lambda_max,
                    epoch=epoch,
                    is_training=is_training,
                )
            else:
                retrieved_image, lambda_image, conf_image, image_terms = self._retrieve_local_topk(
                    query_features=text_features[image_missing],
                    search_bank_norm=self.text_bank_norm.to(device=text_features.device),
                    value_bank_raw=self.image_bank_raw.to(device=image_features.device),
                    donor_bank_norm=self.image_bank_norm.to(device=image_features.device),
                    direction=self.TEXT_TO_IMAGE,
                    lambda_max=self.lambda_max_image if self.lambda_max_image is not None else self.lambda_max,
                    epoch=epoch,
                    is_training=is_training,
                )
            retrieval_conf_per_sample[image_missing] = conf_image.detach()
            lambda_image = lambda_image.to(device=image_features.device, dtype=image_features.dtype)
            image_lambda = lambda_image.float()
            lambda_values.append(image_lambda)
            applied_count += int((lambda_image > 0).sum().item())
            retrieved_image_norm_mean = float(retrieved_image.norm(dim=-1).mean().detach().item())
            new_image_features = image_features.clone()
            lambda_image = lambda_image.unsqueeze(-1)
            new_image_features[image_missing] = (
                (1.0 - lambda_image) * image_features[image_missing]
                + lambda_image * retrieved_image.to(device=image_features.device, dtype=image_features.dtype)
            )

        if self.enable_text_completion and text_missing.any():
            if self.prototype_mode == "label_kmeans":
                text_labels = labels[text_missing] if labels is not None else None
                text_logits = query_logits[text_missing] if query_logits is not None else None
                retrieved_text, lambda_text, conf_text, text_terms = self._retrieve_label_prototype(
                    query_features=image_features[text_missing],
                    labels=text_labels,
                    query_logits=text_logits,
                    direction=self.IMAGE_TO_TEXT,
                    missing_side="text",
                    lambda_max=self.lambda_max_text if self.lambda_max_text is not None else self.lambda_max,
                    is_training=is_training,
                    multi_label=multi_label,
                )
            elif self.prototype_mode == "kmeans":
                retrieved_text, lambda_text, conf_text, text_terms = self._retrieve_prototype(
                    query_features=image_features[text_missing],
                    key_bank_norm=self.prototype_image_norm,
                    donor_bank_raw=self.prototype_text_raw,
                    donor_bank_norm=self.prototype_text_norm,
                    direction=self.IMAGE_TO_TEXT,
                    missing_side="text",
                    lambda_max=self.lambda_max_text if self.lambda_max_text is not None else self.lambda_max,
                    epoch=epoch,
                    is_training=is_training,
                )
            else:
                retrieved_text, lambda_text, conf_text, text_terms = self._retrieve_local_topk(
                    query_features=image_features[text_missing],
                    search_bank_norm=self.image_bank_norm.to(device=image_features.device),
                    value_bank_raw=self.text_bank_raw.to(device=text_features.device),
                    donor_bank_norm=self.text_bank_norm.to(device=text_features.device),
                    direction=self.IMAGE_TO_TEXT,
                    lambda_max=self.lambda_max_text if self.lambda_max_text is not None else self.lambda_max,
                    epoch=epoch,
                    is_training=is_training,
                )
            retrieval_conf_per_sample[text_missing] = conf_text.detach()
            lambda_text = lambda_text.to(device=text_features.device, dtype=text_features.dtype)
            text_lambda = lambda_text.float()
            lambda_values.append(text_lambda)
            applied_count += int((lambda_text > 0).sum().item())
            retrieved_text_norm_mean = float(retrieved_text.norm(dim=-1).mean().detach().item())
            new_text_features = text_features.clone()
            lambda_text = lambda_text.unsqueeze(-1)
            new_text_features[text_missing] = (
                (1.0 - lambda_text) * text_features[text_missing]
                + lambda_text * retrieved_text.to(device=text_features.device, dtype=text_features.dtype)
            )

        stats = self._aggregate_stats(
            missing_types=missing_types,
            retrieval_conf_per_sample=retrieval_conf_per_sample,
            lambda_values=lambda_values,
            image_lambda=image_lambda,
            text_lambda=text_lambda,
            image_terms=image_terms,
            text_terms=text_terms,
            applied_count=applied_count,
            image_features=image_features,
            text_features=text_features,
            retrieved_image_norm_mean=retrieved_image_norm_mean,
            retrieved_text_norm_mean=retrieved_text_norm_mean,
        )
        if self.return_retrieval_trace and self.prototype_mode == "label_kmeans":
            image_trace = self._direction_trace_to_batch(
                image_terms,
                image_missing,
                int(missing_types.numel()),
                image_features.device,
            )
            text_trace = self._direction_trace_to_batch(
                text_terms,
                text_missing,
                int(missing_types.numel()),
                image_features.device,
            )
            merged_trace = image_trace or text_trace
            if image_trace and text_trace:
                merged_trace = {}
                for key in image_trace:
                    value = image_trace[key].clone()
                    value[text_missing] = text_trace[key][text_missing]
                    merged_trace[key] = value
            stats.update(merged_trace)
        return new_image_features, new_text_features, stats
