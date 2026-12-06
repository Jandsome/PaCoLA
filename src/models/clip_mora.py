import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

import src.models.utils as model_utils

from .modeling_clip import CLIPModel # We mainly modify the CLIPTextEmbeddings and CLIPVisionEmbeddings to support <CLS> from the other modality
from .retrieval_completion import RetrievalCompletion


def _pool_mora_aux_feature(feature: torch.Tensor) -> torch.Tensor:
    if feature.dim() == 3:
        return feature.mean(dim=1)
    return feature


def _collect_mora_aux_features(module, x, shared_lora, specific_lora):
    collector = getattr(module, "_mora_aux_collector", None)
    if collector is None:
        return

    collector["shared"].append(
        _pool_mora_aux_feature(F.linear(x, module.alpha * shared_lora.T))
    )
    if collector["collect_specific"]:
        collector["specific"].append(
            _pool_mora_aux_feature(F.linear(x, module.alpha * specific_lora.T))
        )
    if "shared_latent" in collector:
        shared_basis = (
            module.shared_params.shared_A
            if isinstance(module, TextMoRALayer)
            else module.shared_params.shared_B
        )
        collector["shared_latent"].append(
            _pool_mora_aux_feature(x.float() @ shared_basis.float())
        )
    if "specific_latent" in collector:
        collector["specific_latent"].append(
            _pool_mora_aux_feature(x.float() @ module.modality_A.float())
        )


class SharedMoRAParameters(nn.Module):
    """
    Shared parameters for MoRA that can be used by both text and vision modalities
    """
    def __init__(
        self,
        text_dim: int,      # Text dimension
        vision_dim: int,    # Vision dimension
        shared_rank: int = 16,  # Changed from r to shared_rank for clarity
    ):
        super().__init__()
        
        self.shared_rank = shared_rank
        
        # Initialize shared parameters with proper scaling
        std_dev = 1 / torch.sqrt(torch.tensor(shared_rank).float())
        self.shared_A = nn.Parameter(torch.randn(text_dim, shared_rank) * std_dev)    # [text_dim, shared_rank]
        self.shared_B = nn.Parameter(torch.randn(vision_dim, shared_rank) * std_dev)  # [vision_dim, shared_rank]


class TextMoRALayer(nn.Module):
    """
    MoRA implementation for text modality: combines shared parameters with modality-specific DoRA
    """
    def __init__(
        self,
        linear: nn.Linear,                    # Original text linear layer
        shared_params: SharedMoRAParameters,  # Shared MoRA parameters
        alpha: float = 8,                     # Scaling factor for shared params
        text_rank: int = 8,                   # Rank for text-specific adaptation (renamed from r)
        dropout: float = 0.0,                 # Dropout probability
    ):
        super().__init__()
        
        self.linear = linear
        self.shared_params = shared_params
        self.alpha = alpha
        
        # Initialize two separate magnitudes instead of one
        original_magnitude = self.linear.weight.norm(p=2, dim=0, keepdim=True)
        self.shared_magnitude = nn.Parameter(original_magnitude.clone())
        self.specific_magnitude = nn.Parameter(original_magnitude.clone())
        
        # Initialize modality-specific LoRA parameters with text_rank
        text_dim = linear.in_features
        std_dev = 1 / torch.sqrt(torch.tensor(text_rank).float())
        
        self.modality_A = nn.Parameter(torch.randn(text_dim, text_rank) * std_dev)
        self.modality_B = nn.Parameter(torch.zeros(text_rank, text_dim))
        
        self.dropout = nn.Dropout(dropout)
        self.merged = False
    
    def compute_shared_lora(self):
        """Compute the cross-modal LoRA contribution: A·(B^T·B)·A^T"""
        # Compute Gram matrix of B
        gram_B = self.shared_params.shared_B.T @ self.shared_params.shared_B  # [r, r]
        # Apply to A with proper matrix multiplication
        return self.shared_params.shared_A @ gram_B @ self.shared_params.shared_A.T  # [text_dim, text_dim]
    
    def compute_specific_lora(self):
        """Compute the modality-specific LoRA contribution: A_text·B_text"""
        return self.modality_A @ self.modality_B  # [text_dim, text_dim]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dropout(x)

        if self.merged:
            return F.linear(x, self.linear.weight, self.linear.bias)
        
        # Compute LoRA terms
        shared_lora = self.compute_shared_lora()
        specific_lora = self.compute_specific_lora()
        _collect_mora_aux_features(self, x, shared_lora, specific_lora)
        
        # Compute directional component for shared adaptation (ONLY shared_lora)
        shared_numerator = self.linear.weight + self.alpha * shared_lora.T
        shared_denominator = shared_numerator.norm(p=2, dim=0, keepdim=True).clamp(min=1e-5)
        shared_directional = shared_numerator / shared_denominator
        
        # Compute directional component for specific adaptation (ONLY specific_lora)
        specific_numerator = self.linear.weight + self.alpha * specific_lora.T
        specific_denominator = specific_numerator.norm(p=2, dim=0, keepdim=True).clamp(min=1e-5)
        specific_directional = specific_numerator / specific_denominator
        
        # Blend the two directional components with separate magnitudes
        new_weight = self.shared_magnitude * shared_directional + self.specific_magnitude * specific_directional
        
        # Apply the new weight
        return F.linear(x, new_weight, self.linear.bias)
    
    def merge_weights(self):
        """Merge the weights for inference"""
        if self.merged:
            return
            
        # Compute directional component for shared adaptation (ONLY shared_lora)
        shared_lora = self.compute_shared_lora()
        shared_numerator = self.linear.weight + self.alpha * shared_lora.T
        shared_denominator = shared_numerator.norm(p=2, dim=0, keepdim=True).clamp(min=1e-5)
        shared_directional = shared_numerator / shared_denominator
        
        # Compute directional component for specific adaptation (ONLY specific_lora)
        specific_lora = self.compute_specific_lora()
        specific_numerator = self.linear.weight + self.alpha * specific_lora.T
        specific_denominator = specific_numerator.norm(p=2, dim=0, keepdim=True).clamp(min=1e-5)
        specific_directional = specific_numerator / specific_denominator
        
        # Blend with separate magnitudes
        self.linear.weight.data = self.shared_magnitude * shared_directional + self.specific_magnitude * specific_directional
        self.merged = True


class VisionMoRALayer(nn.Module):
    """
    MoRA implementation for vision modality: combines shared parameters with modality-specific DoRA
    """
    def __init__(
        self,
        linear: nn.Linear,                    # Original vision linear layer
        shared_params: SharedMoRAParameters,  # Shared MoRA parameters
        alpha: float = 8,                     # Scaling factor for shared params
        vision_rank: int = 8,                 # Rank for vision-specific adaptation (renamed from r)
        dropout: float = 0.0,                 # Dropout probability
    ):
        super().__init__()
        
        self.linear = linear
        self.shared_params = shared_params
        self.alpha = alpha
        
        # Initialize two separate magnitudes instead of one
        original_magnitude = self.linear.weight.norm(p=2, dim=0, keepdim=True)
        self.shared_magnitude = nn.Parameter(original_magnitude.clone())
        self.specific_magnitude = nn.Parameter(original_magnitude.clone())
        
        # Initialize modality-specific LoRA parameters with vision_rank
        vision_dim = linear.in_features
        std_dev = 1 / torch.sqrt(torch.tensor(vision_rank).float())
        
        self.modality_A = nn.Parameter(torch.randn(vision_dim, vision_rank) * std_dev)
        self.modality_B = nn.Parameter(torch.zeros(vision_rank, vision_dim))
        
        self.dropout = nn.Dropout(dropout)
        self.merged = False
    
    def compute_shared_lora(self):
        """Compute the cross-modal LoRA contribution: B·(A^T·A)·B^T"""
        # Compute Gram matrix of A
        gram_A = self.shared_params.shared_A.T @ self.shared_params.shared_A  # [r, r]
        # Apply to B with proper matrix multiplication
        return self.shared_params.shared_B @ gram_A @ self.shared_params.shared_B.T  # [vision_dim, vision_dim]
    
    def compute_specific_lora(self):
        """Compute the modality-specific LoRA contribution: A_vision·B_vision"""
        return self.modality_A @ self.modality_B  # [vision_dim, vision_dim]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for vision modality"""
        x = self.dropout(x)

        if self.merged:
            return F.linear(x, self.linear.weight, self.linear.bias)
        
        # Compute LoRA terms
        shared_lora = self.compute_shared_lora()
        specific_lora = self.compute_specific_lora()
        _collect_mora_aux_features(self, x, shared_lora, specific_lora)
        
        # Compute directional component for shared adaptation
        shared_numerator = self.linear.weight + self.alpha * shared_lora.T
        shared_denominator = shared_numerator.norm(p=2, dim=0, keepdim=True).clamp(min=1e-5)
        shared_directional = shared_numerator / shared_denominator
        
        # Compute directional component for specific adaptation
        specific_numerator = self.linear.weight + self.alpha * specific_lora.T
        specific_denominator = specific_numerator.norm(p=2, dim=0, keepdim=True).clamp(min=1e-5)
        specific_directional = specific_numerator / specific_denominator
        
        # Blend the two directional components with separate magnitudes
        new_weight = self.shared_magnitude * shared_directional + self.specific_magnitude * specific_directional
        
        # Apply the new weight
        return F.linear(x, new_weight, self.linear.bias)
    
    def merge_weights(self):
        """Merge the weights for inference"""
        if self.merged:
            return
            
        # Compute directional component for shared adaptation
        shared_lora = self.compute_shared_lora()
        shared_numerator = self.linear.weight + self.alpha * shared_lora.T
        shared_denominator = shared_numerator.norm(p=2, dim=0, keepdim=True).clamp(min=1e-5)
        shared_directional = shared_numerator / shared_denominator
        
        # Compute directional component for specific adaptation
        specific_lora = self.compute_specific_lora()
        specific_numerator = self.linear.weight + self.alpha * specific_lora.T
        specific_denominator = specific_numerator.norm(p=2, dim=0, keepdim=True).clamp(min=1e-5)
        specific_directional = specific_numerator / specific_denominator
        
        self.linear.weight.data = self.shared_magnitude * shared_directional + self.specific_magnitude * specific_directional
        self.merged = True


# Rename ClipMDoRA to ClipMoRA
class ClipMoRA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.current_epoch = 0
        self._reliability_shuffle_calls = 0

        self.model = CLIPModel.from_pretrained(cfg.BACKBONE_NAME)
        self.cls_head = nn.Linear(
            self.model.visual_projection.out_features+self.model.text_projection.out_features, 
            cfg.NUM_CLASSES,
        )
        self.cls_head.apply(model_utils.init_weights)
        self.retrieval_completion = RetrievalCompletion(cfg.get("retrieval_completion", None))

        # Create MoRA layers
        self.create_mora_layers()

        # Freeze backbone parameters
        self.learnable_modules = (
            "shared_A",
            "shared_B",
            "shared_magnitude",
            "specific_magnitude",
            "modality_A",
            "modality_B",
            "cls_head",
        )
        for name, param in self.named_parameters():
            for learnable_module in self.learnable_modules:
                if learnable_module in name:
                    param.requires_grad_(True)
                    break
                param.requires_grad_(False)
        
        # Double check
        enabled = list()
        for name, param in self.named_parameters():
            if param.requires_grad:
                enabled.append(name)
        logger.info(f"Learnable Params: {enabled}")
        if self.retrieval_completion.enabled:
            logger.info(
                "Retrieval completion is enabled "
                f"(mode={self.retrieval_completion.mode}, use_in_eval={self.retrieval_completion.use_in_eval})."
            )

    def _use_causal_shared_specific(self):
        return bool(self.cfg.get("USE_CAUSAL_SHARED_SPECIFIC", False))

    def _use_counterfactual_prototype_guidance(self):
        return bool(self.cfg.get("USE_COUNTERFACTUAL_PROTOTYPE_GUIDANCE", False))

    def _use_causal_retrieval_confidence(self):
        return bool(self.cfg.get("CAUSAL_USE_RETRIEVAL_CONFIDENCE", True))

    def _use_prototype_confidence(self):
        return bool(self.cfg.get("PROTOTYPE_USE_CONFIDENCE", True))

    def _disable_old_env_invariance(self):
        return bool(self.cfg.get("DISABLE_OLD_ENV_INVARIANCE", False))

    def _set_mora_aux_collector(self, collector):
        for module in self.modules():
            if isinstance(module, (TextMoRALayer, VisionMoRALayer)):
                module._mora_aux_collector = collector

    def _zero_loss_like(self, reference):
        return reference.float().new_zeros(())

    def _prototype_sample_weights(self, missing_types, proto_conf, reference):
        if missing_types is None:
            return None

        missing_types = missing_types.to(reference.device).view(-1)
        weights = torch.ones_like(missing_types, dtype=reference.float().dtype)
        if (
            proto_conf is not None
            and self._use_prototype_confidence()
            and proto_conf.numel() == missing_types.numel()
        ):
            min_missing_weight = float(self.cfg.get("PROTOTYPE_MIN_MISSING_WEIGHT", 0.1))
            proto_conf = proto_conf.to(reference.device).float().view(-1)
            missing_mask = missing_types != 0
            weights[missing_mask] = torch.clamp(
                proto_conf[missing_mask],
                min=min_missing_weight,
                max=1.0,
            )
        return weights

    def _causal_sample_weights(self, labels, missing_types, retrieval_conf, reference):
        if labels is None or missing_types is None:
            return None

        missing_types = missing_types.to(reference.device).view(-1)
        weights = torch.ones_like(missing_types, dtype=reference.float().dtype)
        if (
            retrieval_conf is not None
            and self._use_causal_retrieval_confidence()
            and retrieval_conf.numel() == missing_types.numel()
        ):
            min_missing_weight = float(self.cfg.get("CAUSAL_MIN_MISSING_WEIGHT", 0.1))
            retrieval_conf = retrieval_conf.to(reference.device).float().view(-1)
            missing_mask = missing_types != 0
            weights[missing_mask] = torch.clamp(
                retrieval_conf[missing_mask],
                min=min_missing_weight,
                max=1.0,
            )
        return weights

    def _ssbd_reliability(self, retrieval_stats, current, missing_types):
        mode = str(self.cfg.get("CAUSAL_RELIABILITY_MODE", "current")).lower()
        if current is None or mode == "current":
            return current
        if mode == "uniform":
            return torch.ones_like(current)
        if mode == "max_similarity":
            return retrieval_stats.get("max_similarity_conf_per_sample", current)
        if mode == "inverse_entropy":
            return retrieval_stats.get("inverse_entropy_conf_per_sample", current)
        if mode == "shuffled":
            seed = int(self.cfg.get("CAUSAL_RELIABILITY_SHUFFLE_SEED", 2027))
            generator = torch.Generator(device="cpu")
            generator.manual_seed(
                seed
                + 1000003 * int(self.current_epoch)
                + 9176 * int(self._reliability_shuffle_calls)
            )
            self._reliability_shuffle_calls += 1
            shuffled = current.clone()
            masks = (
                [torch.ones_like(shuffled, dtype=torch.bool)]
                if missing_types is None
                else [missing_types == 1, missing_types == 2]
            )
            for mask in masks:
                mask = mask.to(shuffled.device)
                count = int(mask.sum().item())
                if count <= 1:
                    continue
                permutation = torch.randperm(count, generator=generator).to(
                    shuffled.device
                )
                shuffled[mask] = current[mask][permutation]
            return shuffled
        raise ValueError(
            "CAUSAL_RELIABILITY_MODE must be one of "
            "{'current','uniform','shuffled','max_similarity','inverse_entropy'}, "
            f"got {mode!r}."
        )

    def _compute_causal_regularization(
        self,
        aux_features,
        labels,
        missing_types,
        reference,
        retrieval_conf=None,
    ):
        invariance_weight = float(self.cfg.get("INVARIANCE_LOSS_WEIGHT", 0.0))
        separation_weight = float(self.cfg.get("SEPARATION_LOSS_WEIGHT", 0.0))
        zero_loss = self._zero_loss_like(reference)

        invariance_loss = zero_loss
        separation_loss = zero_loss
        sample_weights = self._causal_sample_weights(
            labels=labels,
            missing_types=missing_types,
            retrieval_conf=retrieval_conf,
            reference=reference,
        )

        if (
            invariance_weight > 0
            and not self._disable_old_env_invariance()
            and labels is not None
            and missing_types is not None
        ):
            invariance_loss = self._compute_invariance_loss(
                aux_features,
                labels,
                missing_types,
                reference,
                sample_weights=sample_weights,
            )
        if separation_weight > 0:
            separation_loss = self._compute_separation_loss(aux_features, reference)

        return invariance_loss, separation_loss

    def _compute_prototype_regularization(
        self,
        aux_features,
        labels,
        missing_types,
        reference,
        proto_conf=None,
    ):
        prototype_loss_type = str(self.cfg.get("PROTOTYPE_LOSS_TYPE", "class_compact"))
        zero_loss = self._zero_loss_like(reference)
        prototype_loss = zero_loss

        if labels is not None:
            sample_weights = self._prototype_sample_weights(
                missing_types=missing_types,
                proto_conf=proto_conf,
                reference=reference,
            )
            if prototype_loss_type == "class_compact":
                prototype_loss = self._compute_class_shared_prototype_loss(
                    aux_features.get("shared", []),
                    labels,
                    missing_types,
                    reference,
                    sample_weights=sample_weights,
                )
            elif prototype_loss_type == "env_pairwise" and missing_types is not None:
                if self._disable_old_env_invariance():
                    prototype_loss = zero_loss
                else:
                    prototype_loss = self._compute_invariance_loss(
                        aux_features,
                        labels,
                        missing_types,
                        reference,
                        sample_weights=sample_weights,
                    )
            else:
                raise ValueError(
                    "PROTOTYPE_LOSS_TYPE must be 'class_compact' or 'env_pairwise', "
                    f"got {prototype_loss_type!r}."
                )

        separation_loss = self._compute_separation_loss(aux_features, reference)
        return prototype_loss, separation_loss

    def _compute_class_shared_prototype_loss(
        self,
        shared_features_list,
        labels,
        missing_types,
        reference,
        sample_weights=None,
    ):
        if not shared_features_list or labels is None:
            return self._zero_loss_like(reference)

        labels = labels.to(reference.device)
        if sample_weights is None:
            batch_size = labels.shape[0]
            sample_weights = torch.ones(batch_size, device=reference.device, dtype=reference.float().dtype)
        else:
            sample_weights = sample_weights.to(reference.device).float().view(-1)

        module_losses = []
        for shared in shared_features_list:
            shared = F.normalize(shared.float(), dim=-1, eps=1e-8)
            class_losses = []

            for class_idx in range(self.cfg.NUM_CLASSES):
                if labels.dim() == 1:
                    class_mask = labels.long() == class_idx
                else:
                    class_mask = labels[:, class_idx] > 0

                if int(class_mask.sum().item()) < 2:
                    continue

                weights = sample_weights[class_mask]
                denom = weights.sum().clamp(min=1e-6)
                class_features = shared[class_mask]
                class_center = (class_features * weights.unsqueeze(-1)).sum(dim=0) / denom
                class_center = F.normalize(class_center, dim=0, eps=1e-8)
                per_sample = (class_features - class_center.unsqueeze(0)).pow(2).sum(dim=-1)
                class_losses.append((per_sample * weights).sum() / denom)

            if class_losses:
                module_losses.append(torch.stack(class_losses).mean())

        if not module_losses:
            return self._zero_loss_like(reference)
        return torch.stack(module_losses).mean()

    def _compute_invariance_loss(self, aux_features, labels, missing_types, reference, sample_weights=None):
        shared_features = aux_features.get("shared", [])
        if not shared_features:
            return self._zero_loss_like(reference)

        module_losses = []
        labels = labels.to(reference.device)
        missing_types = missing_types.to(reference.device).view(-1)
        if sample_weights is None:
            sample_weights = torch.ones_like(missing_types, dtype=reference.float().dtype)
        else:
            sample_weights = sample_weights.to(reference.device).float().view(-1)

        for shared in shared_features:
            shared = shared.float()
            module_pair_losses = []

            for class_idx in range(self.cfg.NUM_CLASSES):
                if labels.dim() == 1:
                    class_mask = labels.long() == class_idx
                else:
                    class_mask = labels[:, class_idx] > 0

                if not class_mask.any():
                    continue

                centers = []
                for missing_type in torch.unique(missing_types[class_mask]):
                    type_mask = class_mask & (missing_types == missing_type)
                    if not type_mask.any():
                        continue
                    weights = sample_weights[type_mask]
                    denom = weights.sum().clamp(min=1e-6)
                    centers.append((shared[type_mask] * weights.unsqueeze(-1)).sum(dim=0) / denom)

                if len(centers) < 2:
                    continue

                for i in range(len(centers)):
                    for j in range(i + 1, len(centers)):
                        module_pair_losses.append(F.mse_loss(centers[i], centers[j], reduction="mean"))

            if module_pair_losses:
                module_losses.append(torch.stack(module_pair_losses).mean())

        if not module_losses:
            return self._zero_loss_like(reference)
        return torch.stack(module_losses).mean()

    def _compute_separation_loss(self, aux_features, reference):
        shared_features = aux_features.get("shared", [])
        specific_features = aux_features.get("specific", [])
        module_losses = []
        for shared, specific in zip(shared_features, specific_features):
            shared = F.normalize(shared.float(), dim=-1, eps=1e-8)
            specific = F.normalize(specific.float(), dim=-1, eps=1e-8)
            module_losses.append((shared * specific).sum(dim=-1).pow(2).mean())

        if not module_losses:
            return self._zero_loss_like(reference)
        return torch.stack(module_losses).mean()
    
    def get_module_by_name(self, name):
        """Helper method to get a module by its name"""
        components = name.split('.')
        module = self.model
        for component in components[1:]:  # Skip 'clip'
            module = getattr(module, component)
        return module
    
    def set_module_by_name(self, name, new_module):
        """Helper method to set a module by its name"""
        components = name.split('.')
        parent_module = self.model
        for component in components[1:-1]:
            parent_module = getattr(parent_module, component)
        setattr(parent_module, components[-1], new_module)
    
    def create_mora_layers(self):
        target_modules = self.cfg.lora.TARGET_MODULES
        
        # Get the number of layers in vision and text encoders
        num_vision_layers = len(self.model.vision_model.encoder.layers)
        num_text_layers = len(self.model.text_model.encoder.layers)
        
        # Group modules by layer index
        layer_modules = {}
        
        for module_template in target_modules:
            is_vision = "vision_model" in module_template
            num_layers = num_vision_layers if is_vision else num_text_layers
            
            for i in range(num_layers):
                if i < self.cfg.lora.START_LAYER_INDEX:
                    continue
                
                module_name = module_template.format(i=i)
                
                # Get the original module
                try:
                    module = self.get_module_by_name(module_name)
                except AttributeError:
                    continue
                
                # Ensure it's a Linear layer
                if not isinstance(module, nn.Linear):
                    continue
                
                # Initialize the layer_modules dict if needed
                if i not in layer_modules:
                    layer_modules[i] = {"vision": [], "text": []}
                
                # Store module info
                modality = "vision" if is_vision else "text"
                layer_modules[i][modality].append((module_name, module))
        
        # Create shared parameters and MoRA layers for each layer
        self.shared_params_dict = nn.ModuleDict()
        
        for layer_idx, modules in layer_modules.items():
            vision_modules = modules["vision"]
            text_modules = modules["text"]
            
            # Skip if either modality is missing at this layer
            if not vision_modules or not text_modules:
                continue
            
            # Get dimensions from first module of each modality
            vision_dim = vision_modules[0][1].in_features
            text_dim = text_modules[0][1].in_features
            
            # Create shared parameters with shared_rank
            shared_key = f"layer_{layer_idx}"
            self.shared_params_dict[shared_key] = SharedMoRAParameters(
                text_dim=text_dim,
                vision_dim=vision_dim,
                shared_rank=self.cfg.lora.SHARED_RANK,  # Use shared_rank parameter
            )
            
            # Create and apply MoRA layers
            for module_name, module in vision_modules:
                mora_layer = VisionMoRALayer(
                    module,
                    self.shared_params_dict[shared_key],
                    alpha=self.cfg.lora.ALPHA,
                    vision_rank=self.cfg.lora.VISION_RANK,  # Use vision_rank parameter
                    dropout=self.cfg.lora.DROPOUT,
                )
                self.set_module_by_name(module_name, mora_layer)
            
            for module_name, module in text_modules:
                mora_layer = TextMoRALayer(
                    module,
                    self.shared_params_dict[shared_key],
                    alpha=self.cfg.lora.ALPHA,
                    text_rank=self.cfg.lora.TEXT_RANK,  # Use text_rank parameter
                    dropout=self.cfg.lora.DROPOUT,
                )
                self.set_module_by_name(module_name, mora_layer)
    
    def set_epoch(self, epoch):
        self.current_epoch = int(epoch)
        self._reliability_shuffle_calls = 0

    def encode_features(self, batch_or_inputs):
        if isinstance(batch_or_inputs, dict) and "inputs" in batch_or_inputs:
            inputs = batch_or_inputs["inputs"]
        else:
            inputs = batch_or_inputs

        inputs.pixel_values = inputs.pixel_values.half()

        image_features = self.model.get_image_features(
            inputs.pixel_values, 
            text_features=None,
        )
        text_features = self.model.get_text_features(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            image_features=None,
        )

        return image_features, text_features

    @staticmethod
    def _move_batch_to_device(batch, device):
        for k, v in batch.items():
            if hasattr(v, "to"):
                batch[k] = v.to(device)
        return batch

    @torch.no_grad()
    def build_retrieval_bank(self, dataloader, device=None, feature_model=None):
        if not self.retrieval_completion.enabled:
            return 0

        if device is None:
            device = next(self.parameters()).device

        encoder = feature_model if feature_model is not None else self
        was_training = self.training
        encoder_was_training = encoder.training
        self.eval()
        encoder.eval()
        image_bank = []
        text_bank = []
        label_bank = []
        text_to_image_queries = []
        image_to_text_queries = []
        image_missing_placeholders = []
        text_missing_placeholders = []
        missing_type_available = False

        scan_started = time.perf_counter()
        for batch in dataloader:
            batch = self._move_batch_to_device(batch, device)
            missing_types = batch.get("missing_types", None)
            if missing_types is None:
                continue

            missing_type_available = True
            complete_mask = missing_types == 0
            image_missing = missing_types == 2
            text_missing = missing_types == 1
            has_complete = bool(complete_mask.any().item())
            has_image_missing = bool(image_missing.any().item())
            has_text_missing = bool(text_missing.any().item())
            collect_text_to_image = (
                self.retrieval_completion.adaptive_sim_threshold
                and self.retrieval_completion.enable_image_completion
                and has_image_missing
            )
            collect_image_to_text = (
                self.retrieval_completion.adaptive_sim_threshold
                and self.retrieval_completion.enable_text_completion
                and has_text_missing
            )
            if not has_complete and not collect_text_to_image and not collect_image_to_text:
                continue

            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                image_features, text_features = encoder.encode_features(batch)

            if has_complete:
                image_bank.append(image_features[complete_mask].detach().float().cpu())
                text_bank.append(text_features[complete_mask].detach().float().cpu())
                label_bank.append(batch["labels"][complete_mask].detach().cpu())
            if collect_text_to_image:
                text_to_image_queries.append(text_features[image_missing].detach().float().cpu())
            if collect_image_to_text:
                image_to_text_queries.append(image_features[text_missing].detach().float().cpu())
            if has_image_missing:
                image_missing_placeholders.append(image_features[image_missing].detach().float().cpu())
            if has_text_missing:
                text_missing_placeholders.append(text_features[text_missing].detach().float().cpu())

        if not missing_type_available:
            if was_training:
                self.train()
            logger.warning("Cannot build retrieval bank: train batches do not contain missing_types.")
            self.retrieval_completion.clear_bank()
            return 0

        if not image_bank:
            if was_training:
                self.train()
            logger.warning("Cannot build retrieval bank: no complete samples found in train dataloader.")
            self.retrieval_completion.clear_bank()
            return 0

        scan_seconds = time.perf_counter() - scan_started
        kmeans_started = time.perf_counter()
        bank_size = self.retrieval_completion.set_bank(
            torch.cat(image_bank, dim=0),
            torch.cat(text_bank, dim=0),
            labels=torch.cat(label_bank, dim=0) if label_bank else None,
            num_classes=int(self.cfg.NUM_CLASSES),
            multi_label=bool(getattr(self.cfg, "MULTI_LABEL", False)),
            image_missing_placeholder_raw=(
                torch.cat(image_missing_placeholders, dim=0) if image_missing_placeholders else None
            ),
            text_missing_placeholder_raw=(
                torch.cat(text_missing_placeholders, dim=0) if text_missing_placeholders else None
            ),
            device=device,
        )
        kmeans_seconds = time.perf_counter() - kmeans_started
        logger.info(f"Retrieval completion bank built with {bank_size} complete samples.")
        logger.info(
            "Retrieval bank raw feature norms: "
            f"image_mean={self.retrieval_completion.image_bank_raw.norm(dim=-1).mean().item():.6f} "
            f"text_mean={self.retrieval_completion.text_bank_raw.norm(dim=-1).mean().item():.6f}"
        )
        self.retrieval_completion.compute_adaptive_stats(
            text_to_image_queries=(
                torch.cat(text_to_image_queries, dim=0) if text_to_image_queries else None
            ),
            image_to_text_queries=(
                torch.cat(image_to_text_queries, dim=0) if image_to_text_queries else None
            ),
            device=device,
        )
        self.last_bank_build_stats = {
            "scan_seconds": float(scan_seconds),
            "kmeans_seconds": float(kmeans_seconds),
            "complete_samples": int(bank_size),
            "valid_prototypes": int(
                self.retrieval_completion.num_valid_prototypes
            ),
            "prototype_slots": int(
                self.retrieval_completion.prototype_bank_size
            ),
        }

        if was_training:
            self.train()
        if encoder is not self and encoder_was_training:
            encoder.train()
        return bank_size

    def _placeholder_like(self, name, reference):
        placeholder = getattr(self.retrieval_completion, name)
        if placeholder.numel() == 0:
            return reference
        return placeholder.to(device=reference.device, dtype=reference.dtype).view(1, -1).expand_as(reference)

    def _counterfactual_from_features(
        self,
        image_features,
        text_features,
        missing_types,
        labels=None,
        query_logits=None,
        force=False,
    ):
        return self.retrieval_completion(
            image_features=image_features,
            text_features=text_features,
            missing_types=missing_types,
            is_training=self.training,
            epoch=self.current_epoch,
            labels=labels,
            query_logits=query_logits,
            multi_label=bool(getattr(self.cfg, "MULTI_LABEL", False)),
            force=force,
        )

    def _build_complete_derived_counterfactuals(self, image_features, text_features, logits, batch):
        missing_types = batch.get("missing_types", None)
        labels = batch.get("labels", None)
        if missing_types is None or labels is None:
            return None
        if (
            getattr(self.retrieval_completion, "prototype_mode", "local_topk") in {"kmeans", "label_kmeans"}
            and self.retrieval_completion.num_valid_prototypes <= 0
        ):
            return None

        complete_mask = missing_types.to(image_features.device) == 0
        if not bool(complete_mask.any().item()):
            return None

        complete_image = image_features[complete_mask]
        complete_text = text_features[complete_mask]
        complete_labels = labels[complete_mask]
        detach_teacher = bool(
            self.cfg.retrieval_completion.get("CF_DETACH_TEACHER", True)
        )
        full_teacher_logits = logits[complete_mask]
        if detach_teacher:
            full_teacher_logits = full_teacher_logits.detach()

        empty_text = self._placeholder_like("text_missing_placeholder_raw", complete_text)
        all_one_image = self._placeholder_like("image_missing_placeholder_raw", complete_image)

        text_missing_types = torch.ones(
            complete_image.shape[0],
            device=image_features.device,
            dtype=torch.long,
        )
        image_missing_types = torch.full(
            (complete_image.shape[0],),
            2,
            device=image_features.device,
            dtype=torch.long,
        )

        completion_source = str(
            self.cfg.retrieval_completion.get(
                "COUNTERFACTUAL_COMPLETION_SOURCE",
                "prototype",
            )
        ).lower()
        if completion_source == "prototype":
            cf_image_tm, cf_text_tm, stats_tm = self._counterfactual_from_features(
                image_features=complete_image,
                text_features=empty_text,
                missing_types=text_missing_types,
                labels=complete_labels,
                force=True,
            )
            cf_image_im, cf_text_im, stats_im = self._counterfactual_from_features(
                image_features=all_one_image,
                text_features=complete_text,
                missing_types=image_missing_types,
                labels=complete_labels,
                force=True,
            )
        elif completion_source == "placeholder":
            cf_image_tm, cf_text_tm = complete_image, empty_text
            cf_image_im, cf_text_im = all_one_image, complete_text
            stats_tm = {
                "proto_conf_per_sample": torch.ones_like(
                    text_missing_types, dtype=torch.float32
                )
            }
            stats_im = {
                "proto_conf_per_sample": torch.ones_like(
                    image_missing_types, dtype=torch.float32
                )
            }
        else:
            raise ValueError(
                "COUNTERFACTUAL_COMPLETION_SOURCE must be 'prototype' or "
                f"'placeholder', got {completion_source!r}."
            )

        cf_features = torch.cat(
            [
                torch.cat([cf_image_tm, cf_text_tm], dim=1),
                torch.cat([cf_image_im, cf_text_im], dim=1),
            ],
            dim=0,
        )
        return {
            "cf_complete_logits": self.cls_head(cf_features),
            "cf_complete_teacher_logits": full_teacher_logits.repeat(2, 1),
            "cf_complete_labels": (
                complete_labels.repeat(2, 1)
                if complete_labels.dim() == 2
                else complete_labels.repeat(2)
            ),
            "cf_complete_conf": torch.cat(
                [
                    stats_tm.get("proto_conf_per_sample", torch.zeros_like(text_missing_types, dtype=torch.float32)),
                    stats_im.get("proto_conf_per_sample", torch.zeros_like(image_missing_types, dtype=torch.float32)),
                ],
                dim=0,
            ),
            "counterfactual_stats": stats_im if stats_im else stats_tm,
        }

    def forward(self, batch):
        use_counterfactual_prototype = self.training and self._use_counterfactual_prototype_guidance()
        use_causal_shared_specific = self.training and self._use_causal_shared_specific()
        prototype_loss_weight = float(
            self.cfg.get("PROTOTYPE_LOSS_WEIGHT", self.cfg.get("INVARIANCE_LOSS_WEIGHT", 0.0))
        )
        separation_weight = float(self.cfg.get("SEPARATION_LOSS_WEIGHT", 0.0))
        collect_aux = (
            (use_counterfactual_prototype or use_causal_shared_specific)
            and (
                prototype_loss_weight > 0
                or float(self.cfg.get("INVARIANCE_LOSS_WEIGHT", 0.0)) > 0
                or separation_weight > 0
            )
        )
        aux_collector = None
        if collect_aux:
            aux_collector = {
                "shared": [],
                "specific": [],
                "collect_specific": separation_weight > 0,
            }
            self._set_mora_aux_collector(aux_collector)

        try:
            image_features, text_features = self.encode_features(batch)
        finally:
            if collect_aux:
                self._set_mora_aux_collector(None)

        main_image_features = image_features
        main_text_features = text_features
        retrieval_stats = {}
        retrieval_conf = None
        proto_conf = None
        retrieval_enabled = self.retrieval_completion.enabled
        retrieval_mode = self.retrieval_completion.mode

        if retrieval_enabled and retrieval_mode == "direct":
            main_image_features, main_text_features, retrieval_stats = self.retrieval_completion(
                image_features=main_image_features,
                text_features=main_text_features,
                missing_types=batch.get("missing_types", None),
                is_training=self.training,
                epoch=self.current_epoch,
                labels=batch.get("labels", None) if self.training else None,
                multi_label=bool(getattr(self.cfg, "MULTI_LABEL", False)),
            )
            retrieval_conf = retrieval_stats.get("retrieval_conf_per_sample", None)
            proto_conf = retrieval_stats.get("proto_conf_per_sample", retrieval_conf)
        elif retrieval_enabled and retrieval_mode != "train_aux":
            raise ValueError(f"Unsupported retrieval_completion.MODE: {retrieval_mode}")

        main_features = torch.cat([main_image_features, main_text_features], dim=1)
        logits = self.cls_head(main_features)
        return_dict = {
            "logits": logits,
            "main_features": main_features,
        }

        if (
            retrieval_enabled
            and retrieval_mode == "train_aux"
            and self.training
            and (
                use_counterfactual_prototype
                or getattr(self.retrieval_completion, "prototype_mode", "local_topk") == "local_topk"
                or getattr(self.retrieval_completion, "prototype_mode", "local_topk") == "label_kmeans"
            )
        ):
            cf_image_features, cf_text_features, retrieval_stats = self._counterfactual_from_features(
                image_features=image_features,
                text_features=text_features,
                missing_types=batch.get("missing_types", None),
                labels=batch.get("labels", None),
            )
            retrieval_conf = retrieval_stats.get("retrieval_conf_per_sample", None)
            proto_conf = retrieval_stats.get("proto_conf_per_sample", retrieval_conf)
            cf_features = torch.cat([cf_image_features, cf_text_features], dim=1)
            cf_logits = self.cls_head(cf_features)
            return_dict.update({
                "cf_logits": cf_logits,
                "cf_features": cf_features,
                "proto_conf": proto_conf,
                "counterfactual_stats": retrieval_stats,
                # Backward-compatible aliases for the existing RGRC trainer path.
                "ret_logits": cf_logits,
                "ret_features": cf_features,
                "retrieval_conf": retrieval_conf,
            })

            complete_cf = self._build_complete_derived_counterfactuals(
                image_features=image_features,
                text_features=text_features,
                logits=logits,
                batch=batch,
            )
            if complete_cf is not None:
                return_dict.update(complete_cf)

        router_eval_enabled = bool(
            getattr(self.retrieval_completion, "enable_validation_router", False)
        )
        if retrieval_enabled and (not self.training) and router_eval_enabled:
            cf_image_features, cf_text_features, eval_stats = self._counterfactual_from_features(
                image_features=image_features,
                text_features=text_features,
                missing_types=batch.get("missing_types", None),
                query_logits=logits.detach(),
                force=True,
            )
            cf_features = torch.cat([cf_image_features, cf_text_features], dim=1)
            cf_logits = self.cls_head(cf_features)
            return_dict.update({
                "cf_logits": cf_logits,
                "cf_features": cf_features,
                "proto_conf": eval_stats.get("proto_conf_per_sample", None),
                "counterfactual_stats": eval_stats,
                "retrieval_stats": eval_stats,
            })

        if retrieval_stats:
            return_dict["retrieval_stats"] = retrieval_stats
            return_dict["counterfactual_stats"] = retrieval_stats
            if retrieval_conf is not None:
                return_dict["retrieval_conf"] = retrieval_conf
            if proto_conf is not None:
                return_dict["proto_conf"] = proto_conf

        if use_counterfactual_prototype:
            aux_features = aux_collector if aux_collector is not None else {"shared": [], "specific": []}
            ssbd_conf = self._ssbd_reliability(
                retrieval_stats,
                proto_conf,
                batch.get("missing_types"),
            )
            prototype_loss, separation_loss = self._compute_prototype_regularization(
                aux_features,
                batch.get("labels"),
                batch.get("missing_types"),
                logits,
                proto_conf=ssbd_conf,
            )
            return_dict.update({
                "prototype_loss": prototype_loss,
                "invariance_loss": prototype_loss,
                "separation_loss": separation_loss,
            })
        elif use_causal_shared_specific:
            aux_features = aux_collector if aux_collector is not None else {"shared": [], "specific": []}
            ssbd_conf = self._ssbd_reliability(
                retrieval_stats,
                retrieval_conf,
                batch.get("missing_types"),
            )
            invariance_loss, separation_loss = self._compute_causal_regularization(
                aux_features,
                batch.get("labels"),
                batch.get("missing_types"),
                logits,
                retrieval_conf=ssbd_conf,
            )
            return_dict.update({
                "invariance_loss": invariance_loss,
                "prototype_loss": invariance_loss,
                "separation_loss": separation_loss,
            })

        return return_dict
    
    def get_learned_weights(self):
        """
        Save only the trained parameters from the model.
        Also saves metadata about model configuration for validation during loading.
        
        Returns:
            dict: State dictionary containing only the learned parameters and configuration
        """
        # Get full state dict
        full_state_dict = self.state_dict()
        
        # Check if any MoRA layers have already been merged
        merged_layers = []
        for name, module in self.named_modules():
            if isinstance(module, (TextMoRALayer, VisionMoRALayer)) and module.merged:
                merged_layers.append(name)
        
        if merged_layers:
            logger.warning(f"Some MoRA layers have been merged: {merged_layers}")
            logger.warning("Saving merged weights may not work for continued training.")
        
        # Filter for trainable parameters (more reliable than name matching)
        trainable_params = set()
        for name, param in self.named_parameters():
            if param.requires_grad:
                trainable_params.add(name)
        
        # Create filtered state dict with trainable parameters
        adapter_state_dict = {k: v for k, v in full_state_dict.items() if k in trainable_params}
        
        # Also save essential configuration information
        adapter_state_dict['_metadata'] = {
            'backbone_name': self.cfg.BACKBONE_NAME,
            'num_classes': self.cfg.NUM_CLASSES,
            'shared_rank': self.cfg.lora.SHARED_RANK,
            'vision_rank': self.cfg.lora.VISION_RANK,
            'text_rank': self.cfg.lora.TEXT_RANK,
            'alpha': self.cfg.lora.ALPHA,
            'merged_layers': merged_layers
        }

        return adapter_state_dict

    def load_learned_weights(self, state_dict, merge_weights=True):
        """
        Load learned weights and optionally merge them for inference.
        
        Args:
            state_dict (dict): Dictionary containing model parameters
            merge_weights (bool): Whether to merge weights after loading
                                Set to False if you want to continue training

        Returns:
            int: Number of layers that had weights merged (if merge_weights=True)
                or number of parameters loaded (if merge_weights=False)
        """
        # Extract and verify metadata if present
        metadata = state_dict.pop('_metadata', {})
        if metadata:
            if metadata.get('backbone_name') != self.cfg.BACKBONE_NAME:
                logger.warning(f"Backbone mismatch. Saved: {metadata.get('backbone_name')}, "
                            f"Current: {self.cfg.BACKBONE_NAME}")
            
            if metadata.get('num_classes') != self.cfg.NUM_CLASSES:
                logger.warning(f"Number of classes mismatch. Saved: {metadata.get('num_classes')}, "
                            f"Current: {self.cfg.NUM_CLASSES}")
            
            # Log if we're loading from a checkpoint with merged layers
            if metadata.get('merged_layers'):
                logger.warning("Loading from a checkpoint with merged layers. "
                            "This may not work correctly for continued training.")
        
        # Track parameters for detailed reporting
        missing_keys = []
        unexpected_keys = []
        loaded_keys = []
        
        # Load parameters individually to handle shape mismatches
        for name, param in self.named_parameters():
            if param.requires_grad:  # Only consider trainable parameters
                if name in state_dict:
                    if param.shape == state_dict[name].shape:
                        param.data.copy_(state_dict[name])
                        loaded_keys.append(name)
                        state_dict.pop(name)  # Remove to track unexpected keys
                    else:
                        unexpected_keys.append(f"{name} (shape mismatch: got {state_dict[name].shape}, "
                                            f"expected {param.shape})")
                else:
                    missing_keys.append(name)
        
        # Any remaining keys in state_dict are unexpected
        unexpected_keys.extend(list(state_dict.keys()))
        
        # Log loading statistics
        if loaded_keys:
            logger.info(f"Successfully loaded {len(loaded_keys)} parameters")
        if missing_keys:
            logger.warning(f"Missing keys in checkpoint: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"Unexpected keys or shape mismatches: {unexpected_keys}")
        
        # Merge weights for inference if requested
        if merge_weights:
            merged_count = 0
            for name, module in self.named_modules():
                if isinstance(module, (TextMoRALayer, VisionMoRALayer)) and not module.merged:
                    module.merge_weights()
                    merged_count += 1
            
            logger.info(f"MoRA weights merged into {merged_count} original linear layers")
            return merged_count
        
        return len(loaded_keys)
