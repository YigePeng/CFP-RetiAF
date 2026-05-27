from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch
from timm.models.layers import trunc_normal_

from . import models_vit


def interpolate_pos_embed(model, checkpoint_model: Dict[str, torch.Tensor]) -> None:
    if "pos_embed" not in checkpoint_model:
        return
    pos_embed_checkpoint = checkpoint_model["pos_embed"]
    embedding_size = pos_embed_checkpoint.shape[-1]
    num_patches = model.patch_embed.num_patches
    num_extra_tokens = model.pos_embed.shape[-2] - num_patches
    orig_size = int((pos_embed_checkpoint.shape[-2] - num_extra_tokens) ** 0.5)
    new_size = int(num_patches ** 0.5)
    if orig_size == new_size:
        return
    extra_tokens = pos_embed_checkpoint[:, :num_extra_tokens]
    pos_tokens = pos_embed_checkpoint[:, num_extra_tokens:]
    pos_tokens = pos_tokens.reshape(-1, orig_size, orig_size, embedding_size).permute(0, 3, 1, 2)
    pos_tokens = torch.nn.functional.interpolate(
        pos_tokens, size=(new_size, new_size), mode="bicubic", align_corners=False
    )
    pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2)
    checkpoint_model["pos_embed"] = torch.cat((extra_tokens, pos_tokens), dim=1)


def checkpoint_state_dict(checkpoint_path: Path) -> Dict[str, torch.Tensor]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    return {key[7:] if key.startswith("module.") else key: value for key, value in state.items()}


def create_model(model_name: str, input_size: int = 224, num_classes: int = 2, drop_path: float = 0.1):
    if model_name == "retiaf":
        return models_vit.vit_large_patch16(
            img_size=input_size,
            num_classes=num_classes,
            drop_path_rate=drop_path,
            global_pool=True,
        )
    if model_name == "hybrid_retiaf":
        return models_vit.vit_large_patch16_fused(
            img_size=input_size,
            num_classes=num_classes,
            drop_path_rate=drop_path,
            global_pool=True,
        )
    raise ValueError("model_name must be 'retiaf' or 'hybrid_retiaf'")


def load_pretrained_backbone(model, checkpoint_path: Path) -> None:
    state = checkpoint_state_dict(checkpoint_path)
    model_state = model.state_dict()
    for key in ["head.weight", "head.bias"]:
        if key in state and key in model_state and state[key].shape != model_state[key].shape:
            del state[key]
    interpolate_pos_embed(model, state)
    model.load_state_dict(state, strict=False)
    if hasattr(model, "head") and hasattr(model.head, "weight"):
        trunc_normal_(model.head.weight, std=2e-5)
        if model.head.bias is not None:
            model.head.bias.data.zero_()


def load_trained_checkpoint(model, checkpoint_path: Path, device: torch.device) -> None:
    state = checkpoint_state_dict(checkpoint_path)
    model.load_state_dict(state, strict=True)
    model.to(device)

