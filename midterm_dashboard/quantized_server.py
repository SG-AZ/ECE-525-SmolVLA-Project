"""serve smolvla with int8 weight storage for the action expert mlps."""

from __future__ import annotations

import hashlib
import logging
from typing import TYPE_CHECKING
from unittest.mock import patch

import torch
from torch import nn

if TYPE_CHECKING:
    from lerobot.inference.policy_runner import PolicyRunner
    from lerobot.remote_inference import ServerConfig

logger = logging.getLogger(__name__)
METHOD = "expert-mlp-symmetric-per-output-int8-dequant-v1"


class Int8Linear(nn.Module):
    """store linear weights as int8 and decode them for floating-point matmul."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        weight = linear.weight.detach().float()
        scale = (weight.abs().amax(dim=1, keepdim=True) / 127).clamp_min(torch.finfo(weight.dtype).tiny)
        self.register_buffer("codes", (weight / scale).round().clamp(-127, 127).to(torch.int8))
        self.register_buffer("scale", scale)
        self.register_buffer("bias", linear.bias.detach() if linear.bias is not None else None)
        self.weight_dtype = linear.weight.dtype

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        weight = (self.codes * self.scale).to(self.weight_dtype)
        return nn.functional.linear(value, weight, self.bias)


def quantize_expert(policy: nn.Module) -> None:
    modules = [
        (name, layer)
        for name, layer in policy.named_modules()
        if isinstance(layer, nn.Linear) and ".lm_expert." in name and ".mlp." in name
    ]
    if not modules:
        raise ValueError("No SmolVLA action-expert MLP linear layers found.")
    before = after = 0
    for name, layer in modules:
        parent_name, _, leaf = name.rpartition(".")
        packed = Int8Linear(layer)
        before += layer.weight.numel() * layer.weight.element_size()
        after += (
            packed.codes.numel() * packed.codes.element_size()
            + packed.scale.numel() * packed.scale.element_size()
        )
        setattr(policy.get_submodule(parent_name), leaf, packed)
    logger.info("%s: %d layers, weight storage %d → %d bytes", METHOD, len(modules), before, after)


def load_quantized_deployment(config: ServerConfig) -> tuple[PolicyRunner, str]:
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.remote_inference import load_deployment

    load_model = SmolVLAPolicy.from_pretrained

    def load_quantized_model(*args, **kwargs):
        policy = load_model(*args, **kwargs)
        quantize_expert(policy)
        return policy

    with patch.object(SmolVLAPolicy, "from_pretrained", side_effect=load_quantized_model) as loader:
        runner, identity = load_deployment(config)
    if not loader.called:
        raise ValueError("This server requires a SmolVLA checkpoint.")
    fingerprint = hashlib.sha256(f"{identity}:{METHOD}".encode()).hexdigest()
    return runner, f"sha256:{fingerprint}"


def main() -> None:
    from lerobot.scripts import lerobot_policy_server as server

    with patch.object(server, "load_deployment", load_quantized_deployment):
        server.main()


if __name__ == "__main__":
    main()
