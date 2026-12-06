from __future__ import annotations

from dataclasses import dataclass

import torch

# Pinned revisions from the participant kit.
CUDA_TARGET = "Qwen/Qwen2.5-1.5B"
CUDA_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
CPU_TARGET = "Qwen/Qwen2.5-0.5B"
CPU_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"

PREFILL_CHUNK = 128
MAX_ACTIVE = 8


@dataclass(frozen=True)
class ModelConfig:
    target_model: str
    target_revision: str
    dtype: torch.dtype


def config_for_device(device: str) -> ModelConfig:
    if device == "cuda":
        return ModelConfig(CUDA_TARGET, CUDA_REVISION, torch.float16)
    return ModelConfig(CPU_TARGET, CPU_REVISION, torch.float32)
