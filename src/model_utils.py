from __future__ import annotations

from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import ModelConfig


def load_tokenizer(cfg: ModelConfig):
    return AutoTokenizer.from_pretrained(cfg.target_model, revision=cfg.target_revision)


def load_target(cfg: ModelConfig, device: str):
    """Load the target in eval mode. Weights stay frozen; we only run inference."""
    model = AutoModelForCausalLM.from_pretrained(
        cfg.target_model,
        revision=cfg.target_revision,
        torch_dtype=cfg.dtype,
    )
    model.to(device)
    model.eval()
    return model
