from __future__ import annotations

import torch
from transformers import DynamicCache

from src.greedy import greedy_token_id


def new_cache(model) -> DynamicCache:
    return DynamicCache(config=model.config)


def run_forward(model, input_ids: torch.Tensor, cache: DynamicCache):
    """One request, one forward. input_ids shape [1, n]. Cache is updated in place."""
    with torch.no_grad():
        out = model(input_ids=input_ids, past_key_values=cache, use_cache=True)
    return out.logits, out.past_key_values


def ids_on_device(token_ids: list[int], device: str) -> torch.Tensor:
    return torch.tensor([token_ids], dtype=torch.long, device=device)


def prefill_first_token(
    model,
    prompt_ids: list[int],
    device: str,
    chunk_size: int | None,
) -> tuple[int, DynamicCache]:
    """Feed the prompt (optionally in chunks). First output token comes from the last prompt position."""
    cache = new_cache(model)
    last_logits = None
    step = len(prompt_ids) if chunk_size is None else chunk_size
    for start in range(0, len(prompt_ids), step):
        piece = prompt_ids[start : start + step]
        last_logits, cache = run_forward(model, ids_on_device(piece, device), cache)
    assert last_logits is not None
    return greedy_token_id(last_logits[0, -1]), cache


def decode_remaining(
    model,
    cache: DynamicCache,
    first_token: int,
    output_tokens: int,
    device: str,
) -> list[int]:
    """Commit first_token, then output_tokens-1 decode forwards. No extra forward after the last token."""
    committed = [first_token]
    token = first_token
    for _ in range(output_tokens - 1):
        logits, cache = run_forward(model, ids_on_device([token], device), cache)
        token = greedy_token_id(logits[0, -1])
        committed.append(token)
    return committed


def greedy_continuation(
    model,
    prompt_ids: list[int],
    output_tokens: int,
    device: str,
    chunk_size: int | None,
) -> list[int]:
    first, cache = prefill_first_token(model, prompt_ids, device, chunk_size)
    return decode_remaining(model, cache, first, output_tokens, device)
