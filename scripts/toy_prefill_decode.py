"""One prompt: full prefill vs chunked prefill vs model.generate(do_sample=False)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.config import PREFILL_CHUNK, config_for_device
from src.forward import greedy_continuation
from src.model_utils import load_target, load_tokenizer

PROMPT_LEN = 200
NEW_TOKENS = 8
# Long enough for two 128-token chunks. Same filler id as the kit warmup.
PROMPT_TOKEN = 21


def generate_tokens(model, prompt_ids: list[int], device: str, pad_token_id: int) -> list[int]:
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(
            input_ids,
            max_new_tokens=NEW_TOKENS,
            do_sample=False,
            pad_token_id=pad_token_id,
        )
    return out[0, input_ids.shape[1] :].tolist()


def count_match(a: list[int], b: list[int]) -> int:
    return sum(x == y for x, y in zip(a, b))


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = config_for_device(device)
    print("device", device)
    print("model", cfg.target_model, cfg.dtype)

    tokenizer = load_tokenizer(cfg)
    model = load_target(cfg, device)
    pad_id = tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0

    prompt_ids = [PROMPT_TOKEN] * PROMPT_LEN
    print("prompt_len", len(prompt_ids), "new_tokens", NEW_TOKENS, "chunk", PREFILL_CHUNK)

    gen = generate_tokens(model, prompt_ids, device, pad_id)
    full = greedy_continuation(model, prompt_ids, NEW_TOKENS, device, chunk_size=None)
    chunked = greedy_continuation(model, prompt_ids, NEW_TOKENS, device, chunk_size=PREFILL_CHUNK)

    print("generate ", gen)
    print("full     ", full)
    print("chunked  ", chunked)
    print(f"full vs generate: {count_match(full, gen)}/{NEW_TOKENS} match")
    print(f"chunked vs full: {count_match(chunked, full)}/{NEW_TOKENS} match")
    print(f"chunked vs generate: {count_match(chunked, gen)}/{NEW_TOKENS} match")


if __name__ == "__main__":
    main()
