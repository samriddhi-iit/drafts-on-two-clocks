from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

from src.batched import BatchedEngine
from src.engine import Engine as _Engine

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM

# To make a batched variant the judged "optimized" one, set e.g. OPTIMIZED_AS = "batched150".
# None keeps the current time-budget rule (the one measured so far as budget250).
OPTIMIZED_AS = None


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    if variant == "optimized" and OPTIMIZED_AS:
        variant = OPTIMIZED_AS
    if variant.startswith(("batch", "sarathi", "fast")):    # batchfix, batched150, sarathi, fast, ...
        return BatchedEngine(context, variant)
    if variant not in ("baseline", "optimized", "ablation") and not variant.startswith(("fixed", "budget")):
        raise ValueError(f"unknown variant {variant}")
    return _Engine(context, variant)