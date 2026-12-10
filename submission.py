from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

from src.batched import BatchedEngine
from src.engine import Engine as _Engine

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM

# Which engine the judge's names map to. (Set to None to use the older single-request engine.)
OPTIMIZED_AS = "fast"            # batched decode + exactness guard + skip output layer on non-final chunks
ABLATION_AS = "fastnobatch"      # the SAME engine with decode batching switched off (one mechanism changed)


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
    elif variant == "ablation" and ABLATION_AS:
        variant = ABLATION_AS
    if variant.startswith(("batch", "sarathi", "fast")):    # batchfix, batched150, sarathi, fast, ...
        return BatchedEngine(context, variant)
    if variant not in ("baseline", "optimized", "ablation") and not variant.startswith(("fixed", "budget")):
        raise ValueError(f"unknown variant {variant}")
    return _Engine(context, variant)