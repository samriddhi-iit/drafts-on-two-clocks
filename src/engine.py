from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any
from collections import Counter
from src.config import PREFILL_CHUNK
from src.forward import ids_on_device, new_cache, run_forward
from src.greedy import greedy_token_id
# Tunable numbers. These are guesses (hypotheses): the T4 measurements decide.
IDLE_CHUNK = 512      
BUSY_CHUNK = 64       
CROWDED_CHUNK = 32    
CROWDED_AT = 3


def choose_chunk_size(variant: str, n_decoding: int, remaining: int) -> int:
    """THE scheduling decision: how many prompt tokens to read this step."""
    if variant != "optimized":          # baseline and ablation: fixed 128
        return min(PREFILL_CHUNK, remaining)
    if n_decoding == 0:
        size = IDLE_CHUNK
    elif n_decoding < CROWDED_AT:
        size = BUSY_CHUNK
    else:
        size = CROWDED_CHUNK
    return min(size, remaining)

@dataclass
class Req:
    rid: str
    prompt: list[int]
    n_out: int
    cache: Any
    pos: int = 0        # how many prompt tokens are already in the cache
    committed: int = 0  # how many output tokens were emitted
    last: int = -1      # last emitted token (input of the next decode)

    @property
    def decoding(self) -> bool:
        return self.pos >= len(self.prompt)


class Engine:
    def __init__(self, context, variant: str):
        self.model = context.target
        self.device = context.device
        self.max_active = context.max_active
        self.variant = variant
        self.queue: deque = deque()
        self.active: list[Req] = []
        self.chunk_counts = Counter()   # prompt piece size -> how many times used
        self.decode_forwards = 0
        self.prefill_forwards = 0

    def has_work(self) -> bool:
        return bool(self.queue or self.active)

    def step(self, arrivals, emit) -> None:
        for a in arrivals:
            self.queue.append(a)
        while self.queue and len(self.active) < self.max_active:
            a = self.queue.popleft()
            self.active.append(
                Req(str(a["request_id"]), list(a["prompt_ids"]),
                    int(a["output_tokens"]), new_cache(self.model))
            )
           

        decoding = [r for r in self.active if r.decoding]

        # 1) one decode forward per request already decoding, in admission order
        for r in decoding:
            
            logits, r.cache = run_forward(
                self.model, ids_on_device([r.last], self.device), r.cache)
            r.last = greedy_token_id(logits[0, -1])
            r.committed += 1
            self.decode_forwards += 1
            emit(r.rid, r.last)

        # 2) one prefill chunk for the oldest request still reading its prompt
        for r in self.active:
            if r.decoding:
                continue
            size = choose_chunk_size(self.variant, len(decoding), len(r.prompt) - r.pos)
            piece = r.prompt[r.pos : r.pos + size]
            logits, r.cache = run_forward(
                self.model, ids_on_device(piece, self.device), r.cache)
            r.pos += len(piece)
            self.chunk_counts[len(piece)] += 1
            self.prefill_forwards += 1
            if r.pos >= len(r.prompt):  # final chunk: first token
                r.last = greedy_token_id(logits[0, -1])
                r.committed = 1
                emit(r.rid, r.last)
            break

        # 3) drop finished requests (this also frees their cache)
        self.active = [r for r in self.active if r.committed < r.n_out]

print("chunk sizes used:", dict(eng.chunk_counts))
print("prefill forwards:", eng.prefill_forwards, "decode forwards:", eng.decode_forwards)