from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Any

import torch

from src.config import PREFILL_CHUNK
from src.forward import ids_on_device, new_cache, run_forward
from src.greedy import greedy_token_id

# ---- tunable numbers: starting guesses, the T4 sweep decides ----
CHUNK_CHOICES = (32, 64, 128, 256, 512, 768)  # multiples of 32 (tile-friendly)
TARGET_STEP_MS = 250.0       # how long one step may last
MIN_TAIL = 32                # never leave a final piece smaller than this
EMA = 0.3                    # smoothing for timing estimates
INIT_DECODE_MS = 30.0        # cold-start guess for one decode forward
INIT_PREFILL_MS_PER_TOK = 0.8  # cold-start guess for prefill cost per token


def is_adaptive(variant: str) -> bool:
    return variant == "optimized" or variant.startswith("budget")


def choose_chunk_size(variant, n_decoding, remaining, est_decode_ms, est_prefill_ms_per_tok) -> int:
    """THE scheduling decision: how many prompt tokens to read this step."""
    if variant.startswith("fixed"):          # sweep: "fixed64" = always 64
        return min(int(variant[5:]), remaining)
    if not is_adaptive(variant):             # baseline and ablation: fixed 128
        return min(PREFILL_CHUNK, remaining)

    target = float(variant[6:]) if variant.startswith("budget") else TARGET_STEP_MS
    if n_decoding == 0:
        size = CHUNK_CHOICES[-1]             # nobody can stall: go big
    else:
        room = target - n_decoding * est_decode_ms
        affordable = room / est_prefill_ms_per_tok
        size = CHUNK_CHOICES[0]
        for c in CHUNK_CHOICES:
            if c <= affordable:
                size = c
    size = min(size, remaining)
    if 0 < remaining - size < MIN_TAIL:      # avoid a tiny last piece
        size = remaining
    return size


@dataclass
class Req:
    rid: str
    prompt: list[int]
    n_out: int
    cache: Any
    pos: int = 0
    committed: int = 0
    last: int = -1

    @property
    def decoding(self) -> bool:
        return self.pos >= len(self.prompt)


class Engine:
    def __init__(self, context, variant: str):
        self.model = context.target
        self.device = context.device
        self.max_active = context.max_active
        self.variant = variant
        self.adaptive = is_adaptive(variant)
        self.queue: deque = deque()
        self.active: list[Req] = []
        self.est_decode_ms = INIT_DECODE_MS
        self.est_prefill_ms_per_tok = INIT_PREFILL_MS_PER_TOK
        self.chunk_counts = Counter()
        self.decode_forwards = 0
        self.prefill_forwards = 0

    def has_work(self) -> bool:
        return bool(self.queue or self.active)

    def _sync(self) -> None:
        if self.device == "cuda":
            torch.cuda.synchronize()

    def step(self, arrivals, emit) -> None:
        for a in arrivals:
            self.queue.append(a)
        while self.queue and len(self.active) < self.max_active:
            a = self.queue.popleft()
            self.active.append(
                Req(str(a["request_id"]), list(a["prompt_ids"]),
                    int(a["output_tokens"]), new_cache(self.model)))

        decoding = [r for r in self.active if r.decoding]
        n_decoding = len(decoding)

        # 1) one decode forward per request already decoding
        for r in decoding:
            t0 = time.perf_counter()
            logits, r.cache = run_forward(
                self.model, ids_on_device([r.last], self.device), r.cache)
            r.last = greedy_token_id(logits[0, -1])      # .item() waits for the GPU
            if self.adaptive:
                ms = (time.perf_counter() - t0) * 1000.0
                self.est_decode_ms += EMA * (ms - self.est_decode_ms)
            r.committed += 1
            self.decode_forwards += 1
            emit(r.rid, r.last)

        # 2) one prefill chunk for the oldest request still reading its prompt
        for r in self.active:
            if r.decoding:
                continue
            size = choose_chunk_size(self.variant, n_decoding, len(r.prompt) - r.pos,
                                     self.est_decode_ms, self.est_prefill_ms_per_tok)
            piece = r.prompt[r.pos : r.pos + size]
            t0 = time.perf_counter()
            logits, r.cache = run_forward(
                self.model, ids_on_device(piece, self.device), r.cache)
            if self.adaptive:
                self._sync()                              # make the timing honest
                ms = (time.perf_counter() - t0) * 1000.0
                per_tok = ms / len(piece)
                self.est_prefill_ms_per_tok += EMA * (per_tok - self.est_prefill_ms_per_tok)
            r.pos += len(piece)
            self.chunk_counts[len(piece)] += 1
            self.prefill_forwards += 1
            if r.pos >= len(r.prompt):                    # final chunk: first token
                r.last = greedy_token_id(logits[0, -1])
                r.committed = 1
                emit(r.rid, r.last)
            break

        # 3) drop finished requests (this also frees their cache)
        self.active = [r for r in self.active if r.committed < r.n_out]