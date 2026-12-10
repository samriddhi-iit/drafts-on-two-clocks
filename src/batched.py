"""Batched decode: all decoding requests share ONE forward pass.

Variants (all keep the existing engine untouched):
  "batchfix"   batched decode + fixed 128-token prefill chunks   (isolates batching)
  "batchfix64" same with fixed 64-token chunks (any number works)
  "batched"    batched decode + time-budget chunk rule (BATCH_TARGET_MS)
  "batched150" same, with a 150 ms step budget (any number works)
  "fastnobatch" the ablation of "fast": identical, but every decode runs alone (batching OFF)
  "fast"       my best version: batchfix + skip the output layer on non-final prefill
               chunks (their logits are never used, and the KV cache does not depend on
               them, so outputs cannot change). "fast64" = same with 64-token chunks.
  "sarathi"    batched decode + Sarathi-Serve style TOKEN budget (128): each step's
               prefill chunk = budget - number of decoding requests
  "sarathi256" same with a 256-token budget; "sarathidyn" uses the paper's
               large-to-small chunk schedule (256,192,128,64 as a prompt progresses)

Exactness guard: a batched forward does the same math in a different order, and
in FP16 that can flip a near-tie. So after the batched forward we look at the
gap between the best and second-best logit. If the gap is small (<= MARGIN) we
throw the batched result away for that request and recompute the token alone,
from the untouched per-request cache, exactly like the baseline does.
Prefill is never batched: it is identical to the baseline.
"""
from __future__ import annotations

import time
from collections import Counter

import torch
from transformers import DynamicCache

from src.engine import EMA, Engine, Req, choose_chunk_size
from src.forward import ids_on_device, new_cache, run_forward
from src.greedy import greedy_token_id

BATCH_TARGET_MS = 200.0   # step budget for plain "batched" (a guess: the sweep decides)
MARGIN = 0.25             # logit gap (in logit units) at or below which we recompute alone


def prefill_variant(variant: str) -> str:
    """Map a batched variant name to the chunk rule choose_chunk_size understands."""
    if variant.startswith("sarathi"):                    # chunk rule handled by sarathi_chunk()
        return "fixed128"
    if variant.startswith("fast"):                       # "fast" = 128, "fast64" = 64
        rest = variant[len("fast"):].replace("nobatch", "")
        return "fixed" + (rest or "128")
    if variant.startswith("batchfix"):                   # "batchfix" = 128, "batchfix64" = 64
        return "fixed" + (variant[len("batchfix"):] or "128")
    if variant == "batched":
        return f"budget{int(BATCH_TARGET_MS)}"
    return "budget" + variant[len("batched"):]          # "batched150" -> "budget150"


# ---- Sarathi-Serve style rule (token budget; see Agrawal et al., OSDI 2024) ----
SARATHI_BUDGET = 128                       # tokens per iteration: decodes cost 1 each, the rest goes to prefill
MIN_CHUNK = 32                             # never starve prefill
MIN_TAIL = 32                              # never leave a tiny last piece
DYN_SCHEDULE = (256, 192, 128, 64)         # large -> small as a prompt progresses (like the paper's dynamic mode)
DYN_TOKENS_PER_STAGE = 192                 # ceil(768 / 4 stages)


def parse_sarathi(variant: str):
    """'sarathi' -> (128, False); 'sarathi256' -> (256, False); 'sarathidyn' -> (None, True)."""
    rest = variant[len("sarathi"):]
    if rest == "dyn":
        return None, True
    return (int(rest) if rest else SARATHI_BUDGET), False


def sarathi_chunk(budget, dynamic: bool, pos: int, n_decoding: int, remaining: int) -> int:
    """Prefill chunk = token budget minus the decodes in this iteration, in multiples of 32."""
    if dynamic:
        budget = DYN_SCHEDULE[min(pos // DYN_TOKENS_PER_STAGE, len(DYN_SCHEDULE) - 1)]
    size = max(MIN_CHUNK, ((budget - n_decoding) // 32) * 32)
    size = min(size, remaining)
    if 0 < remaining - size < MIN_TAIL:
        size = remaining
    return size


class BatchedEngine(Engine):
    def __init__(self, context, variant: str):
        super().__init__(context, prefill_variant(variant))
        self.name = variant
        self.no_batch = variant.endswith("nobatch")       # ablation: same engine, decode batching OFF
        self.skip_head = variant.startswith("fast")       # skip lm_head on non-final prefill chunks
        self.sarathi = variant.startswith("sarathi")
        if self.sarathi:
            self.sarathi_budget, self.sarathi_dynamic = parse_sarathi(variant)
        self.batch_sizes = Counter()      # batch size -> number of batched forwards
        self.batched_tokens = 0           # tokens kept from the batched forward
        self.fallback_tokens = 0          # tokens recomputed alone (small margin)
        self.single_tokens = 0            # batch of one: just the baseline path
        self.min_margin = float("inf")
        self.skipped_heads = 0            # prefill chunks that skipped the output layer

    # ---- batched forward -------------------------------------------------
    def _batched_logits(self, decoding):
        """One forward for every request in `decoding`. Does not touch their caches.

        Left-pads each request's KV to the longest one, masks the padding, and
        gives every request its true position. Returns (logits [B, V], batch_cache).
        """
        model, dev = self.model, self.device
        B = len(decoding)
        lens = [r.cache.get_seq_length() for r in decoding]
        lmax = max(lens)
        cache = DynamicCache(config=model.config)
        for li in range(len(decoding[0].cache.layers)):
            ref = decoding[0].cache.layers[li].keys
            k = ref.new_zeros(B, ref.shape[1], lmax, ref.shape[3])
            v = ref.new_zeros(B, ref.shape[1], lmax, ref.shape[3])
            for b, r in enumerate(decoding):
                layer = r.cache.layers[li]
                k[b, :, lmax - lens[b]:] = layer.keys
                v[b, :, lmax - lens[b]:] = layer.values
            cache.update(k, v, li)
        lens_t = torch.tensor(lens, device=dev)
        # attention mask over [padding | real past | new token]; 1 = may attend
        mask = (torch.arange(lmax + 1, device=dev)[None, :] >= (lmax - lens_t)[:, None]).long()
        ids = torch.tensor([[r.last] for r in decoding], dtype=torch.long, device=dev)
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=mask, position_ids=lens_t[:, None],
                        past_key_values=cache, use_cache=True)
        return out.logits[:, -1], cache

    def _decode_all(self, decoding):
        """Return one token per request, in the same order as `decoding`."""
        if len(decoding) == 1 or self.no_batch:                  # nothing to batch (or batching disabled)
            tokens = []
            for r in decoding:
                logits, r.cache = run_forward(self.model, ids_on_device([r.last], self.device), r.cache)
                tokens.append(greedy_token_id(logits[0, -1]))
                self.single_tokens += 1
                self.decode_forwards += 1
            return tokens

        logits, bcache = self._batched_logits(decoding)
        self.batch_sizes[len(decoding)] += 1
        self.decode_forwards += 1
        top = logits.float().topk(2, dim=-1)
        vals, idx = top.values.cpu().tolist(), top.indices[:, 0].cpu().tolist()   # one sync

        tokens = []
        for b, r in enumerate(decoding):
            margin = vals[b][0] - vals[b][1]
            self.min_margin = min(self.min_margin, margin)
            if margin > MARGIN:                                  # clear winner: keep it
                for li in range(len(bcache.layers)):             # append this token's KV
                    bl = bcache.layers[li]
                    r.cache.update(bl.keys[b:b + 1, :, -1:, :], bl.values[b:b + 1, :, -1:, :], li)
                tokens.append(int(idx[b]))
                self.batched_tokens += 1
            else:                                                # too close: redo alone
                lg, r.cache = run_forward(self.model, ids_on_device([r.last], self.device), r.cache)
                tokens.append(greedy_token_id(lg[0, -1]))
                self.fallback_tokens += 1
                self.decode_forwards += 1
        return tokens

    # ---- one scheduling step (same order as the baseline) ------------------
    def step(self, arrivals, emit) -> None:
        for a in arrivals:
            self.queue.append(a)
        while self.queue and len(self.active) < self.max_active:
            a = self.queue.popleft()
            self.active.append(Req(str(a["request_id"]), list(a["prompt_ids"]),
                                   int(a["output_tokens"]), new_cache(self.model)))

        decoding = [r for r in self.active if r.decoding]

        # 1) ONE decode forward for everyone who is decoding
        if decoding:
            t0 = time.perf_counter()
            tokens = self._decode_all(decoding)                  # includes a host sync
            ms = (time.perf_counter() - t0) * 1000.0
            self.est_decode_ms += EMA * (ms - self.est_decode_ms)   # cost of the WHOLE decode phase
            for r, tok in zip(decoding, tokens):
                r.last = tok
                r.committed += 1
                emit(r.rid, tok)

        # 2) one prefill chunk for the oldest request still reading its prompt
        for r in self.active:
            if r.decoding:
                continue
            # the decode phase is now one lump, so it counts as "1 decoding unit"
            if self.sarathi:
                size = sarathi_chunk(self.sarathi_budget, self.sarathi_dynamic, r.pos,
                                     len(decoding), len(r.prompt) - r.pos)
            else:
                size = choose_chunk_size(self.variant, 1 if decoding else 0,
                                         len(r.prompt) - r.pos,
                                         self.est_decode_ms, self.est_prefill_ms_per_tok)
            piece = r.prompt[r.pos: r.pos + size]
            t0 = time.perf_counter()
            if self.skip_head and r.pos + len(piece) < len(r.prompt):
                # non-final chunk: nobody reads its logits, so skip the output layer
                # (logits_to_keep=1 slices AFTER the decoder layers; the KV cache is unaffected)
                with torch.no_grad():
                    self.model(input_ids=ids_on_device(piece, self.device),
                               past_key_values=r.cache, use_cache=True, logits_to_keep=1)
                logits = None
                self.skipped_heads += 1
            else:
                logits, r.cache = run_forward(self.model, ids_on_device(piece, self.device), r.cache)
            if self.adaptive:
                self._sync()
                per_tok = (time.perf_counter() - t0) * 1000.0 / len(piece)
                self.est_prefill_ms_per_tok += EMA * (per_tok - self.est_prefill_ms_per_tok)
            r.pos += len(piece)
            self.chunk_counts[len(piece)] += 1
            self.prefill_forwards += 1
            if r.pos >= len(r.prompt):
                r.last = greedy_token_id(logits[0, -1])
                r.committed = 1
                emit(r.rid, r.last)
            break

        # 3) drop finished requests
        self.active = [r for r in self.active if r.committed < r.n_out]