"""Calibrate the exactness guard on the REAL optimized trajectory (cache pollution included).

Why: the earlier calibration compared one batched step against a single step on an EXACT cache.
In the real engine, every accepted batched token also writes slightly-off keys/values into that
request's cache, and later steps (even the 'recompute alone' fallback) read them. This script
keeps a shadow EXACT cache per request and measures what the real engine would get wrong.

For each batched decode row it records:
  drift       max |production-path logits - exact logits|
  b_margin    best-vs-second gap of the batched logits (what the guard looks at)
  flip_batch  batched argmax  != exact argmax     (wrong token if we TRUST the batch)
  flip_alone  recompute-alone (on the polluted cache) argmax != exact argmax  (wrong if we FALL BACK)
Then for each guard margin M: fallback rate, and how many tokens would still be wrong.
Run on the pinned T4 environment. Takes a few minutes.
"""
import copy, json, random, sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

import src.batched as B
from src.config import config_for_device
from src.forward import ids_on_device, run_forward
from src.greedy import greedy_token_id
from src.model_utils import load_target, load_tokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
cfg = config_for_device(device)
tok = load_tokenizer(cfg)
model = load_target(cfg, device)
ctx = SimpleNamespace(target=model, device=device, eos_id=tok.eos_token_id, max_active=8)
print("device", device, "| model", cfg.target_model, cfg.dtype, "| torch", torch.__version__)

RECORDS = []


class Shadow(B.BatchedEngine):
    """Production batched path (guard OFF so every row is batched) + an exact shadow cache."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.shadow = {}

    def _decode_all(self, decoding):
        if len(decoding) == 1:
            r = decoding[0]
            self.shadow.setdefault(r.rid, copy.deepcopy(r.cache))
            lg, r.cache = run_forward(self.model, ids_on_device([r.last], self.device), r.cache)
            sl, self.shadow[r.rid] = run_forward(self.model, ids_on_device([r.last], self.device), self.shadow[r.rid])
            return [greedy_token_id(lg[0, -1])]
        for r in decoding:                                   # shadow starts as an exact copy at first decode
            self.shadow.setdefault(r.rid, copy.deepcopy(r.cache))
        bl, bcache = self._batched_logits(decoding)
        bl = bl.float()
        tokens = []
        for b, r in enumerate(decoding):
            # exact logits for this input token, on the exact shadow cache
            el, self.shadow[r.rid] = run_forward(self.model, ids_on_device([r.last], self.device), self.shadow[r.rid])
            el = el[0, -1].float()
            # what 'recompute alone' would give on the (possibly polluted) production cache
            al, _ = run_forward(self.model, ids_on_device([r.last], self.device), copy.deepcopy(r.cache))
            al = al[0, -1].float()
            t2 = bl[b].topk(2).values
            RECORDS.append(((bl[b] - el).abs().max().item(), (t2[0] - t2[1]).item(),
                            greedy_token_id(bl[b]) != greedy_token_id(el),
                            greedy_token_id(al) != greedy_token_id(el)))
            for li in range(len(bcache.layers)):             # production: always keep the batched KV (pollution)
                bl_ = bcache.layers[li]
                r.cache.update(bl_.keys[b:b + 1, :, -1:, :], bl_.values[b:b + 1, :, -1:, :], li)
            tokens.append(greedy_token_id(bl[b]))
        return tokens


def make_requests():
    rng = random.Random(21)
    rs = [{"request_id": f"r{i}", "arrival_ms": 0,
           "prompt_ids": [rng.randint(1000, 5000) for _ in range(n)], "output_tokens": 48}
          for i, n in enumerate([20, 90, 128, 200, 300, 50, 400, 150])]
    pub = ROOT / "public-inputs.json"
    if pub.exists():
        for key in ("burst", "pressure"):
            for r in json.loads(pub.read_text())[key][:8]:
                rs.append({"request_id": f"{key[0]}_{r['request_id']}", "arrival_ms": 0,
                           "prompt_ids": r["prompt_ids"], "output_tokens": 48})
    return rs


reqs = make_requests()
print("requests:", len(reqs))
for i in range(0, len(reqs), 8):
    eng = Shadow(ctx, "batchfix")
    eng.step([dict(r) for r in reqs[i:i + 8]], lambda rid, t: None)
    while eng.has_work():
        eng.step([], lambda rid, t: None)

n = len(RECORDS)
drifts = sorted(d for d, *_ in RECORDS)
q = lambda p: drifts[min(n - 1, int(p * n))]
print(f"\nsamples: {n}")
print(f"drift vs EXACT logits (cache pollution included): median {q(0.5):.4f}  p99 {q(0.99):.4f}  max {drifts[-1]:.4f}")
print(f"wrong tokens if the batch is trusted blindly: {sum(f for _, _, f, _ in RECORDS)}/{n}")
print("\nguard margin M | fallback rate | wrong tokens left (batched rows above M + alone rows at/below M)")
for m in (0.0, 0.05, 0.1, 0.25, 0.5, 1.0):
    fb = sum(1 for _, mg, _, _ in RECORDS if mg <= m)
    wrong = sum((fa if mg <= m else fb_) for _, mg, fb_, fa in RECORDS)
    print(f"   {m:<6}      | {100.0 * fb / n:5.1f}%        | {wrong}")
print("\nA row 'falling back' is recomputed alone, but on a cache that may hold earlier batched entries,")
print("so wrong tokens can remain even at large M. Zero everywhere is what you want to see.")"""Calibrate the exactness guard on the REAL optimized trajectory (cache pollution included).

Why: the earlier calibration compared one batched step against a single step on an EXACT cache.
In the real engine, every accepted batched token also writes slightly-off keys/values into that
request's cache, and later steps (even the 'recompute alone' fallback) read them. This script
keeps a shadow EXACT cache per request and measures what the real engine would get wrong.

For each batched decode row it records:
  drift       max |production-path logits - exact logits|
  b_margin    best-vs-second gap of the batched logits (what the guard looks at)
  flip_batch  batched argmax  != exact argmax     (wrong token if we TRUST the batch)
  flip_alone  recompute-alone (on the polluted cache) argmax != exact argmax  (wrong if we FALL BACK)
Then for each guard margin M: fallback rate, and how many tokens would still be wrong.
Run on the pinned T4 environment. Takes a few minutes.
"""
import copy, json, random, sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

import src.batched as B
from src.config import config_for_device
from src.forward import ids_on_device, run_forward
from src.greedy import greedy_token_id
from src.model_utils import load_target, load_tokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
cfg = config_for_device(device)
tok = load_tokenizer(cfg)
model = load_target(cfg, device)
ctx = SimpleNamespace(target=model, device=device, eos_id=tok.eos_token_id, max_active=8)
print("device", device, "| model", cfg.target_model, cfg.dtype, "| torch", torch.__version__)

RECORDS = []


class Shadow(B.BatchedEngine):
    """Production batched path (guard OFF so every row is batched) + an exact shadow cache."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.shadow = {}

    def _decode_all(self, decoding):
        if len(decoding) == 1:
            r = decoding[0]
            self.shadow.setdefault(r.rid, copy.deepcopy(r.cache))
            lg, r.cache = run_forward(self.model, ids_on_device([r.last], self.device), r.cache)
            sl, self.shadow[r.rid] = run_forward(self.model, ids_on_device([r.last], self.device), self.shadow[r.rid])
            return [greedy_token_id(lg[0, -1])]
        for r in decoding:                                   # shadow starts as an exact copy at first decode
            self.shadow.setdefault(r.rid, copy.deepcopy(r.cache))
        bl, bcache = self._batched_logits(decoding)
        bl = bl.float()
        tokens = []
        for b, r in enumerate(decoding):
            # exact logits for this input token, on the exact shadow cache
            el, self.shadow[r.rid] = run_forward(self.model, ids_on_device([r.last], self.device), self.shadow[r.rid])
            el = el[0, -1].float()
            # what 'recompute alone' would give on the (possibly polluted) production cache
            al, _ = run_forward(self.model, ids_on_device([r.last], self.device), copy.deepcopy(r.cache))
            al = al[0, -1].float()
            t2 = bl[b].topk(2).values
            RECORDS.append(((bl[b] - el).abs().max().item(), (t2[0] - t2[1]).item(),
                            greedy_token_id(bl[b]) != greedy_token_id(el),
                            greedy_token_id(al) != greedy_token_id(el)))
            for li in range(len(bcache.layers)):             # production: always keep the batched KV (pollution)
                bl_ = bcache.layers[li]
                r.cache.update(bl_.keys[b:b + 1, :, -1:, :], bl_.values[b:b + 1, :, -1:, :], li)
            tokens.append(greedy_token_id(bl[b]))
        return tokens


def make_requests():
    rng = random.Random(21)
    rs = [{"request_id": f"r{i}", "arrival_ms": 0,
           "prompt_ids": [rng.randint(1000, 5000) for _ in range(n)], "output_tokens": 48}
          for i, n in enumerate([20, 90, 128, 200, 300, 50, 400, 150])]
    pub = ROOT / "public-inputs.json"
    if pub.exists():
        for key in ("burst", "pressure"):
            for r in json.loads(pub.read_text())[key][:8]:
                rs.append({"request_id": f"{key[0]}_{r['request_id']}", "arrival_ms": 0,
                           "prompt_ids": r["prompt_ids"], "output_tokens": 48})
    return rs


reqs = make_requests()
print("requests:", len(reqs))
for i in range(0, len(reqs), 8):
    eng = Shadow(ctx, "batchfix")
    eng.step([dict(r) for r in reqs[i:i + 8]], lambda rid, t: None)
    while eng.has_work():
        eng.step([], lambda rid, t: None)

n = len(RECORDS)
drifts = sorted(d for d, *_ in RECORDS)
q = lambda p: drifts[min(n - 1, int(p * n))]
print(f"\nsamples: {n}")
print(f"drift vs EXACT logits (cache pollution included): median {q(0.5):.4f}  p99 {q(0.99):.4f}  max {drifts[-1]:.4f}")
print(f"wrong tokens if the batch is trusted blindly: {sum(f for _, _, f, _ in RECORDS)}/{n}")
print("\nguard margin M | fallback rate | wrong tokens left (batched rows above M + alone rows at/below M)")
for m in (0.0, 0.05, 0.1, 0.25, 0.5, 1.0):
    fb = sum(1 for _, mg, _, _ in RECORDS if mg <= m)
    wrong = sum((fa if mg <= m else fb_) for _, mg, fb_, fa in RECORDS)
    print(f"   {m:<6}      | {100.0 * fb / n:5.1f}%        | {wrong}")
print("\nA row 'falling back' is recomputed alone, but on a cache that may hold earlier batched entries,")
print("so wrong tokens can remain even at large M. Zero everywhere is what you want to see.")