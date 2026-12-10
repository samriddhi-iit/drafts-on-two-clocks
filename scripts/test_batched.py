"""Exactness + numerics check for the batched-decode variants. Run on the T4 BEFORE any timing."""
import copy, json, random, sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

import src.batched as B
from src.config import PREFILL_CHUNK, config_for_device
from src.engine import Req
from src.forward import greedy_continuation, ids_on_device, prefill_first_token, run_forward
from src.model_utils import load_target, load_tokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
cfg = config_for_device(device)
tok = load_tokenizer(cfg)
model = load_target(cfg, device)
ctx = SimpleNamespace(target=model, device=device, eos_id=tok.eos_token_id, max_active=8)
print("device", device, "| model", cfg.target_model, cfg.dtype)


def make_requests():
    rng = random.Random(7)
    lengths = [1, 37, 128, 129, 200, 5, 64, 300, 17, 90, 33, 260]
    outs = [3, 1, 5, 4, 2, 6, 3, 2, 4, 5, 8, 6]
    rs = [{"request_id": f"r{i}", "arrival_ms": 0,
           "prompt_ids": [rng.randint(1000, 5000) for _ in range(n)], "output_tokens": m}
          for i, (n, m) in enumerate(zip(lengths, outs))]
    pub = ROOT / "public-inputs.json"
    if pub.exists():   # real workload prompts: 4 steady (128) + 2 long (768)
        for r in json.loads(pub.read_text())["pressure"][:6]:
            rs.append({"request_id": "pub_" + r["request_id"], "arrival_ms": 0,
                       "prompt_ids": r["prompt_ids"], "output_tokens": 24})
    return rs


reqs = make_requests()
print("requests:", len(reqs), "(public prompts included)" if len(reqs) > 12 else "(public-inputs.json not found)")

# ---- 1) raw numerics: one batched decode vs the same decodes done alone ----
prompts = [r["prompt_ids"] for r in reqs if len(r["prompt_ids"]) >= 5][:8]
live = []
for p in prompts:
    first, cache = prefill_first_token(model, p, device, PREFILL_CHUNK)
    live.append(Req("x", p, 99, cache, pos=len(p), committed=1, last=first))
eng = B.BatchedEngine(ctx, "batchfix")
bl, _ = eng._batched_logits(live)
worst, same, margins = 0.0, 0, []
for b, r in enumerate(live):
    sl, _ = run_forward(model, ids_on_device([r.last], device), copy.deepcopy(r.cache))
    worst = max(worst, (sl[0, -1].float() - bl[b].float()).abs().max().item())
    same += int(sl[0, -1].argmax().item() == bl[b].argmax().item())
    t2 = bl[b].float().topk(2).values
    margins.append(round((t2[0] - t2[1]).item(), 3))
print(f"numerics: max |batched - single| logit diff = {worst:.4f}; argmax same {same}/{len(live)}")
print("          best-vs-second logit margins:", margins, "| guard MARGIN =", B.MARGIN)

# ---- 2) full engine runs vs the oracle ----
oracle = {r["request_id"]: greedy_continuation(model, r["prompt_ids"], r["output_tokens"], device, PREFILL_CHUNK)
          for r in reqs}


def run(variant, margin):
    B.MARGIN = margin
    got = {r["request_id"]: [] for r in reqs}

    def emit(rid, t):
        assert isinstance(t, int)
        got[rid].append(t)

    e = B.BatchedEngine(ctx, variant)
    e.step([dict(r) for r in reqs], emit)
    while e.has_work():
        e.step([], emit)
    bad = []
    for rid, want in oracle.items():
        if got[rid] != want:
            i = next((k for k, (a, b) in enumerate(zip(got[rid], want)) if a != b), min(len(got[rid]), len(want)))
            bad.append((rid, i))
    total = e.batched_tokens + e.fallback_tokens
    rate = (100.0 * e.fallback_tokens / total) if total else 0.0
    print(f"{variant:9s} margin={margin:<5} exact {len(reqs) - len(bad)}/{len(reqs)} "
          f"| skipped heads {e.skipped_heads} | batched tokens {e.batched_tokens}, fallback {e.fallback_tokens} ({rate:.0f}%), alone {e.single_tokens} "
          f"| batch sizes {dict(sorted(e.batch_sizes.items()))} | min margin {e.min_margin:.3f}")
    if bad:
        print("   first mismatch (request, token index):", bad[:6])


variants = sys.argv[1:] or ["batchfix", "batched"]      # e.g. python scripts/test_batched.py batchfix sarathi sarathidyn
for margin in (0.25, 0.0):      # guard on, then guard off (shows whether the guard is needed)
    for variant in variants:
        run(variant, margin)