"""Measure how far batched decode drifts from single-request decode, and what the guard costs.

The run follows the exact single-request trajectory (so it matches the oracle), but at every
decode step it ALSO does the batched forward and compares. For each (step, request) it records:
  diff   = max |batched logits - single logits|          (the numerical drift)
  margin = best-vs-second logit gap of the BATCHED logits (what the guard looks at)
  flip   = batched argmax != single argmax                (a wrong token if we had trusted it)
Then it reports, for several guard margins: the fallback rate (cost) and the flips the guard
would have MISSED (risk). Run on the T4. Takes a few minutes.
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
print("device", device, "| model", cfg.target_model, cfg.dtype)

RECORDS = []


class Calibrator(B.BatchedEngine):
    def _decode_all(self, decoding):
        if len(decoding) == 1:
            return super()._decode_all(decoding)
        bl, _ = self._batched_logits(decoding)            # caches untouched
        bl = bl.float()
        tokens = []
        for b, r in enumerate(decoding):                   # advance with the EXACT single path
            lg, r.cache = run_forward(self.model, ids_on_device([r.last], self.device), r.cache)
            sl = lg[0, -1].float()
            t2 = bl[b].topk(2).values
            RECORDS.append((
                (sl - bl[b]).abs().max().item(),
                (t2[0] - t2[1]).item(),
                greedy_token_id(bl[b]) != greedy_token_id(sl),
            ))
            tokens.append(greedy_token_id(lg[0, -1]))
        return tokens


def make_requests():
    rng = random.Random(11)
    rs = [{"request_id": f"r{i}", "arrival_ms": 0,
           "prompt_ids": [rng.randint(1000, 5000) for _ in range(n)], "output_tokens": 32}
          for i, n in enumerate([20, 90, 128, 200, 300, 50, 400, 150])]
    pub = ROOT / "public-inputs.json"
    if pub.exists():                                       # the real workload prompts
        for key in ("burst", "pressure"):
            for r in json.loads(pub.read_text())[key][:8]:
                rs.append({"request_id": f"{key[0]}_{r['request_id']}", "arrival_ms": 0,
                           "prompt_ids": r["prompt_ids"], "output_tokens": 32})
    return rs


def run_all(reqs):
    for i in range(0, len(reqs), 8):                       # 8 at a time = the real max batch
        eng = Calibrator(ctx, "batchfix")
        eng.step([dict(r) for r in reqs[i:i + 8]], lambda rid, t: None)
        while eng.has_work():
            eng.step([], lambda rid, t: None)


reqs = make_requests()
print("requests:", len(reqs))
run_all(reqs)

diffs = sorted(d for d, _, _ in RECORDS)
n = len(RECORDS)
q = lambda p: diffs[min(n - 1, int(p * n))]
print(f"\nsamples (batched decode rows compared): {n}")
print(f"drift |batched - single| logits: median {q(0.5):.4f}  p99 {q(0.99):.4f}  p99.9 {q(0.999):.4f}  max {diffs[-1]:.4f}")
flips = [(m, d) for d, m, f in RECORDS if f]
print(f"argmax flips if we trusted the batch blindly: {len(flips)}/{n}"
      + (f" (their batched margins: {sorted(round(m, 3) for m, _ in flips)})" if flips else ""))
print("\nguard margin | fallback rate (cost) | flips NOT caught (risk)")
for m in (0.0, 0.03, 0.05, 0.1, 0.15, 0.25, 0.5):
    fb = sum(1 for _, mg, _ in RECORDS if mg <= m)
    missed = sum(1 for _, mg, f in RECORDS if f and mg > m)
    print(f"   {m:<8} | {100.0 * fb / n:5.1f}%  ({fb}/{n})        | {missed}")
print(f"\nrule of thumb: pick a margin at least 4x the max drift ({4 * diffs[-1]:.3f}) and with 0 missed flips.")