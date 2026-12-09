import random
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from src.config import PREFILL_CHUNK, config_for_device
from src.forward import greedy_continuation
from src.model_utils import load_target, load_tokenizer
from submission import make_engine

device = "cuda" if torch.cuda.is_available() else "cpu"
cfg = config_for_device(device)
tok = load_tokenizer(cfg)
model = load_target(cfg, device)
ctx = SimpleNamespace(target=model, device=device, eos_id=tok.eos_token_id, max_active=8)

rng = random.Random(0)
lengths = [1, 37, 128, 129, 200, 5, 64, 300, 17, 90]
outs = [3, 1, 5, 4, 2, 6, 3, 2, 4, 5]
reqs = [
    {"request_id": f"r{i}", "arrival_ms": 0,
     "prompt_ids": [rng.randint(1000, 5000) for _ in range(n)],
     "output_tokens": m}
    for i, (n, m) in enumerate(zip(lengths, outs))
]

got = {r["request_id"]: [] for r in reqs}
def emit(rid, t):
    assert isinstance(t, int)
    got[rid].append(t)

eng = make_engine(ctx, "optimized")
eng.step(reqs, emit)
while eng.has_work():
    eng.step([], emit)

ok = 0
for r in reqs:
    want = greedy_continuation(model, r["prompt_ids"], r["output_tokens"], device, PREFILL_CHUNK)
    same = got[r["request_id"]] == want
    ok += same
    print(r["request_id"], len(r["prompt_ids"]), "OK" if same else f"MISMATCH {got[r['request_id']]} vs {want}")
print(f"{ok}/{len(reqs)} requests exact")

print("chunk sizes used:", dict(eng.chunk_counts))
print("prefill forwards:", eng.prefill_forwards, "decode forwards:", eng.decode_forwards)
print("est decode ms:", round(eng.est_decode_ms, 1), "prefill ms/token:", round(eng.est_prefill_ms_per_tok, 3))