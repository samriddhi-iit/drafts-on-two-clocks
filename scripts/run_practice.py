"""Practice driver: replays Burst and Pressure, writes results/practice.json."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import transformers

from src.config import config_for_device
from src.forward import greedy_continuation
from src.model_utils import load_target, load_tokenizer
from submission import make_engine


# ---------- inputs ----------
def build_ids(tok, w, topic: int, n: int) -> list[int]:
    recs = w["records"]
    text = w["common"] + " ".join(recs[topic:] + recs[:topic])
    ids = tok(text, add_special_tokens=False).input_ids
    return (ids * (n // len(ids) + 1))[:n]


def load_inputs(tok):
    w = json.loads((ROOT / "public-workloads.json").read_text())
    steady = {r["request_id"] for r in w["pressure"] if r.get("steady")}
    pre = ROOT / "public-inputs.json"
    if pre.exists():
        d = json.loads(pre.read_text())
        print("using public-inputs.json")
        return d["burst"], d["pressure"], steady
    print("public-inputs.json not found: building token ids myself")
    conv = lambda rows: [
        {"request_id": r["request_id"], "arrival_ms": r["arrival_ms"],
         "prompt_ids": build_ids(tok, w, r["topic"], r["prompt_tokens"]),
         "output_tokens": r["output_tokens"]}
        for r in rows
    ]
    return conv(w["burst"]), conv(w["pressure"]), steady


# ---------- replay ----------
def warmup(ctx, variant):
    eng = make_engine(ctx, variant)
    reqs = [
        {"request_id": "w0", "arrival_ms": 0, "prompt_ids": [17] * 32, "output_tokens": 3},
        {"request_id": "w1", "arrival_ms": 0, "prompt_ids": [21] * 160, "output_tokens": 3},
    ]
    eng.step(reqs, lambda rid, t: None)
    while eng.has_work():
        eng.step([], lambda rid, t: None)


def replay(ctx, variant, reqs, steady):
    """steady = set of ids for Pressure (others are held until the trigger), or None for Burst."""
    warmup(ctx, variant)
    if ctx.device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    eng = make_engine(ctx, variant)  # fresh state

    pending, held = [], []
    for i, r in enumerate(reqs):
        if steady is not None and r["request_id"] not in steady:
            held.append((i, r))
        else:
            pending.append((r["arrival_ms"], i, dict(r)))
    pending.sort(key=lambda x: (x[0], x[1]))

    commits = {r["request_id"]: [] for r in reqs}
    tokens = {r["request_id"]: [] for r in reqs}
    sched: dict[str, float] = {}
    total = sum(r["output_tokens"] for r in reqs)
    st = {"done": 0, "trigger": None, "per_step": {}}
    t0 = time.monotonic()
    now = lambda: (time.monotonic() - t0) * 1000.0

    def emit(rid, tok):
        t = now()  # timestamp INSIDE the callback
        assert isinstance(tok, int)
        st["per_step"][rid] = st["per_step"].get(rid, 0) + 1
        assert st["per_step"][rid] <= 8, "more than 8 commits in one step"
        commits[rid].append(t)
        tokens[rid].append(tok)
        st["done"] += 1
        if steady is not None and st["trigger"] is None and rid in steady and len(commits[rid]) == 4:
            st["trigger"] = t

    has_work = getattr(eng, "has_work", lambda: True)
    while st["done"] < total:
        if st["trigger"] is not None and held:
            for i, r in held:
                rr = dict(r)
                rr["arrival_ms"] = st["trigger"] + r["arrival_ms"]
                pending.append((rr["arrival_ms"], i, rr))
            held = []
            pending.sort(key=lambda x: (x[0], x[1]))
        t = now()
        due = []
        while pending and pending[0][0] <= t:
            due.append(pending.pop(0)[2])
        if not due and not has_work():
            if not pending:
                raise RuntimeError("idle with nothing pending (trigger never fired?)")
            time.sleep(max(0.0, min((pending[0][0] - now()) / 1000.0, 0.01)))
            continue
        for r in due:
            sched[r["request_id"]] = r["arrival_ms"]
        st["per_step"] = {}
        eng.step(due, emit)

    peak = torch.cuda.max_memory_allocated() / 2**20 if ctx.device == "cuda" else 0.0
    return {
        "peak_allocated_mib": peak,
        "token_ids": tokens,
        "scheduled_arrival_ms": sched,
        "commit_ms": commits,
    }


# ---------- metrics ----------
def p95(vals):
    s = sorted(vals)
    return s[math.ceil(0.95 * len(s)) - 1]  # nearest rank


def metrics(trial, steady, oracle):
    cm, sa = trial["commit_ms"], trial["scheduled_arrival_ms"]
    out = {
        "exact_fraction": sum(trial["token_ids"][r] == oracle[r] for r in oracle) / len(oracle),
        "makespan_ms": max(c[-1] for c in cm.values()),
        "p95_ttft_ms": p95([cm[r][0] - sa[r] for r in cm]),
        "peak_mib": trial["peak_allocated_mib"],
    }
    if steady:
        gaps = [max(b - a for a, b in zip(cm[r], cm[r][1:])) for r in steady]
        out["p95_worst_gap_ms"] = p95(gaps)
    return out


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/practice.json")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--variants", nargs="+", default=["baseline", "optimized", "ablation"])
    ap.add_argument("--workloads", nargs="+", default=["burst", "pressure"])
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = config_for_device(device)
    tok = load_tokenizer(cfg)
    model = load_target(cfg, device)
    ctx = SimpleNamespace(target=model, device=device, eos_id=tok.eos_token_id, max_active=8)
    burst, pressure, steady = load_inputs(tok)

    result = {
        "environment": {
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "target_revision": cfg.target_revision,
        },
        "workloads": {},
    }
    sets = {"burst": (burst, None), "pressure": (pressure, steady)}
    for wname in args.workloads:
        reqs, st = sets[wname]
        print(f"[{wname}] computing oracle...")
        oracle = {r["request_id"]: greedy_continuation(
            model, r["prompt_ids"], r["output_tokens"], device, None) for r in reqs}
        result["workloads"][wname] = {}
        for variant in args.variants:
            trials = []
            for k in range(args.trials):
                trials.append(replay(ctx, variant, reqs, st))
                m = metrics(trials[-1], st, oracle)
                print(f"[{wname}] {variant} trial {k + 1}:",
                      {a: round(b, 2) for a, b in m.items()})
            result["workloads"][wname][variant] = {"trials": trials}

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result))
    print("wrote", out)


if __name__ == "__main__":
    main()