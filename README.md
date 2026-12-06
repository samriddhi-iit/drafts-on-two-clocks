# Drafts on Two Clocks

Baseline inference engine (in progress). Kit spec: `problem-statement.md`, scoring: `evaluation.md`.

## Environment

**CPU / tokenizer only**

```bash
python -m pip install -r benchmark/requirements.txt
# install a CPU torch from https://pytorch.org if you do not have one
python scripts/check_env.py
```

**Scored GPU (Colab T4)**

Runtime → Change runtime type → T4 GPU, then:

```bash
python benchmark/setup_t4.py
python scripts/check_env.py
nvidia-smi
```

`check_env.py` should print `cuda_available True` and a T4 name before you time anything.

## Layout

- `src/config.py` — model name, revision, dtype (CUDA 1.5B FP16 vs CPU 0.5B float32)
- `src/model_utils.py` — load tokenizer and target
- `submission.py` — judge adapter (engine comes in a later stage)
- `benchmark/` — kit scripts; do not change unless needed

## Toy prefill / decode (Stage 2)

Needs torch and a download of the CPU 0.5B or CUDA 1.5B weights:

```bash
python scripts/toy_prefill_decode.py
```

Compares `model.generate(do_sample=False)`, one-shot prefill, and 128-token chunked prefill.

Practice replay command will be added in Stage 4.
