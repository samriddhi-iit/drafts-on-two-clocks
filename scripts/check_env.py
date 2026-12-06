"""Print GPU / torch status. Does not download a model."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    print("python", sys.version.split()[0])

    try:
        print(subprocess.check_output(["nvidia-smi", "-L"], text=True).strip())
        print(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip())
    except FileNotFoundError:
        print("nvidia-smi: not found")
    except subprocess.CalledProcessError as exc:
        print("nvidia-smi failed:", exc)

    try:
        import torch
        import transformers
    except ImportError as exc:
        print("missing package:", exc)
        print("CPU:  python -m pip install -r benchmark/requirements.txt")
        print("      then install torch from https://pytorch.org")
        print("T4:   python benchmark/setup_t4.py")
        return

    print("torch", torch.__version__)
    print("transformers", transformers.__version__)
    print("cuda_available", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0))
        x = torch.tensor([1], device="cuda")
        print("cuda_add", (x + 1).item())

    from src.config import config_for_device

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = config_for_device(device)
    print("device", device)
    print("target_model", cfg.target_model)
    print("target_revision", cfg.target_revision)
    print("dtype", cfg.dtype)


if __name__ == "__main__":
    main()
