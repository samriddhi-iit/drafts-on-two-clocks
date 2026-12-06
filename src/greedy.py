from __future__ import annotations

import torch


def greedy_token_id(logits_row: torch.Tensor) -> int:
    """Lowest vocab id among positions that share the max logit. Host Python int."""
    max_val = logits_row.max()
    # Mask argmax: first True is the smallest index. Do not argmax the logits.
    return int((logits_row == max_val).to(torch.int64).argmax().item())
