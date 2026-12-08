"""Bonus S4: Dr. GRPO (Done Right GRPO) objective variant with hand-worked example.

Dr. GRPO (Liu et al., 2025) fixes two biases in vanilla GRPO:
1. Difficulty bias: removes group standard deviation division (`A_i = r_i - mean(r_group)`),
   preventing low-variance prompts (mostly right or mostly wrong) from receiving oversized updates.
2. Length bias: replaces per-sequence length averaging (`1 / |o_i|`) with a fixed constant
   denominator (`1 / (N * L_max)`), so incorrect long responses do not get diluted gradients
   relative to short responses.
"""

import math


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Unbiased group advantage without std normalization: A_i = r_i - mean(r_g)."""
    if not isinstance(rewards, list) or not isinstance(G, int) or isinstance(G, bool) or G < 1:
        raise ValueError("Invalid rewards or G.")
    if len(rewards) % G != 0:
        raise ValueError("len(rewards) must be divisible by G.")
    if not rewards:
        return []
    out: list[float] = []
    for start in range(0, len(rewards), G):
        group = [float(r) for r in rewards[start:start + G]]
        if not all(math.isfinite(x) for x in group):
            raise ValueError("Rewards must be finite.")
        mean_g = sum(group) / G
        out.extend(r - mean_g for r in group)
    return out


def dr_grpo_aggregate_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Aggregate masked token losses by fixed constant denominator N * max_len."""
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len < 1:
        raise ValueError("max_len must be a positive int.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must have equal length.")
    if not per_token:
        return 0.0
    total = 0.0
    for row_loss, row_mask in zip(per_token, mask):
        if len(row_loss) != len(row_mask):
            raise ValueError("Row length mismatch.")
        for val, m in zip(row_loss, row_mask):
            if m not in (0, 1) or isinstance(m, bool):
                raise ValueError("Mask must be 0 or 1.")
            if m == 1:
                total += float(val)
    return float(total / (len(per_token) * max_len))
