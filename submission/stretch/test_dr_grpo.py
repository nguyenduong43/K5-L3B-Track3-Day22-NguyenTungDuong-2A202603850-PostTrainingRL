"""Hand-calculated unit tests for Bonus S4: Dr. GRPO vs GRPO vs DAPO.

Worked example 1 (Advantage - Difficulty bias):
- Group A (easy/hard, 1/4 right): rewards = [1.0, 0.0, 0.0, 0.0], mean = 0.25
  - Vanilla GRPO (sample std = 0.5): A_0 = (1 - 0.25) / (0.5 + 1e-4) ≈ +1.4997
  - Dr. GRPO (no std div):           A_0 = 1 - 0.25 = +0.75, others = -0.25
- Group B (medium, 2/4 right): rewards = [1.0, 1.0, 0.0, 0.0], mean = 0.50
  - Vanilla GRPO (sample std ≈ 0.5774): A_0 ≈ +0.8659  (< Group A!)
  - Dr. GRPO:                           A_0 = +0.50, others = -0.50

Worked example 2 (Loss aggregation - Length bias):
- Batch of N = 2 sequences, max_len = 4:
  - Seq 0 (short, 1 active token):  per_token = [-1.0],          mask = [1]
  - Seq 1 (long,  3 active tokens): per_token = [1.0, 1.0, 1.0, 5.0], mask = [1, 1, 1, 0]
- Vanilla GRPO: mean([-1.0/1, (1+1+1)/3]) = (-1.0 + 1.0) / 2 = 0.0
- DAPO (token-mean): (-1.0 + 1.0 + 1.0 + 1.0) / (1 + 3) = 2.0 / 4 = 0.5
- Dr. GRPO (constant denominator N * max_len = 2 * 4 = 8):
  (-1.0 + 1.0 + 1.0 + 1.0) / 8 = 2.0 / 8 = 0.25
"""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo import dr_grpo_aggregate_loss, dr_grpo_advantages


def test_dr_grpo_advantages_hand_calculation():
    adv_a = dr_grpo_advantages([1.0, 0.0, 0.0, 0.0], G=4)
    assert adv_a == pytest.approx([0.75, -0.25, -0.25, -0.25])

    adv_b = dr_grpo_advantages([1.0, 1.0, 0.0, 0.0], G=4)
    assert adv_b == pytest.approx([0.5, 0.5, -0.5, -0.5])

    # Matches group_advantages(..., scale="none")
    ref_a, _ = group_advantages([1.0, 0.0, 0.0, 0.0], G=4, scale="none")
    assert adv_a == pytest.approx(ref_a)


def test_dr_grpo_loss_aggregation_hand_calculation():
    tokens = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
    mask = [[1], [1, 1, 1, 0]]

    assert aggregate_loss(tokens, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(tokens, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(tokens, mask, max_len=4) == pytest.approx(0.25)
