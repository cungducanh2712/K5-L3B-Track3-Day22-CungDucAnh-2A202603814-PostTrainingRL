"""Unit tests with hand-worked examples for S4 objective variants."""

import math

import pytest

from submission.stretch.objective_variants import (
    dr_grpo_advantages,
    dr_grpo_loss,
    seq_clipped_loss,
)


def test_dr_grpo_advantages_hand_worked():
    assert dr_grpo_advantages([1.0, 0.0, 0.0, 1.0], G=4) == pytest.approx([0.5, -0.5, -0.5, 0.5])
    assert dr_grpo_advantages([1.0, 1.0, 1.0, 1.0], G=4) == pytest.approx([0.0, 0.0, 0.0, 0.0])


def test_dr_grpo_loss_hand_worked():
    per_token = [[-1.0], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]
    assert dr_grpo_loss(per_token, mask, max_len=4) == pytest.approx(0.25)


def test_seq_clipped_loss_hand_worked():
    # Geometric mean of [1.0, 1.44] is 1.2 (within [0.8, 1.2]).
    loss_boundary = seq_clipped_loss([0.0, math.log(1.44)], [1, 1], adv=1.0, eps_low=0.2)
    assert loss_boundary == pytest.approx(-1.2)

    # Geometric mean of [1.44, 1.44] is 1.44 -> clipped to 1.2 for positive adv.
    loss_clipped_pos = seq_clipped_loss([math.log(1.44), math.log(1.44)], [1, 1], adv=1.0, eps_low=0.2)
    assert loss_clipped_pos == pytest.approx(-1.2)

    # Geometric mean of [0.64, 0.64] is 0.64 -> clipped to 0.8 for negative adv -> -min(-0.64, -0.8) = 0.8.
    loss_clipped_neg = seq_clipped_loss([math.log(0.64), math.log(0.64)], [1, 1], adv=-1.0, eps_low=0.2)
    assert loss_clipped_neg == pytest.approx(0.8)
