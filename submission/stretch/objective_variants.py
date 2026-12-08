"""Stretch S4: Objective variants (Dr. GRPO and sequence-level importance sampling)."""

import math


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Compute Dr. GRPO advantages without std division: A_i = r_i - mean(group).

    Hand-worked example:
        rewards = [1.0, 0.0, 0.0, 1.0], G = 4 -> mean = 0.5 -> [0.5, -0.5, -0.5, 0.5].
    """
    if type(G) is not int or G <= 0 or len(rewards) % G != 0:
        raise ValueError("G phải là int dương và len(rewards) chia hết cho G.")
    if not rewards:
        return []
    advs: list[float] = []
    for start in range(0, len(rewards), G):
        group = rewards[start : start + G]
        mean = math.fsum(group) / G
        advs.extend(r - mean for r in group)
    return advs


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Aggregate Dr. GRPO loss normalized by fixed constant (B * max_len).

    Hand-worked example:
        per_token = [[-1.0], [1.0, 1.0, 1.0]], mask = [[1], [1, 1, 1]], max_len = 4
        -> sum of kept losses = 2.0, B * max_len = 2 * 4 = 8 -> loss = 2.0 / 8 = 0.25.
    """
    if type(max_len) is not int or max_len <= 0:
        raise ValueError("max_len phải là int dương.")
    if len(per_token) != len(mask):
        raise ValueError("per_token và mask phải cùng độ dài.")
    if not per_token:
        return 0.0
    total_loss = 0.0
    for losses, flags in zip(per_token, mask):
        if len(losses) != len(flags):
            raise ValueError("Hàng loss và mask phải cùng độ dài.")
        total_loss += math.fsum(v for v, m in zip(losses, flags) if m == 1)
    return total_loss / (len(per_token) * max_len)


def seq_clipped_loss(
    log_ratios: list[float],
    mask: list[int],
    adv: float,
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> float:
    """Compute sequence-level importance sampling surrogate loss (GSPO-style).

    Uses geometric mean of token ratios over masked tokens:
        seq_ratio = exp(mean(log_ratio_t for t where mask_t == 1))
        loss = -min(seq_ratio * adv, clip(seq_ratio, 1 - eps_low, 1 + eps_high) * adv)

    Hand-worked example:
        log_ratios = [0.0, ln(1.44)], mask = [1, 1], adv = 1.0, eps_low = 0.2, eps_high = 0.2
        -> mean_log_ratio = 0.5 * ln(1.44) -> seq_ratio = sqrt(1.44) = 1.2 -> loss = -1.2.
    """
    if len(log_ratios) != len(mask):
        raise ValueError("log_ratios và mask phải cùng độ dài.")
    if eps_high is None:
        eps_high = eps_low
    kept = [lr for lr, m in zip(log_ratios, mask) if m == 1]
    if not kept:
        return 0.0
    seq_ratio = math.exp(math.fsum(kept) / len(kept))
    clipped = min(max(seq_ratio, 1.0 - eps_low), 1.0 + eps_high)
    return -min(seq_ratio * adv, clipped * adv)
