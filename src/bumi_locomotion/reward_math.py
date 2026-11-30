"""Pure reward-shaping helpers shared by training and regression tests.

This module deliberately depends only on PyTorch.  Keeping the core shaping
math outside Isaac Lab lets us test the anti-reward-hacking invariants without
starting a simulator.
"""

from __future__ import annotations

import torch


def normalized_exp_progress(actual: torch.Tensor, command: torch.Tensor, std: float) -> torch.Tensor:
    """Return command progress in ``[0, 1]`` with zero reward at zero motion.

    A conventional exponential tracking reward gives a large positive value to
    a stationary robot whenever commands are modest.  Subtracting that exact
    stationary baseline preserves a smooth gradient toward the command while
    making ``actual == 0`` score exactly zero and perfect tracking score one.
    Moving opposite to the command is clamped to zero rather than rewarded.
    """
    error_score = torch.exp(-torch.square(actual - command) / (std * std))
    stationary_score = torch.exp(-torch.square(command) / (std * std))
    progress = (error_score - stationary_score) / (1.0 - stationary_score).clamp_min(1.0e-6)
    return torch.clamp(progress, 0.0, 1.0)


def normalized_exp_vector_progress(actual: torch.Tensor, command: torch.Tensor, std: float) -> torch.Tensor:
    """Vector tracking progress in ``[0, 1]`` with a zero-motion baseline.

    Unlike applying :func:`normalized_exp_progress` to speed magnitudes, this
    keeps the sign and direction of every component.  For Bumi's body-frame
    ``[vx, vy]`` command, sideways drift therefore reduces the score even when
    forward speed happens to have the requested magnitude.
    """
    error = torch.sum(torch.square(actual - command), dim=-1)
    stationary_error = torch.sum(torch.square(command), dim=-1)
    error_score = torch.exp(-error / (std * std))
    stationary_score = torch.exp(-stationary_error / (std * std))
    progress = (error_score - stationary_score) / (1.0 - stationary_score).clamp_min(1.0e-6)
    return torch.clamp(progress, 0.0, 1.0)


def gait_phase_masks(phase: torch.Tensor, double_support_half_width: float = 0.06):
    """Return double-support, left-stance and right-stance phase masks.

    ``phase`` is expressed in cycles in ``[0, 1)``.  Double support is allowed
    only around the two leg-exchange boundaries at phase 0.0 and 0.5.
    """
    half_phase = torch.remainder(phase, 0.5)
    distance_to_exchange = torch.minimum(half_phase, 0.5 - half_phase)
    double_support = distance_to_exchange <= double_support_half_width
    left_stance = (~double_support) & (phase < 0.5)
    right_stance = (~double_support) & (phase >= 0.5)
    return double_support, left_stance, right_stance


def scheduled_contact_score(
    left_contact_probability: torch.Tensor,
    right_contact_probability: torch.Tensor,
    phase: torch.Tensor,
    double_support_half_width: float = 0.06,
) -> torch.Tensor:
    """Probability of the *complete* desired contact state for this phase.

    Products are intentional: during single support, both the stance-foot
    contact and swing-foot non-contact must be true.  Averaging two Boolean
    matches would give double support 50% credit and enables the standing gait
    exploit that this project previously observed.
    """
    double_support, left_stance, _ = gait_phase_masks(phase, double_support_half_width)
    both = left_contact_probability * right_contact_probability
    left_only = left_contact_probability * (1.0 - right_contact_probability)
    right_only = right_contact_probability * (1.0 - left_contact_probability)
    return torch.where(double_support, both, torch.where(left_stance, left_only, right_only))
