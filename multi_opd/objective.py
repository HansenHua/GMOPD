"""On-policy estimators for Eqs. (4)-(8), summed over responses, averaged over prompts."""

from __future__ import annotations

import math

import torch


def opd_loss(student, teacher, mask):
    """Sampled trajectory KL with a score-function gradient AND policy Hessian.

    For a token cost c_t = log p_t - log q_t, differentiate the local importance
    objective sum_t [p(prefix_t)/p_old(prefix_t)] c_t. The prefix includes the
    sampled action. Subtract the mean-zero conditional baseline p_t/p_old_t - 1.
    This removes the direct +1 score and retains the derivative of the reward.
    Detaching the whole return in a REINFORCE surrogate loses Hessian terms.
    """
    if student.ndim != 2 or student.shape != teacher.shape or mask.shape != student.shape:
        raise ValueError("expected equal [batch, response_length] shapes")
    if student.dtype in (torch.bfloat16, torch.float16):
        student = student.float()
    valid = mask.bool()
    logp = student.masked_fill(~valid, 0)
    cost = logp - teacher.detach().masked_fill(~valid, 0)
    change = logp - logp.detach()
    prefix_ratio = change.cumsum(dim=-1).exp()
    return (prefix_ratio * cost - change.expm1()).sum(dim=-1).mean()


def step_limit(grad_norm, beta, kl_smoothness, delta):
    """Eq. (14), conditional on known smoothness constants and a feasible step."""
    if not all(math.isfinite(x) and x > 0 for x in (beta, kl_smoothness, delta)):
        raise ValueError("positive finite smoothness constants and radius required")
    if not math.isfinite(grad_norm) or grad_norm < 0:
        raise ValueError("invalid gradient norm")
    if grad_norm == 0:
        return 1 / beta
    return min(1 / beta, math.sqrt(2 * delta / kl_smoothness) / grad_norm)


def overlap_bound(kl, length=0, delta=0.0):
    """Eqs. (12), (13), (17) for true trajectory KL (not a noisy sample)."""
    if any(not math.isfinite(v) or v < 0 for v in (kl, length, delta)):
        raise ValueError("bounds require non-negative KL, length and radius")
    return max(0.0, 1 - math.sqrt(kl / 2) - math.sqrt(length * delta / 2))
