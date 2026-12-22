"""One-step GMOPD. Stream microbatches and replay the inner samples for the HVP."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist

from .objective import opd_loss
from .rollout import action_logps


def _average(tensors):
    # All ranks use equal local prompt counts for each phase of a domain.
    if dist.is_initialized() and dist.get_world_size() > 1:
        for x in tensors:
            dist.all_reduce(x)
            x.div_(dist.get_world_size())


def _grad(loss, params, vector=None):
    # MoE experts can receive zero tokens in a microbatch.
    grad = torch.autograd.grad(loss, params, create_graph=vector is not None, allow_unused=True)
    if vector is not None:
        terms = [(g * v).sum() for g, v in zip(grad, vector) if g is not None and g.requires_grad]
        grad = torch.autograd.grad(sum(terms), params, allow_unused=True) if terms else [None] * len(params)
    return [torch.zeros_like(p) if g is None else g.detach() for g, p in zip(grad, params)]


def _estimate(model, batches, params, vector=None):
    total = [torch.zeros_like(p) for p in params]
    stats = torch.zeros(6, dtype=torch.float64, device=params[0].device)
    count = 0
    for batch in batches:
        logp = action_logps(model, batch.ids, batch.attention, batch.teacher.size(1))
        mask = batch.mask.to(logp.device)
        teacher = batch.teacher.to(logp.device)
        loss = opd_loss(logp, teacher, mask)
        n = len(logp)
        count += n
        for buf, g in zip(total, _grad(loss, params, vector)):
            buf.add_(g, alpha=n)
        if vector is None:
            with torch.no_grad():
                s = logp.masked_fill(~mask, 0).sum(-1)
                t = teacher.masked_fill(~mask, 0).sum(-1)
                # Eq. (11): E_student[min(1, P_teacher / P_student)].
                stats += torch.stack(
                    [
                        (s - t).sum(),
                        (t - s).clamp_max(0).exp().sum(),
                        t.sum(),
                        -s.sum(),
                        mask.sum(),
                        batch.truncated.to(s.device).sum(),
                    ]
                )
    if not count:
        raise ValueError("empty rollout batch")
    for g in total:
        g.div_(count)
    _average(total)
    if vector is not None:
        return total, {}
    stats.div_(count)
    _average([stats])
    kl, overlap, teacher_ll, entropy, length, truncation = stats.tolist()
    if length <= 0 or not all(map(math.isfinite, stats.tolist())):
        raise ValueError("invalid rollout statistics")
    return total, {
        "kl": kl,
        "overlap": overlap,
        "teacher_logp": teacher_ll / length,
        "entropy": entropy / length,
        "length": length,
        "truncation": truncation,
    }


def _accumulate(params, gradients, weight):
    for p, g in zip(params, gradients):
        if p.grad is None:
            p.grad = g.mul(weight)
        else:
            p.grad.add_(g, alpha=weight)


def domain_gradient(adapters, sample, inner_prompts, meta_prompts, eta, weight):
    """Accumulate rho_i times a domain gradient. No optimizer step between teachers."""
    if not math.isfinite(weight) or weight <= 0 or not math.isfinite(eta) or eta <= 0:
        raise ValueError("eta and domain weight must be finite and positive")
    model, inner = adapters.model, adapters.inner
    model.eval()
    params = adapters.bank + adapters.gates
    # The zero-step and inner gradients share samples and a single forward pass.
    replay = list(sample(inner_prompts))
    grads, shared = _estimate(model, replay, params)
    result = {"shared": shared, "inner_parameters": sum(p.numel() for p in inner)}
    if not inner:  # Immediate gated MOPD or plain MOPD.
        _accumulate(params, grads, weight)
        return result

    if adapters.mode == "gmopd":
        _accumulate(adapters.bank, grads[: len(adapters.bank)], weight)
        grads = grads[len(adapters.bank) :]
    # Fast weights are local leaves. Account for the complete Jacobian explicitly below.
    raw = [p.detach() - eta * g for p, g in zip(inner, grads)]
    fast = [x.clamp(0, 1) for x in raw] if adapters.gates else raw
    for x in fast:
        x.requires_grad_()
    with adapters.adapted(fast):
        query, result["adapted"] = _estimate(model, sample(meta_prompts), fast)
    if adapters.gates:
        for v, x in zip(query, raw):
            v.mul_((x >= 0) & (x <= 1))
        result["adapted_gate_mass"] = torch.cat(fast).detach().mean().item()

    # Eq. (8): (I - eta H_i) v. Replay exactly the same inner trajectories,
    # never sample from the adapted student for the Hessian at initialization.
    hvp, _ = _estimate(model, replay, inner, vector=query)
    for v, h in zip(query, hvp):
        v.add_(h, alpha=-eta)
    _accumulate(inner, query, weight)
    return result


class Trainer:
    def __init__(self, adapters, steps, lora_lr=5e-6, gate_lr=1e-3):
        self.adapters = adapters
        groups = [{"params": adapters.bank, "lr": lora_lr}]
        if adapters.gates:
            groups.append({"params": adapters.gates, "lr": gate_lr})
        self.optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.1)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=steps)

    def step(self, tasks, eta):
        self.optimizer.zero_grad(set_to_none=True)
        reports, mass = {}, 0.0
        for name, weight, sample, support, query in tasks:
            if name in reports:
                raise ValueError(f"duplicate domain {name}")
            reports[name] = domain_gradient(self.adapters, sample, support, query, eta, weight)
            mass += weight
            del sample  # Release this teacher before requesting the next one.
        if not math.isclose(mass, 1.0, abs_tol=1e-7):
            raise ValueError("domain weights must sum to 1")
        norm = torch.nn.utils.clip_grad_norm_(
            self.adapters.bank + self.adapters.gates, 1.0, error_if_nonfinite=True
        )
        self.optimizer.step()
        self.scheduler.step()
        with torch.no_grad():
            for gate in self.adapters.gates:
                gate.clamp_(0, 1)
            return {
                "domains": reports,
                "grad_norm": norm.item(),
                "gate_mass": torch.cat(self.adapters.gates).mean().item() if self.adapters.gates else None,
            }
