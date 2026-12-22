"""Eq. (9). Fast weights exist only inside a teacher's adaptation context."""

from __future__ import annotations

import math
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
MODES = ("gmopd", "no-meta", "no-gate", "mopd")


class GatedLinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, gate: bool = True):
        super().__init__()
        self.base = base.requires_grad_(False)
        # FP32 master parameters. Zero B preserves the original student exactly.
        opts = {"device": base.weight.device, "dtype": torch.float32}
        self.A = nn.Parameter(torch.empty(rank, base.in_features, **opts))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, **opts))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.omega = nn.Parameter(torch.full((rank,), 0.5 if gate else 1.0, **opts), requires_grad=gate)
        self.fast = {}

    def forward(self, x):
        a = self.fast.get("A", self.A)
        b = self.fast.get("B", self.B)
        gate = self.fast.get("omega", self.omega)
        # Apply small inner steps before rounding the activations to BF16.
        low = F.linear(x, a.to(x.dtype)) * gate
        return self.base(x) + F.linear(low.to(x.dtype), b.to(x.dtype))

    @torch.no_grad()
    def merge(self):
        delta = (self.B * self.omega) @ self.A
        self.base.weight.add_(delta.to(self.base.weight.dtype))
        return self.base


class Adapters:
    """Keep one bank per projection, shared across all domains."""

    def __init__(self, model, rank=64, mode="gmopd", targets=PROJECTIONS):
        if mode not in MODES or rank <= 0:
            raise ValueError("invalid mode or rank")
        self.model, self.mode = model, mode
        self.layers = {}
        gated = mode in ("gmopd", "no-meta")
        matches = [
            (name, layer)
            for name, layer in model.named_modules()
            if isinstance(layer, nn.Linear) and name.split(".")[-1] in targets
        ]
        missing = set(targets) - {name.split(".")[-1] for name, _ in matches}
        if missing or not matches:
            raise ValueError(f"missing target Linear projections: {sorted(missing)}")
        model.requires_grad_(False).eval()
        for name, layer in matches:
            wrapped = GatedLinear(layer, rank, gated)
            self._replace(name, wrapped)
            self.layers[name] = wrapped
        self.bank = tuple(p for layer in self.layers.values() for p in (layer.A, layer.B))
        self.gates = tuple(layer.omega for layer in self.layers.values() if gated)
        self.inner = {"gmopd": self.gates, "no-gate": self.bank}.get(mode, ())

    def _replace(self, name, layer):
        parent, _, key = name.rpartition(".")
        setattr(self.model.get_submodule(parent) if parent else self.model, key, layer)

    @contextmanager
    def adapted(self, values):
        if len(values) != len(self.inner) or not self.inner:
            raise ValueError("wrong number of fast parameters")
        names = ("omega",) if self.mode == "gmopd" else ("A", "B")
        it = iter(values)
        try:
            for layer in self.layers.values():
                layer.fast = {name: next(it) for name in names}
            yield
        finally:
            for layer in self.layers.values():
                layer.fast = {}

    @torch.no_grad()
    def merge(self):
        """Fold only the shared meta-initialization into a plain inference model."""
        for name, layer in self.layers.items():
            self._replace(name, layer.merge())
        return self.model
