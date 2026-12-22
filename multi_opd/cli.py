"""Command line for GMOPD training and recovery metrics."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist

from .data import load_domains
from .lora import MODES, Adapters
from .metrics import evaluate
from .rollout import Sampler, action_logps
from .trainer import Trainer


def parser():
    root = argparse.ArgumentParser(prog="multi-opd")
    sub = root.add_subparsers(dest="command", required=True)
    metrics = sub.add_parser("metrics")
    metrics.add_argument("scores", type=Path)
    metrics.add_argument("--tail", type=float, default=0.25)
    p = sub.add_parser("train")
    p.add_argument("--student", required=True, help="shared HF initialization")
    p.add_argument("--domains", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--mode", choices=MODES, default="gmopd")
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--eta", type=float, default=1e-3, help="inner step size (not specified in paper)")
    p.add_argument("--gate-lr", type=float, default=1e-3)
    p.add_argument("--lora-lr", type=float, default=5e-6)
    p.add_argument("--inner-prompts", type=int, default=256)
    p.add_argument("--meta-prompts", type=int, default=128)
    p.add_argument("--micro-batch", type=int, default=1)
    p.add_argument("--max-new-tokens", type=int, default=16384)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--teacher-backend", choices=("hf", "verl"), default="hf")
    p.add_argument("--teacher-device", help="optional separate device for a local HF teacher")
    p.add_argument("--offload-activations", action="store_true", help="save autograd tensors on CPU")
    return root


def _train(args, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    domains = load_domains(args.domains)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.student, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Eager attention supports the second backward needed by Eq. (8).
    student = AutoModelForCausalLM.from_pretrained(
        args.student, torch_dtype=dtype, attn_implementation="eager"
    ).to(device)
    adapters = Adapters(student, args.rank, args.mode)
    trainer = Trainer(adapters, args.steps, args.lora_lr, args.gate_lr)
    torch.manual_seed(args.seed + rank)
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / "run.json").open("x", encoding="utf-8") as out:
            json.dump(
                dict(
                    vars(args),
                    world=world,
                    dtype=str(dtype),
                    tasks=[{"name": d.name, "teacher": d.teacher, "weight": d.weight} for d in domains],
                ),
                out,
                default=str,
                indent=2,
            )

    def teacher_scorer(path):
        teacher_tokenizer = AutoTokenizer.from_pretrained(path)
        if teacher_tokenizer.get_vocab() != tokenizer.get_vocab():
            raise ValueError(f"{path} does not share the student token IDs")
        target = torch.device(args.teacher_device) if args.teacher_device else device
        teacher = (
            AutoModelForCausalLM.from_pretrained(
                path, torch_dtype=torch.bfloat16 if target.type == "cuda" else torch.float32
            )
            .to(target)
            .requires_grad_(False)
            .eval()
        )
        if teacher.config.vocab_size != student.config.vocab_size:
            raise ValueError(f"{path} has a different output vocabulary size")
        if args.teacher_backend == "verl":
            from .verl_adapter import VerlTeacher

            return VerlTeacher(teacher)
        return partial(action_logps, teacher)

    def tasks():
        for d in domains:
            support, query = d.split(rng, args.inner_prompts, args.meta_prompts, rank, world)
            if not adapters.inner:
                # Keep the prompt and teacher-prefill counts matched in immediate baselines.
                support, query = support + query, []
            # Load one specialist at a time, including when the teacher pool is large.
            sampler = Sampler(
                student, tokenizer, teacher_scorer(d.teacher), args.max_new_tokens, args.micro_batch
            )
            yield d.name, d.weight, sampler, support, query
            del sampler

    for step in range(1, args.steps + 1):
        start = time.monotonic()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        context = torch.autograd.graph.save_on_cpu() if args.offload_activations else nullcontext()
        with context:
            report = trainer.step(tasks(), args.eta)
        if rank == 0:
            report["step"] = step
            report["seconds"] = time.monotonic() - start
            if device.type == "cuda":
                report["peak_bytes"] = torch.cuda.max_memory_allocated(device)
            for phase in ("shared", "adapted") if adapters.inner else ("shared",):
                report[phase + "_kl"] = sum(
                    d.weight * report["domains"][d.name][phase]["kl"] for d in domains
                )
            line = json.dumps(report, allow_nan=False)
            print(line, flush=True)
            with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as out:
                out.write(line + "\n")
    if rank == 0:
        from safetensors.torch import save_file

        weights = {name: p.detach().cpu() for name, p in student.named_parameters() if p.requires_grad}
        save_file(weights, str(args.output / "adapter.safetensors"))
        adapters.merge().save_pretrained(args.output / "student")
        tokenizer.save_pretrained(args.output / "student")


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "metrics":
        with args.scores.open(encoding="utf-8") as source:
            print(json.dumps(evaluate(json.load(source), args.tail), indent=2, allow_nan=False))
        return
    if any(
        not math.isfinite(x) or x <= 0
        for x in (
            args.rank,
            args.steps,
            args.eta,
            args.gate_lr,
            args.lora_lr,
            args.inner_prompts,
            args.meta_prompts,
            args.max_new_tokens,
            args.micro_batch,
        )
    ):
        raise ValueError("step counts, sizes and learning rates must be positive")
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    if args.teacher_backend == "verl" and (device.type != "cuda" or args.teacher_device):
        raise ValueError("the verl actor uses the local CUDA device")
    if (args.output / "run.json").exists():
        raise FileExistsError(f"choose a new run directory: {args.output}")
    distributed = "LOCAL_RANK" in os.environ
    if args.teacher_backend == "verl" and not distributed:
        raise ValueError("launch verl with torchrun, even for a single GPU")
    if distributed:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        _train(args, device)
    finally:
        if distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
