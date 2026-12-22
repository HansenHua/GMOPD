"""Per-teacher prompt pools. JSONL and verl-format Parquet share a 'prompt' column."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


def read_prompts(path):
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        rows = pq.read_table(path, columns=["prompt"]).to_pylist()
    else:
        with path.open(encoding="utf-8") as source:
            rows = [json.loads(line) for line in source if line.strip()]
    unique = {}
    for row in rows:
        prompt = row["prompt"]
        if isinstance(prompt, str):
            prompt = [{"role": "user", "content": prompt}]
        if not isinstance(prompt, list) or not prompt:
            raise ValueError(f"invalid prompt in {path}")
        unique[json.dumps(prompt, sort_keys=True)] = prompt
    return list(unique.values())


@dataclass
class Domain:
    name: str
    teacher: str
    weight: float
    prompts: list

    def split(self, rng, support_size, query_size, rank=0, world=1):
        if support_size % world or query_size % world:
            raise ValueError("global per-domain batch sizes must be divisible by world size")
        if len(self.prompts) < support_size + query_size:
            raise ValueError(f"{self.name} needs {support_size + query_size} distinct prompts")
        # The same draw on all ranks, with disjoint shards and disjoint phase batches.
        draw = rng.sample(self.prompts, support_size + query_size)
        return draw[:support_size][rank::world], draw[support_size:][rank::world]


def load_domains(path):
    with open(path, encoding="utf-8") as source:
        specs = json.load(source)
    domains = [
        Domain(s["name"], s["teacher"], float(s.get("weight", 1)), read_prompts(s["data"])) for s in specs
    ]
    if not domains or len({d.name for d in domains}) != len(domains):
        raise ValueError("provide distinct named domains")
    if not all(math.isfinite(d.weight) and d.weight > 0 for d in domains):
        raise ValueError("positive finite domain weights required")
    total = sum(d.weight for d in domains)
    for d in domains:
        d.weight /= total
    return domains
