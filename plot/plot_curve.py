"""Plot recorded evaluation scores without injecting noise or rescaling observations."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt


def read_scores(path):
    groups = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["model"], row["domain"], row["method"], int(row["step"])
            score = float(row["score"])
            if not math.isfinite(score) or row["seed"] in groups[key]:
                raise ValueError(f"nonfinite score or duplicate seed for {key}")
            groups[key][row["seed"]] = score
    if not groups:
        raise ValueError("no evaluation records")
    curves = defaultdict(list)
    for (model, domain, method, step), samples in groups.items():
        vals = samples.values()
        curves[model, domain, method].append((step, mean(vals), stdev(vals) if len(vals) > 1 else None))
    return curves


def plot(curves, output):
    models, domains, methods = [list(dict.fromkeys(k[i] for k in curves)) for i in range(3)]
    fig, axes = plt.subplots(
        len(models), len(domains), squeeze=False, figsize=(3.6 * len(domains), 2.9 * len(models))
    )
    legend = {}
    for i, model in enumerate(models):
        for j, domain in enumerate(domains):
            ax = axes[i, j]
            ax.set_title(f"{model} / {domain}")
            for index, method in enumerate(methods):
                values = curves.get((model, domain, method))
                if not values:
                    continue
                steps, scores, std = zip(*sorted(values))
                (line,) = ax.plot(steps, scores, color=f"C{index % 10}", marker=".", label=method)
                legend[method] = line
                # A band is meaningful only at steps with multiple observed seeds.
                if any(s is not None for s in std):
                    bounds = [
                        (v - s, v + s) if s is not None else (math.nan, math.nan) for v, s in zip(scores, std)
                    ]
                    ax.fill_between(steps, *zip(*bounds), color=line.get_color(), alpha=0.15)
            if not ax.lines:
                ax.set_visible(False)
            if i == len(models) - 1:
                ax.set_xlabel("Step")
            if j == 0:
                ax.set_ylabel("Score")
    fig.legend(legend.values(), legend.keys(), loc="lower center", ncol=min(len(legend), 6))
    fig.tight_layout(rect=(0, 0.15 / len(models), 1, 1))
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="columns: model,domain,method,step,seed,score")
    parser.add_argument("--output", type=Path, default=Path("measured_curves.pdf"))
    args = parser.parse_args()
    plot(read_scores(args.csv), args.output)
