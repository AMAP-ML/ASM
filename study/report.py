"""Recompute the ImageNet-100 comparison from the published CSVs with Python alone."""

import csv
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
SEEDS = (53, 54, 55)
RUNS = {
    "replay": ("replay", 0),
    "original": ("original", 1),
    "match_rms_adamw": ("match_rms_adamw", 4),
    "serial": ("serial", 5),
    "grouped": ("grouped", 0),
    "grouped 1.75x": ("grouped", 1),
    "ns": ("ns", 0),
    "native": ("native", 0),
}


def read(name):
    with (HERE / name).open(newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def load_runs():
    rows = read("runs.csv") + read("controls.csv")
    indexed = {
        (r["variant"], int(r["grid_index"]), int(r["seed"])): r
        for r in rows
        if r["phase"] == "full"
    }
    if len(indexed) != len(rows):
        raise ValueError("duplicate or non-evaluation run")
    return {name: [indexed[v, i, s] for s in SEEDS] for name, (v, i) in RUNS.items()}


def values(rows, key):
    return [float(row[key]) for row in rows]


def check_replay(runs):
    for replay, serial in zip(runs["replay"], runs["serial"]):
        for epoch in range(20, 201, 20):
            for metric in ("linear_pct", "knn20_pct"):
                key = f"{metric}{epoch}"
                if float(replay[key]) != float(serial[key]):
                    raise ValueError(f"seed {replay['seed']} differs on {key}")
    diffs = read("serial-vs-replay.csv")
    if [(int(r["seed"]), int(r["epoch"])) for r in diffs] != [
        (s, e) for s in SEEDS for e in range(1, 201)
    ]:
        raise ValueError("incomplete training logs")
    losses = ("loss_diff", "inv_diff", "sig_diff")
    metrics = ("linear_diff_pp", "knn20_diff_pp", "rank_diff", "variance_diff")
    for row in diffs:
        expected = losses + metrics if int(row["epoch"]) % 20 == 0 else losses
        for key in expected:
            if float(row[key]) != 0:
                raise ValueError(f"nonzero difference for {key}")
    print(
        "Replay vs serial at logged precision: 600/600 training losses and 30/30 evaluations match."
    )


def delta(graph, base, metric):
    return [a - b for a, b in zip(values(graph, metric), values(base, metric))]


def main():
    runs = load_runs()
    check_replay(runs)
    print(
        f"{'200 epochs':<18} {'linear (%)':>15} {'kNN (%)':>9} {'step ms':>10} {'matrix ms':>11} {'peak GiB':>10}"
    )
    for name, rows in runs.items():
        top = values(rows, "linear_pct200")
        print(
            f"{name:<18} {mean(top):8.2f} ± {stdev(top):.2f} "
            f"{mean(values(rows, 'knn20_pct200')):9.2f} "
            f"{mean(values(rows, 'train_step_ms')):10.2f} "
            f"{mean(values(rows, 'matrix_cuda_mean_ms')):11.2f} "
            f"{mean(values(rows, 'peak_allocated_GiB')):10.3f}"
        )
    for name in ("original", "match_rms_adamw", "serial", "grouped"):
        graph, base = runs["replay"], runs[name]
        diff = delta(graph, base, "linear_pct200")
        ms = mean(delta(graph, base, "train_step_ms"))
        print(f"Replay vs {name} (seeds 53, 54, 55):")
        print(
            f"  linear {mean(diff):+.2f} pp ({', '.join(f'{x:+.2f}' for x in diff)}), "
            f"kNN {mean(delta(graph, base, 'knn20_pct200')):+.2f} pp, "
            f"step {ms:+.2f} ms ({100 * ms / mean(values(base, 'train_step_ms')):+.2f}%), "
            f"peak {1024 * mean(delta(graph, base, 'peak_allocated_GiB')):+.0f} MiB"
        )


if __name__ == "__main__":
    main()
