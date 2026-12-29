"""Check the Muon endpoint statistics from Figures 1 and 4 with Python 3.10+."""

import csv
import math
from pathlib import Path
from statistics import median


def norms(row, step):
    update = float(row[f"update_{step}"])
    weight = float(row[f"weight_{step}"])
    if not all(math.isfinite(x) and x > 0 for x in (update, weight)):
        raise ValueError(f"Invalid norms for matrix {row['matrix_id']} at step {step}")
    return update, weight


def global_ratio(rows, step):
    # Combine squared norms first. Averaging per-matrix ratios gives a different statistic.
    updates, weights = zip(*(norms(row, step) for row in rows))
    return math.hypot(*updates) / math.hypot(*weights)


def drop(row):
    u0, w0 = norms(row, 500)
    u1, w1 = norms(row, 12800)
    return 1 - (u1 / w1) / (u0 / w0)


def main():
    path = Path(__file__).with_name("muon_127m.csv")
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 144 or {int(r["matrix_id"]) for r in rows} != set(range(144)):
        raise ValueError("Expected one row per matrix, with IDs 0 through 143.")

    start = global_ratio(rows, 500)
    end = global_ratio(rows, 12800)
    print("Muon / 127M GPT / seed 1423 / LR 0.02 / steps 500 to 12,800")
    print(f"Global relative step   {start:.3%} -> {end:.3%}   drop {1 - end / start:.1%}")
    print(f"Median of 144 drops    {median(map(drop, rows)):.2%}")
    for row in (min(rows, key=drop), max(rows, key=drop)):
        u0, w0 = norms(row, 500)
        u1, w1 = norms(row, 12800)
        name = row["matrix"] or f"Matrix {row['matrix_id']}"
        print(f"{name:<23} {u0 / w0:.3%} -> {u1 / w1:.3%}   drop {drop(row):.1%}")
        print(f"  Weight norm {w1 / w0:.2f}x   update norm {u1 / u0 - 1:+.1%}")


if __name__ == "__main__":
    main()
