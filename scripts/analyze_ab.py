#!/usr/bin/env python3
import argparse
import csv
import math
from collections import defaultdict

METRICS = ["throughput_rps", "p95_ms", "p99_ms", "gpu_util", "cpu_util", "task_score"]
LOWER_IS_BETTER = {"p95_ms", "p99_ms", "cpu_util"}


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def std(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def ci95(xs):
    if len(xs) < 2:
        return 0.0
    return 1.96 * std(xs) / math.sqrt(len(xs))


def to_float(v):
    try:
        return float(v)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    data = defaultdict(list)
    with open(args.input, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            if str(row.get("returncode", "1")) != "0":
                continue
            p = row["policy"]
            for m in METRICS:
                v = to_float(row.get(m, ""))
                if v is not None:
                    data[(p, m)].append(v)

    rows = []
    for m in METRICS:
        b = data.get(("baseline", m), [])
        a = data.get(("adaptive", m), [])
        if not b or not a:
            rows.append({
                "metric": m,
                "baseline_mean": "NA",
                "adaptive_mean": "NA",
                "improvement_pct": "NA",
                "baseline_ci95": "NA",
                "adaptive_ci95": "NA",
                "n_baseline": len(b),
                "n_adaptive": len(a),
            })
            continue

        mb, ma = mean(b), mean(a)
        cb, ca = ci95(b), ci95(a)

        if m in LOWER_IS_BETTER:
            imp = ((mb - ma) / mb) * 100.0 if mb != 0 else 0.0
        else:
            imp = ((ma - mb) / mb) * 100.0 if mb != 0 else 0.0

        rows.append({
            "metric": m,
            "baseline_mean": f"{mb:.6f}",
            "adaptive_mean": f"{ma:.6f}",
            "improvement_pct": f"{imp:.4f}",
            "baseline_ci95": f"{cb:.6f}",
            "adaptive_ci95": f"{ca:.6f}",
            "n_baseline": len(b),
            "n_adaptive": len(a),
        })

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(args.output)


if __name__ == "__main__":
    main()
