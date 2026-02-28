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
    ap.add_argument("--reference-policy", default="static")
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

    policies = sorted({k[0] for k in data.keys()})
    rows = []
    for m in METRICS:
        ref_vals = data.get((args.reference_policy, m), [])
        m_ref = mean(ref_vals) if ref_vals else None
        for p in policies:
            vals = data.get((p, m), [])
            if not vals:
                rows.append({
                    "metric": m,
                    "policy": p,
                    "mean": "NA",
                    "ci95": "NA",
                    "n": 0,
                    f"improvement_vs_{args.reference_policy}_pct": "NA",
                })
                continue
            mp = mean(vals)
            cp = ci95(vals)
            if m_ref is None or m_ref == 0:
                imp = "NA"
            elif p == args.reference_policy:
                imp = 0.0
            elif m in LOWER_IS_BETTER:
                imp = ((m_ref - mp) / m_ref) * 100.0
            else:
                imp = ((mp - m_ref) / m_ref) * 100.0
            rows.append({
                "metric": m,
                "policy": p,
                "mean": f"{mp:.6f}",
                "ci95": f"{cp:.6f}",
                "n": len(vals),
                f"improvement_vs_{args.reference_policy}_pct": (
                    f"{imp:.4f}" if isinstance(imp, float) else "NA"
                ),
            })

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(args.output)


if __name__ == "__main__":
    main()
