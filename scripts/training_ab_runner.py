#!/usr/bin/env python3
import argparse
import json
import math
import os
import random
import statistics


def percentile(arr, p):
    if not arr:
        return 0.0
    s = sorted(arr)
    idx = min(len(s) - 1, int(len(s) * p))
    return s[idx]


def sigmoid(x):
    if x >= 0:
        z = math.exp(-x)
        return 1 / (1 + z)
    z = math.exp(x)
    return z / (1 + z)


def build_dataset(seed, n=6000, d=32):
    rng = random.Random(seed)
    w_true = [rng.uniform(-1.2, 1.2) for _ in range(d)]
    x = []
    y = []
    for _ in range(n):
        feat = [rng.gauss(0, 1) for _ in range(d)]
        margin = sum(a * b for a, b in zip(feat, w_true)) + rng.gauss(0, 0.4)
        prob = sigmoid(margin)
        label = 1 if rng.random() < prob else 0
        x.append(feat)
        y.append(label)
    return x, y


def simulate(policy, seed, warmup_sec, trial_sec):
    rng = random.Random(seed + 1000)
    x, y = build_dataset(seed)
    d = len(x[0])
    w = [0.0] * d

    # Environment trace (network stress changing over time)
    total_steps = (warmup_sec + trial_sec) * 20
    warmup_steps = warmup_sec * 20

    q = 0.0  # virtual backlog proxy
    z = 0.0  # virtual SLO debt
    slo_ms = 120.0

    step_ms_list = []
    gpu_utils = []
    cpu_utils = []
    losses = []
    batch_hist = []

    lr = 0.04
    idx = 0

    for t in range(total_steps):
        burst = (t % 700) in range(120, 290)
        net_cong = 0.25 + (0.45 if burst else 0.0) + 0.08 * math.sin(t / 31)
        net_cong += rng.uniform(-0.04, 0.04)
        net_cong = max(0.0, min(1.0, net_cong))

        if policy == "static":
            batch = 96
        elif policy == "heuristic":
            # Common heuristic dynamic batching: only react to congestion thresholds.
            if net_cong > 0.65:
                batch = 64
            elif net_cong > 0.40:
                batch = 96
            else:
                batch = 128
        elif policy == "slo_aware":
            # Simplified SLO-aware controller with target delay tracking.
            target = 100.0
            err = target - (95.0 + 35.0 * net_cong)
            if err < -10:
                batch = 48
            elif err < 5:
                batch = 80
            else:
                batch = 112
        else:
            # Ours: queue-debt-aware congestion control.
            if net_cong > 0.72:
                batch = 64
            elif net_cong > 0.58:
                batch = 80
            elif net_cong > 0.42:
                batch = 112
            else:
                batch = 128

            # Debt feedback: if SLO debt accumulates, reduce batch aggressively.
            if z > 320:
                batch = max(64, batch - 24)
            elif z > 160:
                batch = max(64, batch - 12)

            # Low congestion + low debt: recover throughput.
            if net_cong < 0.30 and z < 60:
                batch = min(128, batch + 16)

        batch_hist.append(batch)

        # Training step (logistic regression SGD)
        grad = [0.0] * d
        loss = 0.0
        for _ in range(batch):
            xi = x[idx]
            yi = y[idx]
            idx = (idx + 1) % len(x)
            p = sigmoid(sum(a * b for a, b in zip(xi, w)))
            err = p - yi
            for j in range(d):
                grad[j] += err * xi[j]
            # BCE loss
            p_clip = min(1 - 1e-6, max(1e-6, p))
            loss += -(yi * math.log(p_clip) + (1 - yi) * math.log(1 - p_clip))

        inv_b = 1.0 / batch
        for j in range(d):
            w[j] -= lr * grad[j] * inv_b
        loss *= inv_b

        compute_ms = 24.0 + 0.30 * batch + rng.uniform(-1.0, 1.0)
        net_ms = 6.0 + 45.0 * net_cong + 0.08 * batch + rng.uniform(-1.5, 1.5)
        step_ms = max(2.0, compute_ms + net_ms)

        q = max(0.0, q + net_ms - compute_ms)
        z = max(0.0, z + (step_ms - slo_ms))

        gpu_util = min(98.0, 42.0 + 0.33 * batch - 22.0 * net_cong + rng.uniform(-3.0, 3.0))
        cpu_util = min(98.0, 28.0 + 0.20 * batch + 14.0 * net_cong + rng.uniform(-2.0, 2.0))

        if t >= warmup_steps:
            step_ms_list.append(step_ms)
            gpu_utils.append(max(1.0, gpu_util))
            cpu_utils.append(max(1.0, cpu_util))
            losses.append(loss)

    if not step_ms_list:
        return None

    # Synthetic accuracy proxy from final loss trend.
    final_loss = statistics.mean(losses[-30:]) if len(losses) >= 30 else statistics.mean(losses)
    task_score = max(0.5, min(0.99, 1.0 - final_loss / 3.0))

    throughput = 1000.0 * statistics.mean(batch_hist[warmup_steps:]) / statistics.mean(step_ms_list)

    return {
        "throughput_rps": round(throughput, 4),
        "p95_ms": round(percentile(step_ms_list, 0.95), 4),
        "p99_ms": round(percentile(step_ms_list, 0.99), 4),
        "gpu_util": round(statistics.mean(gpu_utils), 4),
        "cpu_util": round(statistics.mean(cpu_utils), 4),
        "task_score": round(task_score, 6),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--policy",
        choices=["static", "heuristic", "slo_aware", "adaptive"],
        required=True,
    )
    ap.add_argument("--seed", type=int, default=int(os.getenv("SEED", "1")))
    ap.add_argument("--warmup-sec", type=int, default=int(os.getenv("WARMUP_SEC", "10")))
    ap.add_argument("--trial-sec", type=int, default=int(os.getenv("TRIAL_SEC", "60")))
    args = ap.parse_args()

    out = simulate(args.policy, args.seed, args.warmup_sec, args.trial_sec)
    print(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
