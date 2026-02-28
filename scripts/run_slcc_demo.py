#!/usr/bin/env python3
import math
import random
import statistics
from collections import deque

SLOT_MS = 1.0
SLO_MS = 30.0


def poisson_arrivals(rng, lam):
    # Knuth method; good enough for small lam
    l = math.exp(-lam)
    k = 0
    p = 1.0
    while p > l:
        k += 1
        p *= rng.random()
    return k - 1


def gen_trace(seed, t_slots=20000):
    rng = random.Random(seed)
    trace = []
    for t in range(t_slots):
        burst = (t % 2000) in range(250, 650)
        lam = 9.0 if not burst else 14.0
        n = 0.25 + (0.35 if burst else 0.0) + 0.08 * math.sin(t / 37.0)
        n += rng.uniform(-0.03, 0.03)
        n = max(0.0, min(1.0, n))
        a = poisson_arrivals(rng, lam)
        trace.append((a, n))
    return trace


def service_capacity(batch, net_cong):
    # More batching improves throughput, but congestion and large-batch overhead hurt tail.
    base = 11.0 + 1.7 * math.log2(batch)
    net_penalty = (1.0 - 0.55 * net_cong)
    batch_penalty = 1.0 - 0.02 * (batch - 1)
    return max(1, int(base * net_penalty * batch_penalty))


def choose_slcc_action(q, z, net_cong, V=0.25):
    # Drift-plus-penalty over discrete action set.
    actions = [1, 2, 4, 8]
    best = actions[0]
    best_obj = float("inf")
    for b in actions:
        s = service_capacity(b, net_cong)
        qn = max(0.0, q - s)  # arrival-independent one-step lookahead
        est_delay = (qn / max(s, 1)) * SLOT_MS
        zn = max(0.0, z + (est_delay - SLO_MS))
        drift = 0.5 * (qn * qn + zn * zn) - 0.5 * (q * q + z * z)
        # Penalty term: discourage overly large batches due to jitter/quality risk.
        penalty = 0.012 * b
        obj = drift + V * penalty
        if obj < best_obj:
            best_obj = obj
            best = b
    return best


def run_policy(trace, policy, seed):
    rng = random.Random(seed + 10_000)
    q = deque()
    now = 0
    z = 0.0

    latencies = []
    processed = 0
    batch_hist = []

    for a, n in trace:
        if policy == "baseline":
            b = 4
        else:
            b = choose_slcc_action(len(q), z, n, V=0.25)
        batch_hist.append(b)

        for _ in range(a):
            q.append(now)

        cap = service_capacity(b, n)
        # Add small execution noise
        cap = max(1, int(cap * rng.uniform(0.97, 1.03)))

        done = min(cap, len(q))
        for _ in range(done):
            t0 = q.popleft()
            latencies.append((now - t0 + 1) * SLOT_MS)

        processed += done

        # Update virtual SLO queue (one-step observed delay proxy)
        inst_delay = (len(q) / max(cap, 1)) * SLOT_MS
        z = max(0.0, z + (inst_delay - SLO_MS))
        now += 1

    if not latencies:
        return None

    lat_sorted = sorted(latencies)
    def pct(p):
        idx = min(len(lat_sorted) - 1, int(len(lat_sorted) * p))
        return lat_sorted[idx]

    p95 = pct(0.95)
    p99 = pct(0.99)
    slo_viol = sum(1 for x in latencies if x > SLO_MS) / len(latencies)

    # Synthetic "task score": larger average batch slightly hurts score.
    avg_b = statistics.mean(batch_hist)
    task_score = 0.930 - 0.0018 * (avg_b - 1)

    return {
        "throughput_rps": processed / (len(trace) * SLOT_MS / 1000.0),
        "p95_ms": p95,
        "p99_ms": p99,
        "slo_violation_rate": slo_viol,
        "avg_batch": avg_b,
        "task_score": task_score,
    }


def summarize(rows):
    out = {}
    keys = rows[0].keys()
    for k in keys:
        vals = [r[k] for r in rows]
        out[k] = (statistics.mean(vals), statistics.pstdev(vals))
    return out


def fmt(m, s):
    return f"{m:.3f} +- {s:.3f}"


def main():
    seeds = [1, 2, 3, 4, 5]
    base_rows = []
    slcc_rows = []

    for sd in seeds:
        trace = gen_trace(sd)
        base_rows.append(run_policy(trace, "baseline", sd))
        slcc_rows.append(run_policy(trace, "slcc", sd))

    b = summarize(base_rows)
    a = summarize(slcc_rows)

    print("=== SLCC Demo (Synthetic but reproducible) ===")
    print("seeds:", seeds)
    print()
    print("baseline:")
    for k in ["throughput_rps", "p95_ms", "p99_ms", "slo_violation_rate", "avg_batch", "task_score"]:
        print(f"  {k}: {fmt(*b[k])}")
    print()
    print("slcc:")
    for k in ["throughput_rps", "p95_ms", "p99_ms", "slo_violation_rate", "avg_batch", "task_score"]:
        print(f"  {k}: {fmt(*a[k])}")

    print("\nimprovement (%):")
    def imp(higher_better, x0, x1):
        if x0 == 0:
            return 0.0
        return ((x1 - x0) / x0 * 100.0) if higher_better else ((x0 - x1) / x0 * 100.0)

    print(f"  throughput_rps: {imp(True, b['throughput_rps'][0], a['throughput_rps'][0]):.2f}%")
    print(f"  p95_ms:         {imp(False, b['p95_ms'][0], a['p95_ms'][0]):.2f}%")
    print(f"  p99_ms:         {imp(False, b['p99_ms'][0], a['p99_ms'][0]):.2f}%")
    print(f"  slo_violation:  {imp(False, b['slo_violation_rate'][0], a['slo_violation_rate'][0]):.2f}%")
    print(f"  task_score:     {imp(True, b['task_score'][0], a['task_score'][0]):.2f}%")


if __name__ == "__main__":
    main()
