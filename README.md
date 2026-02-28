# Single-Node Cross-Plane Experiment Kit

This kit is for paper-style A/B validation on a single server (no cluster required).

## Goal
- Compare multiple policies (`static`, `heuristic`, `slo_aware`, `adaptive`) under controlled network stress.
- Report both system and task metrics with multi-seed statistics.

## Directory
- `configs/experiment.yaml`: experiment settings
- `scripts/run_ab_experiment.py`: run multi-policy trials and collect raw metrics
- `scripts/analyze_ab.py`: compute mean/std/improvement/95% CI
- `scripts/remote_probe.sh`: quick remote hardware/software probe
- `scripts/training_ab_runner.py`: minimal train-loop benchmark for baseline/adaptive
- `results/`: raw and summarized outputs

## Quick Start
1. Edit `configs/experiment.yaml` to set remote host and your workload commands.
   - Set `remote.password` to your actual SSH password locally (do not commit secrets).
   - Current default workload is training mode (`training_ab_runner.py`) with baseline/adaptive policies.
2. Run hardware probe:
   ```bash
   bash scripts/remote_probe.sh
   ```
3. Run experiment:
   ```bash
   python3 scripts/run_ab_experiment.py --config configs/experiment.yaml
   ```
4. Analyze:
   ```bash
   python3 scripts/analyze_ab.py --input results/latest/raw_results.csv --output results/latest/summary.csv --reference-policy static
   ```

## What You Need To Fill
- `baseline_cmd`: your fixed-policy inference/training command
- `adaptive_cmd`: your DPU-feature-driven adaptive command

Both commands should print one-line JSON to stdout with keys:
- `throughput_rps`
- `p95_ms`
- `p99_ms`
- `gpu_util`
- `cpu_util`
- `task_score` (accuracy/F1/reward; choose one and keep consistent)

Example JSON line:
```json
{"throughput_rps": 8234.1, "p95_ms": 8.3, "p99_ms": 15.7, "gpu_util": 72.0, "cpu_util": 61.5, "task_score": 0.913}
```

## Notes
- This kit is intentionally lightweight and paper-oriented.
- It is valid for systems papers to show single-node controlled experiments with reproducible seeds and confidence intervals.
