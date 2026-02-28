# Experiment Matrix (Paper-ready)

## Fixed
- Hardware: single node (192.168.0.2), DPU present at `0000:a8:00.0`
- Seeds: 1,2,3,4,5
- Trial: warmup 10s + measure 60s

## Variable Axes
1. Policy
- baseline (fixed batching/routing)
- adaptive (DPU-feature-driven)

2. Network Stress (optional)
- none
- delay 2ms jitter 1ms loss 0.1%
- delay 5ms jitter 2ms loss 0.5%

3. Offered Load
- low
- medium
- bursty high

## Report
- Throughput (rps)
- p95/p99 latency
- GPU utilization
- CPU utilization
- Task score (accuracy/F1/reward)

## Statistics
- Mean +- std
- 95% CI
- Relative improvement (%)
