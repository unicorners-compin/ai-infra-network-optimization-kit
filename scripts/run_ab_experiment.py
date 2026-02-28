#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path


def parse_simple_yaml(path: Path):
    data = {}
    section = None
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if not line.strip() or line.strip().startswith("#"):
                continue
            if not line.startswith(" ") and line.endswith(":"):
                section = line[:-1].strip()
                data[section] = {}
                continue
            if section and line.startswith("  ") and ":" in line:
                k, v = line.strip().split(":", 1)
                v = v.strip()
                if v.startswith("[") and v.endswith("]"):
                    items = [x.strip() for x in v[1:-1].split(",") if x.strip()]
                    parsed = []
                    for it in items:
                        parsed.append(int(it) if it.isdigit() else it)
                    data[section][k] = parsed
                elif v.lower() in ("true", "false"):
                    data[section][k] = v.lower() == "true"
                else:
                    if v.startswith('"') and v.endswith('"'):
                        v = v[1:-1]
                    if v.replace(".", "", 1).isdigit() and v.count(".") <= 1:
                        data[section][k] = float(v) if "." in v else int(v)
                    else:
                        data[section][k] = v
    return data


def run_remote(host, user, password, cmd):
    full = [
        "sshpass", "-p", password,
        "ssh", "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/tmp/codex_known_hosts",
        f"{user}@{host}",
        cmd,
    ]
    p = subprocess.run(full, capture_output=True, text=True)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def run_local(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, shell=True)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def sync_scripts_to_remote(project_root: Path, remote_cfg: dict, remote_workdir: str):
    host = remote_cfg["host"]
    user = remote_cfg["user"]
    password = remote_cfg["password"]
    q_workdir = shlex.quote(remote_workdir)

    mkdir_cmd = (
        f"sshpass -p {shlex.quote(password)} ssh -o StrictHostKeyChecking=no "
        f"-o UserKnownHostsFile=/tmp/codex_known_hosts {shlex.quote(user)}@{shlex.quote(host)} "
        f"{shlex.quote('mkdir -p ' + remote_workdir + '/scripts')}"
    )
    rc, out, err = run_local(mkdir_cmd)
    if rc != 0:
        raise RuntimeError(f"remote mkdir failed: {err or out}")

    scp_cmd = (
        f"sshpass -p {shlex.quote(password)} scp -q -o StrictHostKeyChecking=no "
        f"-o UserKnownHostsFile=/tmp/codex_known_hosts "
        f"{shlex.quote(str(project_root / 'scripts' / 'training_ab_runner.py'))} "
        f"{shlex.quote(user)}@{shlex.quote(host)}:{q_workdir}/scripts/"
    )
    rc, out, err = run_local(scp_cmd)
    if rc != 0:
        raise RuntimeError(f"scp failed: {err or out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = parse_simple_yaml(Path(args.config))
    remote = cfg["remote"]
    exp = cfg["experiment"]
    wl = cfg["workload"]
    stress = cfg.get("stress", {})
    runtime = cfg.get("runtime", {})

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(__file__).resolve().parents[1] / "results" / ts
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_csv = out_dir / "raw_results.csv"
    fields = [
        "timestamp", "policy", "seed", "repeat",
        "throughput_rps", "p95_ms", "p99_ms", "gpu_util", "cpu_util", "task_score",
        "raw_stdout", "raw_stderr", "returncode",
    ]

    project_root = Path(__file__).resolve().parents[1]
    remote_workdir = str(runtime.get("remote_workdir", "/tmp/ai_infra_network_opt"))
    if runtime.get("sync_scripts", False):
        sync_scripts_to_remote(project_root, remote, remote_workdir)

    # Optional stress setup
    if stress.get("enabled", False):
        iface = stress.get("iface", "eno2")
        delay = stress.get("delay_ms", 2)
        jitter = stress.get("jitter_ms", 1)
        loss = stress.get("loss_pct", 0.1)
        stress_cmd = (
            f"echo '{remote['password']}' | sudo -S tc qdisc replace dev {iface} root netem "
            f"delay {delay}ms {jitter}ms loss {loss}%"
        )
        run_remote(remote["host"], remote["user"], remote["password"], stress_cmd)

    policy_order = ["static", "heuristic", "slo_aware", "adaptive", "baseline"]
    policy_cmds = []
    for p in policy_order:
        key = f"{p}_cmd"
        if key in wl and wl[key]:
            policy_cmds.append((p, wl[key]))
    if not policy_cmds:
        raise RuntimeError("No policy commands found in workload config.")

    with raw_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()

        for seed in exp["seeds"]:
            for repeat in range(int(exp["repeats_per_seed"])):
                for policy, cmd in policy_cmds:
                    remote_cmd = (
                        f"export SEED={seed} WARMUP_SEC={exp['warmup_seconds']} TRIAL_SEC={exp['trial_seconds']}; "
                        f"cd {shlex.quote(remote_workdir)}; {cmd}"
                    )
                    rc, out, err = run_remote(remote["host"], remote["user"], remote["password"], remote_cmd)

                    metrics = {
                        "throughput_rps": "",
                        "p95_ms": "",
                        "p99_ms": "",
                        "gpu_util": "",
                        "cpu_util": "",
                        "task_score": "",
                    }

                    try:
                        last_line = out.splitlines()[-1] if out else ""
                        cleaned = last_line.replace('\\"', '"')
                        parsed = json.loads(cleaned)
                        for k in metrics:
                            metrics[k] = parsed.get(k, "")
                    except Exception:
                        pass

                    row = {
                        "timestamp": dt.datetime.now().isoformat(),
                        "policy": policy,
                        "seed": seed,
                        "repeat": repeat,
                        **metrics,
                        "raw_stdout": out.replace("\n", "\\n"),
                        "raw_stderr": err.replace("\n", "\\n"),
                        "returncode": rc,
                    }
                    w.writerow(row)

    # Remove stress if set
    if stress.get("enabled", False):
        iface = stress.get("iface", "eno2")
        clear_cmd = f"echo '{remote['password']}' | sudo -S tc qdisc del dev {iface} root || true"
        run_remote(remote["host"], remote["user"], remote["password"], clear_cmd)

    latest = out_dir.parent / "latest"
    if latest.exists() or latest.is_symlink():
        latest.unlink()
    latest.symlink_to(out_dir, target_is_directory=True)

    print(str(raw_csv))


if __name__ == "__main__":
    main()
