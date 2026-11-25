"""Launch one bounded G1 profile on an already approved Linux CUDA Pod."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import mkdtemp
from time import perf_counter

TASK = "Unitree-G1-Flat"
UNITREE_REV = "1425b15f73bd4095f0df53709d7c389c3eb9e790"
SEED = 42
STEPS = 24
DECIMATION = 4
WINDOWS = 4
FAILURE = re.compile(r"\boverflow\b|\bout of memory\b|\bnon[- ]finite\b", re.IGNORECASE)


def training_args(worlds: int, name: str) -> list[str]:
    return [
        "scripts/train.py", TASK, "--gpu-ids", "[0]", f"--env.scene.num-envs={worlds}",
        "--agent.logger=tensorboard", f"--agent.seed={SEED}", f"--agent.max-iterations={WINDOWS}",
        "--video=False", f"--agent.run-name={name}",
    ]


def check_windows(seconds: Sequence[float]) -> None:
    if len(seconds) != WINDOWS or any(not math.isfinite(value) or value <= 0 for value in seconds):
        raise ValueError(f"Expected {WINDOWS} positive, finite windows; got {seconds}")


def throughput(worlds: int, seconds: Sequence[float]) -> dict[str, object]:
    check_windows(seconds)
    transitions = [worlds * STEPS / value for value in seconds[1:]]
    return {
        "warmup_seconds": seconds[0],
        "window_seconds": list(seconds[1:]),
        "transitions_per_second": transitions,
        "median_transitions_per_second": median(transitions),
        "median_physics_steps_per_second": DECIMATION * median(transitions),
    }


def read_ppo_windows(run: Path) -> tuple[list[float], list[float]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(run), size_guidance={"scalars": 0}).Reload()
    tags = events.Tags()["scalars"]
    if not {"Loss/value", "Loss/surrogate", "Loss/entropy"}.issubset(tags):
        raise ValueError("Missing PPO losses")
    for tag in tags:
        if any(not math.isfinite(event.value) for event in events.Scalars(tag)):
            raise ValueError(f"Non-finite TensorBoard scalar: {tag}")

    def times(tag: str) -> list[float]:
        scalars = events.Scalars(tag)
        if [event.step for event in scalars] != list(range(WINDOWS)):
            raise ValueError(f"Missing or repeated iteration in {tag}")
        return [event.value for event in scalars]

    return times("Perf/collection_time"), times("Perf/learning_time")


def gpu_samples(path: Path, total_mib: int) -> dict[str, int | float]:
    with path.open(newline="") as stream:
        samples = [(int(memory), int(utilization)) for _, memory, utilization in csv.reader(stream)]
    if not samples or any(
        not (0 <= memory <= total_mib and 0 <= utilization <= 100) for memory, utilization in samples
    ):
        raise ValueError("Missing or invalid GPU samples")
    peak = max(memory for memory, _ in samples)
    return {
        "samples": len(samples),
        "peak_device_memory_mib": peak,
        "total_device_memory_mib": total_mib,
        "headroom_fraction": (total_mib - peak) / total_mib,
        "median_utilization_percent": median(utilization for _, utilization in samples),
    }


def run_stage(args: Sequence[str], checkout: Path, log: Path, environment: dict[str, str]) -> None:
    print(f"Running {log.stem}; see {log}", flush=True)
    with log.open("w") as stream:
        subprocess.run(
            [sys.executable, "-u", *args], cwd=checkout, env=environment, check=True,
            stdout=stream, stderr=subprocess.STDOUT, timeout=300,
        )
    if match := FAILURE.search(log.read_text()):
        raise RuntimeError(f"{match.group()} reported in {log}; do not increase world count")


def clean_checkout(status: str) -> bool:
    return all(
        entry.startswith("?? ") and entry.endswith(".pyc") and "__pycache__" in Path(entry[3:]).parts
        for entry in status.split("\0") if entry
    )


def profile(checkout: Path, output_root: Path, worlds: int) -> Path:
    if sys.platform != "linux" or sys.version_info[:2] != (3, 11):
        raise RuntimeError("Run the profile using the locked Linux Python 3.11 environment")
    git = ["git", "-C", str(checkout)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output([*git, "status", "--porcelain", "-z", "-uall"], text=True)
    if revision != UNITREE_REV or not clean_checkout(status):
        raise RuntimeError("Expected a clean, pinned Unitree checkout")
    pins = {
        "mjlab": "1.2.0", "mujoco": "3.5.0", "mujoco-warp": "3.5.0",
        "rsl-rl-lib": "5.0.1", "scipy": "1.16.3", "torch": "2.9.0+cu128", "warp-lang": "1.12.0+cu12",
    }
    if any(version(package) != pin for package, pin in pins.items()):
        raise RuntimeError("The installed runtime does not match the profile pins")
    inventory = subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total",
        "--format=csv,noheader,nounits",
    ], text=True)
    devices = list(csv.reader(inventory.splitlines(), skipinitialspace=True))
    if len(devices) != 1 or devices[0][:2] != ["NVIDIA RTX PRO 4500 Blackwell", "12.0"]:
        raise RuntimeError(f"Expected one RTX PRO 4500 Blackwell; found {inventory.strip()}")
    gpu_name, compute, driver, total_mib = devices[0]
    total_memory = int(total_mib)
    if subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits",
    ], text=True).strip():
        raise RuntimeError("GPU already has a compute process; profile on an idle Pod")

    source = Path(__file__).resolve().parent
    output_root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix=f"g1-{worlds}-", dir=output_root))
    env = os.environ | {
        "PYTHONPATH": str(checkout), "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "0",
        "WANDB_MODE": "disabled",
    }
    env.pop("MUJOCO_GL", None)
    env.pop("PYOPENGL_PLATFORM", None)
    env_args = [str(source / "profile_environment.py"), str(worlds), str(output)]
    ppo_args = training_args(worlds, output.name)
    start = perf_counter()
    with (output / "gpu.csv").open("w") as stream:
        sampler = subprocess.Popen([
            "nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits", "--loop-ms=200",
        ], stdout=stream, stderr=subprocess.STDOUT)
        try:
            run_stage(env_args, checkout, output / "environment.log", env)
            run_stage(ppo_args, checkout, output / "ppo.log", env)
            if sampler.poll() is not None:
                raise RuntimeError("GPU telemetry stopped before profiling finished")
        finally:
            sampler.terminate()
            sampler.wait(timeout=5)
    elapsed = perf_counter() - start

    runs = list((checkout / "logs/rsl_rl/g1_velocity").glob(f"*_{output.name}"))
    if len(runs) != 1:
        raise RuntimeError(f"Expected one upstream training log directory, got {runs}")
    ppo_run = output / "ppo"
    shutil.move(runs[0], ppo_run)
    environment_result = json.loads((output / "environment.json").read_text())
    collection, learning = read_ppo_windows(ppo_run)
    check_windows(learning)
    summary = {
        "schema_version": 1, "task": TASK, "unitree_revision": revision, "seed": SEED,
        "worlds": worlds, "steps_per_window": STEPS, "decimation": DECIMATION,
        "runtime": pins, "python": sys.version.split()[0],
        "gpu": {"name": gpu_name, "compute_capability": compute, "driver": driver},
        "source_sha256": {
            name: hashlib.sha256((source / name).read_bytes()).hexdigest()
            for name in ("profile_g1.py", "profile_environment.py", "requirements-cu128.lock")
        },
        "commands": {"environment": env_args, "ppo": ppo_args},
        "elapsed_seconds_including_startup_and_saves": elapsed,
        "environment_cuda_graphs": environment_result["cuda_graphs"],
        "environment_only": throughput(worlds, environment_result["window_seconds"]),
        "ppo_collection": throughput(worlds, collection),
        "ppo_learning_seconds": learning[1:],
        "ppo_collection_plus_learning": throughput(worlds, [sum(pair) for pair in zip(collection, learning, strict=True)]),
        "gpu_samples_at_200ms": gpu_samples(output / "gpu.csv", total_memory),
    }
    result = output / "summary.json"
    result.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", required=True, type=Path, help="Pinned full Unitree checkout")
    parser.add_argument("--output-root", required=True, type=Path, help="Directory on /workspace")
    parser.add_argument("--worlds", type=int, choices=(512, 1024), default=512)
    args = parser.parse_args()
    print(profile(args.checkout.resolve(), args.output_root.resolve(), args.worlds))


if __name__ == "__main__":
    main()
