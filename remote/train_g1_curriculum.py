"""Resume the paired M4 curriculum experiment using the pinned Unitree trainer."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from profile_g1 import SEED, STEPS, TASK, UNITREE_REV, clean_checkout

if TYPE_CHECKING:
    from scripts.train import TrainConfig

Arm = Literal["control", "delayed"]
PARENT_RUN = "2026-11-26_13-51-44_g1-512-seed42-resume-CdRNg3"
PARENT_ITERATION = 4900
PARENT_COUNTER = 117_648
PARENT_SHA256 = "71049fcc7aaab1c3aaa33c257c892e1514b992e29fe982a5d23068bf5d04e16e"
UPDATES = 300
WORLDS = 512
EXPANSION_COUNTER = 120_000
FINAL_COUNTER = PARENT_COUNTER + UPDATES * STEPS


def configure(cfg: TrainConfig, arm: Arm, run_name: str) -> None:
    stages = cfg.env.curriculum["command_vel"].params["velocity_stages"]
    if stages != [
        {"step": 0, "lin_vel_x": (-0.5, 1.0), "lin_vel_y": (-0.5, 0.5), "ang_vel_z": (-1.0, 1.0)},
        {"step": EXPANSION_COUNTER, "lin_vel_x": (-1.0, 2.0), "lin_vel_y": (-1.0, 1.0)},
    ] or cfg.agent.num_steps_per_env != STEPS or cfg.agent.save_interval != 100:
        raise ValueError("Unexpected upstream G1 curriculum or rollout settings.")

    ranges = cfg.env.commands["twist"].ranges
    # The startup reset runs at counter zero, before the strict stage-one test.
    ranges.lin_vel_x = stages[0]["lin_vel_x"]
    ranges.lin_vel_y = stages[0]["lin_vel_y"]
    if arm == "delayed":
        stages[1]["step"] = FINAL_COUNTER

    cfg.env.scene.num_envs = WORLDS
    cfg.env.seed = cfg.agent.seed = SEED
    cfg.agent.max_iterations = UPDATES
    cfg.agent.logger = "tensorboard"
    cfg.agent.run_name = run_name
    cfg.agent.resume = True
    cfg.agent.load_run = rf"^{re.escape(PARENT_RUN)}$"
    cfg.agent.load_checkpoint = rf"^model_{PARENT_ITERATION}\.pt$"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("control", "delayed"))
    parser.add_argument("run_name")
    parser.add_argument("--resolve-only", type=Path, metavar="CONFIG_DIR")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_name):
        parser.error("run name must contain only letters, digits, underscores or hyphens")

    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain", "-z", "-uall"], text=True)
    if revision != UNITREE_REV or not clean_checkout(status):
        raise ValueError("Run from the clean, pinned Unitree checkout.")
    sys.path.insert(0, str(Path.cwd()))

    import mjlab.tasks
    import src.tasks
    from mjlab.utils.os import dump_yaml
    from scripts.train import TrainConfig, launch_training

    cfg = TrainConfig.from_task(TASK)
    configure(cfg, args.arm, args.run_name)
    if args.resolve_only is not None:
        args.resolve_only.mkdir(parents=True, exist_ok=False)
        dump_yaml(args.resolve_only / "env.yaml", asdict(cfg.env))
        dump_yaml(args.resolve_only / "agent.yaml", asdict(cfg.agent))
        return

    import torch

    if sys.platform != "linux" or sys.version_info[:2] != (3, 11):
        raise RuntimeError("Training requires the locked Linux Python 3.11 runtime.")
    if torch.__version__ != "2.9.0+cu128" or torch.cuda.device_count() != 1:
        raise RuntimeError("Training requires the pinned Torch build and exactly one visible GPU.")
    log_root = Path("logs/rsl_rl") / cfg.agent.experiment_name
    if any(log_root.glob(f"*_{args.run_name}")):
        raise ValueError(f"Run name already exists: {args.run_name}")
    parent = log_root / PARENT_RUN / f"model_{PARENT_ITERATION}.pt"
    with parent.open("rb") as stream:
        if sha256(stream.read()).hexdigest() != PARENT_SHA256:
            raise ValueError("Parent checkpoint checksum mismatch.")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    if state["iter"] != PARENT_ITERATION or state["infos"]["env_state"]["common_step_counter"] != PARENT_COUNTER:
        raise ValueError("Parent iteration or curriculum counter mismatch.")
    launch_training(TASK, cfg)


if __name__ == "__main__":
    main()
