"""Verify both fast-forward rewards and smoke-test a single CPU update from the approved parent."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

from train_g1_curriculum import (
    FAST_FORWARD_PARENT, TASK, configure, load_parent_state, register_resume_task, require_unitree_checkout,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from scripts.train import TrainConfig


def check_rewards(control: TrainConfig, treatment: TrainConfig) -> None:
    import torch

    commands = torch.tensor([0.0, 0.20, 0.50, 0.625, 0.75, 0.75, 0.80, 0.75, 0.75, 0.75])
    forward_error = torch.tensor([0.15, -0.10, 0.15, 0.10, 0.10, -0.10, 0.20, 0.0, 0.0, 0.0])
    lateral = torch.tensor([0.04] * 7 + [0.0, 0.2, 0.0])
    vertical = torch.tensor([-0.02] * 7 + [0.0, 0.0, 0.3])
    zeros = torch.zeros_like(commands)
    twist = torch.stack((commands, zeros, zeros), dim=1)
    velocity = torch.stack((commands - forward_error, lateral, vertical), dim=1)
    env = cast("ManagerBasedRlEnv", SimpleNamespace(
        scene={"robot": SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=velocity))},
        command_manager=SimpleNamespace(get_command=lambda name: twist if name == "twist" else None),
    ))
    term_control = control.env.rewards["track_linear_velocity"]
    term_treatment = treatment.env.rewards["track_linear_velocity"]
    before = term_control.func(env, **term_control.params)
    after = term_treatment.func(env, **term_treatment.params)
    weight = torch.tensor([1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0])
    forward_sq = (twist[:, 0] - velocity[:, 0]).square()
    other = lateral.square() + 2 * vertical.square()
    torch.testing.assert_close(before, torch.exp(-(forward_sq + other) / 0.25), rtol=0, atol=2e-7)
    torch.testing.assert_close(after, torch.exp(-(weight * forward_sq + other) / 0.25), rtol=0, atol=2e-7)
    unchanged = (weight == 1) | (forward_error == 0)
    if not torch.equal(before[unchanged], after[unchanged]) or not (after[~unchanged] < before[~unchanged]).all():
        raise ValueError("Reward must change only for nonzero fast-forward error.")
    print(f"Verified {len(commands)} reward cases; at +0.75 m/s and 0.10 m/s underspeed: "
          f"{before[4]:.6f} (control), {after[4]:.6f} (treatment).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent_checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    require_unitree_checkout()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import mjlab.tasks
    import src.tasks
    import torch
    from scripts.train import TrainConfig, run_train

    from check_smoke import inspect_run

    if torch.cuda.is_available():
        raise RuntimeError("The preflight must run on CPU only.")
    torch.set_num_threads(1)
    control, treatment = TrainConfig.from_task(TASK), TrainConfig.from_task(TASK)
    configure(control, "fast-forward-control", "g1-m5-fast-forward-control")
    configure(treatment, "fast-forward-tracking", "g1-m5-fast-forward-tracking")
    parent = FAST_FORWARD_PARENT
    state = load_parent_state(args.parent_checkpoint, parent)
    check_rewards(control, treatment)

    args.output.mkdir(parents=True, exist_ok=False)
    parent_dir = args.output / parent.run
    parent_dir.mkdir()
    copyfile(args.parent_checkpoint, parent_dir / f"model_{parent.iteration}.pt")
    smoke = args.output / "cpu-smoke"
    treatment.env.scene.num_envs = 1
    treatment.agent.max_iterations = 1
    run_train(register_resume_task(treatment), treatment, smoke)
    counter, steps, counts = inspect_run(smoke)
    rollout = treatment.agent.num_steps_per_env
    expected_counts = tuple(
        int(state[f"{role}_state_dict"]["obs_normalizer.count"]) + rollout for role in ("actor", "critic")
    )
    optimizer_steps = {int(parameter["step"]) for parameter in state["optimizer_state_dict"]["state"].values()}
    optimizer_updates = treatment.agent.algorithm.num_mini_batches * treatment.agent.algorithm.num_learning_epochs
    if (
        not (smoke / f"model_{parent.iteration}.pt").is_file()
        or counter != parent.counter + rollout
        or steps != {step + optimizer_updates for step in optimizer_steps}
        or counts != expected_counts
    ):
        raise ValueError("CPU smoke did not advance the expected resume counters.")
    print("CPU preflight passed: checkpoint resumed for one update, then saved and exported to ONNX.")


if __name__ == "__main__":
    main()
