"""Check the M6 reward, both resolved plans and the trusted parent with CUDA hidden."""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import asdict
from math import isclose
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

from train_g1_curriculum import (
    STOP_PARENT, TASK, configure, load_parent_state, register_resume_task, require_unitree_checkout,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from scripts.train import TrainConfig

PARENT_RATE = 7.59375e-5
BASELINE_REWARD = b"func: !!python/name:src.tasks.velocity.mdp.rewards.track_linear_velocity ''"
TREATMENT_REWARD = b"func: !!python/name:g1_tracking_reward.track_zero_twist_velocity ''"


def check_rewards(control: TrainConfig, treatment: TrainConfig) -> None:
    import torch

    twist = torch.tensor([
        [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0],
        [0.25, 0, 0], [0.75, 0, 0], [1e-6, 0, 0], [0, 1e-6, 0], [0, 0, 1e-6],
    ])
    velocity = torch.tensor([
        [0.10, 0, 0], [0, -0.20, 0], [0, 0, 0.30], [0, 0, 0], [0.10, -0.20, 0.30],
        [0.10, 0.20, 0.30], [0.50, 0, 0], [0.10, 0.20, 0], [0.10, 0.20, 0], [0.10, 0.20, 0],
    ])
    env = cast("ManagerBasedRlEnv", SimpleNamespace(
        scene={"robot": SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=velocity))},
        command_manager=SimpleNamespace(get_command=lambda name: twist if name == "twist" else None),
    ))
    terms = [config.env.rewards["track_linear_velocity"] for config in (control, treatment)]
    before, after = (term.func(env, **term.params) for term in terms)
    planar_sq = (twist[:, :2] - velocity[:, :2]).square().sum(dim=1)
    vertical_sq = velocity[:, 2].square()
    extra = torch.tensor([True, True, False, False, True, False, False, False, False, False])
    torch.testing.assert_close(before, torch.exp(-(planar_sq + 2 * vertical_sq) / 0.25), rtol=0, atol=2e-7)
    torch.testing.assert_close(after, torch.exp(-((1 + extra) * planar_sq + 2 * vertical_sq) / 0.25), rtol=0, atol=2e-7)
    if not torch.equal(before[~extra], after[~extra]) or not (after[extra] < before[extra]).all():
        raise ValueError("Only planar motion at exactly zero twist may change the reward.")
    print(f"Verified {len(twist)} reward cases; at zero twist and 0.10 m/s planar speed: "
          f"{before[0]:.6f} (control), {after[0]:.6f} (treatment).")


def check_plans(control: TrainConfig, treatment: TrainConfig, archived: Path, output: Path) -> None:
    from mjlab.utils.os import dump_yaml
    from yaml import full_load

    m5_env = (archived / "env.yaml").read_bytes()
    m5_agent = full_load((archived / "agent.yaml").read_text())
    if m5_env.count(BASELINE_REWARD) != 1:
        raise ValueError("Missing unique pinned linear tracking reward in the archived M5 environment.")
    for config, arm, expected_env in (
        (control, "stop-control", m5_env),
        (treatment, "stop-settling", m5_env.replace(BASELINE_REWARD, TREATMENT_REWARD)),
    ):
        plan = output / f"{arm}-planned"
        plan.mkdir()
        env_path, agent_path = plan / "env.yaml", plan / "agent.yaml"
        dump_yaml(env_path, asdict(config.env))
        dump_yaml(agent_path, asdict(config.agent))
        expected_agent = dict(
            m5_agent, run_name=f"g1-m6-{arm}", load_run=rf"^{re.escape(STOP_PARENT.run)}$",
            load_checkpoint=rf"^model_{STOP_PARENT.iteration}\.pt$",
        )
        if env_path.read_bytes() != expected_env or full_load(agent_path.read_text()) != expected_agent:
            raise ValueError(f"Unexpected resolved config delta for {arm}.")
    print("Both resolved plans match archived M5 except for run/resume IDs and the treatment reward callable.")


def smoke_resume(treatment: TrainConfig, parent_checkpoint: Path, output: Path) -> None:
    from scripts.train import run_train

    from check_smoke import inspect_run

    parent = STOP_PARENT
    state = load_parent_state(parent_checkpoint, parent)
    parent_dir = output / parent.run
    parent_dir.mkdir()
    copyfile(parent_checkpoint, parent_dir / f"model_{parent.iteration}.pt")
    smoke = output / "cpu-smoke"
    treatment.env.scene.num_envs = 1
    treatment.agent.max_iterations = 1
    run_train(register_resume_task(treatment), treatment, smoke)
    counter, steps, counts = inspect_run(smoke)
    rollout = treatment.agent.num_steps_per_env
    expected_counts = tuple(
        int(state[f"{role}_state_dict"]["obs_normalizer.count"]) + rollout for role in ("actor", "critic")
    )
    parent_steps = {int(parameter["step"]) for parameter in state["optimizer_state_dict"]["state"].values()}
    optimizer_updates = treatment.agent.algorithm.num_mini_batches * treatment.agent.algorithm.num_learning_epochs
    if (
        not (smoke / f"model_{parent.iteration}.pt").is_file()
        or counter != parent.counter + rollout
        or steps != {step + optimizer_updates for step in parent_steps}
        or counts != expected_counts
    ):
        raise ValueError("CPU smoke did not advance the expected resume counters.")
    print("CPU smoke passed: resumed one update, saved a checkpoint and exported ONNX.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent_checkpoint", type=Path)
    parser.add_argument("archived_plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true", help="add exactly one one-world CPU update")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    require_unitree_checkout()

    import mjlab.tasks
    import src.tasks
    import torch
    from scripts.train import TrainConfig

    if torch.cuda.is_available():
        raise RuntimeError("The stop-settling preflight must be CPU-only.")
    torch.set_num_threads(1)
    state = load_parent_state(args.parent_checkpoint, STOP_PARENT)
    (optimizer_group,) = state["optimizer_state_dict"]["param_groups"]
    if not isclose(optimizer_group["lr"], PARENT_RATE, rel_tol=1e-12):
        raise ValueError("Unexpected saved optimizer rate in the M5 checkpoint.")
    print(f"Verified M5 checkpoint, iteration {STOP_PARENT.iteration}, counter {STOP_PARENT.counter}, "
          f"optimizer rate {optimizer_group['lr']:.9g}.")
    control, treatment = TrainConfig.from_task(TASK), TrainConfig.from_task(TASK)
    configure(control, "stop-control", "g1-m6-stop-control")
    configure(treatment, "stop-settling", "g1-m6-stop-settling")
    check_rewards(control, treatment)
    args.output.mkdir(parents=True, exist_ok=False)
    check_plans(control, treatment, args.archived_plan, args.output)
    if args.smoke:
        smoke_resume(treatment, args.parent_checkpoint, args.output)


if __name__ == "__main__":
    main()
