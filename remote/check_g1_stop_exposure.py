"""CPU-only preflight for single-actor M6 command exposure; no GPU launch mode."""

from __future__ import annotations

import argparse
import json
import os
import platform
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

from train_g1_curriculum import (
    SEED, STOP_PARENT, TASK, configure, load_parent_state, require_unitree_checkout, resolved_env_snapshot,
)

if TYPE_CHECKING:
    from scripts.train import TrainConfig
    from torch import Tensor

SMOKE_WORLDS = 16
SMOKE_SECONDS = 18
COMMAND_COLUMNS = slice(6, 9)
PHASE_COLUMNS = slice(9, 11)
ACTION_COLUMNS = slice(69, 98)
SINGLE_ACTOR_OPS = ("Sub", "Div", "Gemm", "Elu", "Gemm", "Elu", "Gemm", "Elu", "Gemm")


class ExposureRollout(TypedDict):
    initial_forward_commands_mps: list[float]
    initial_standing_draws: list[bool]
    resets_after_start: int
    eligible_walk_resamples: int
    zero_policy_samples: int
    moving_to_zero: int
    stop_events: list[dict[str, float]]


def check_rollout(cfg: TrainConfig, actor_state: dict[str, Tensor]) -> ExposureRollout:
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from rsl_rl.models import MLPModel

    from g1_stop_exposure import MIN_FORWARD_SPEED_MPS

    env_cfg = deepcopy(cfg.env)
    env_cfg.scene.num_envs = SMOKE_WORLDS
    env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu")
    try:
        with torch.inference_mode():
            obs, _ = env.reset(seed=SEED)
            model = MLPModel(
                obs=obs, obs_groups=cfg.agent.obs_groups, obs_set="actor", output_dim=29,
                hidden_dims=cfg.agent.actor.hidden_dims, activation=cfg.agent.actor.activation,
                obs_normalization=cfg.agent.actor.obs_normalization,
                distribution_cfg=deepcopy(cfg.agent.actor.distribution_cfg),
            )
            model.load_state_dict(actor_state, strict=True)
            model.eval()
            term = env.command_manager.get_term("twist")
            initial_commands = term.command[:, 0].tolist()
            initial_standing = term.is_standing_env.tolist()
            phase_period = env_cfg.observations["actor"].terms["phase"].params["period"]
            robot = env.scene["robot"]
            exposures = zero_steps = resets = 0
            stops: list[dict[str, float]] = []
            for _ in range(round(SMOKE_SECONDS / env.step_dt)):
                counter = term.command_counter.clone()
                previous = term.command[:, 0].clone()
                action = model(obs)
                obs, reward, terminated, timeout, _ = env.step(action)
                reset = terminated | timeout
                resets += int(reset.sum())
                zero = term.command[:, 0] == 0
                zero_steps += int(zero.sum())
                speed = robot.data.root_link_lin_vel_b[:, 0]
                eligible = (~reset & (term.command_counter == counter + 1) & (previous > 0)
                            & (speed >= MIN_FORWARD_SPEED_MPS))
                exposures += int(eligible.sum())
                if not torch.isfinite(reward).all() or not torch.isfinite(obs["actor"]).all():
                    raise ValueError("Nonfinite output in the stop-exposure rollout.")
                switched = eligible & zero
                if switched.any():
                    stopped_obs = obs["actor"][switched]
                    if stopped_obs[:, COMMAND_COLUMNS].any() or stopped_obs[:, PHASE_COLUMNS].any():
                        raise ValueError("A sampled stop must reach the actor as exact zero command and phase.")
                    torch.testing.assert_close(stopped_obs[:, ACTION_COLUMNS], action[switched], rtol=0, atol=0)
                    for command, actual, elapsed, dwell in zip(
                        previous[switched].tolist(), speed[switched].tolist(),
                        env.episode_length_buf[switched].tolist(), term.time_left[switched].tolist(), strict=True,
                    ):
                        stops.append({"incoming_command_mps": command, "incoming_forward_speed_mps": actual,
                                      "episode_time_s": elapsed * env.step_dt,
                                      "unmasked_phase_cycles": (elapsed * env.step_dt) % phase_period / phase_period,
                                      "sampled_zero_dwell_s": dwell})
            recorded = tuple(int(term.metrics[name].sum()) for name in
                             ("eligible_walk_resamples", "moving_to_zero", "standing_resets"))
            observed = (exposures, len(stops), sum(initial_standing))
            if not resets and recorded != observed:
                raise ValueError(f"Command-term telemetry {recorded} differs from observed events {observed}.")
            return {"initial_forward_commands_mps": initial_commands,
                    "initial_standing_draws": initial_standing, "resets_after_start": resets,
                    "eligible_walk_resamples": exposures, "zero_policy_samples": zero_steps,
                    "moving_to_zero": len(stops), "stop_events": stops}
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent_checkpoint", type=Path)
    parser.add_argument("archived_m5_env", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    require_unitree_checkout()

    import mjlab.tasks
    import onnx
    import src.tasks
    import torch
    from mjlab.utils.os import dump_yaml
    from scripts.train import TrainConfig

    from check_g1_stop_settling import smoke_resume
    from g1_stop_exposure import BASE_STOP_PROBABILITY, MOVING_STOP_PROBABILITY, StopExposureCommandCfg

    if torch.cuda.is_available():
        raise RuntimeError("The stop-exposure preflight must be CPU-only.")
    torch.set_num_threads(1)
    parent = load_parent_state(args.parent_checkpoint, STOP_PARENT)
    args.output.mkdir(parents=True, exist_ok=False)
    baseline = TrainConfig.from_task(TASK)
    configure(baseline, "stop-control", "m6-archived-m5-environment")
    baseline_path = args.output / "m5-env.yaml"
    baseline_env, baseline_agent = resolved_env_snapshot(baseline.env), asdict(baseline.agent)
    dump_yaml(baseline_path, baseline_env)
    archived = args.archived_m5_env.read_bytes()
    if baseline_path.read_bytes() != archived:
        legacy_path = args.output / "m5-legacy-env.yaml"
        dump_yaml(legacy_path, asdict(baseline.env))
        if legacy_path.read_bytes() != archived:
            raise ValueError("Base environment differs from the archived M5 plan.")
    plans: dict[str, str] = {}
    rollouts: dict[str, ExposureRollout] = {}
    configs: dict[str, TrainConfig] = {}
    for arm, probability in (("exposure-control", BASE_STOP_PROBABILITY), ("exposure-stops", MOVING_STOP_PROBABILITY)):
        cfg = TrainConfig.from_task(TASK)
        run_name = f"g1-m6-single-{arm}"
        configure(cfg, arm, run_name)
        after = resolved_env_snapshot(cfg.env)
        if (type(cfg.env.commands["twist"]) is not StopExposureCommandCfg
            or after["commands"]["twist"].pop("moving_stop_probability") != probability
            or baseline_env != after or asdict(cfg.agent) != dict(baseline_agent, run_name=run_name)):
            raise ValueError("Only the training twist sampler may differ from M5.")
        arm_dir = args.output / f"{arm}-planned"
        arm_dir.mkdir()
        for name, data in (("env.yaml", resolved_env_snapshot(cfg.env)), ("agent.yaml", asdict(cfg.agent))):
            dump_yaml(arm_dir / name, data)
            plans[f"{arm}/{name}"] = sha256((arm_dir / name).read_bytes()).hexdigest()
        rollouts[arm] = check_rollout(cfg, parent["actor_state_dict"])
        configs[arm] = cfg

    report = {"platform": platform.platform(), "device": "cpu", "seed": SEED, "num_worlds": SMOKE_WORLDS,
              "seconds_per_arm": SMOKE_SECONDS, "parent_sha256": STOP_PARENT.sha256, "yaml_sha256": plans,
              "rollouts": rollouts}
    (args.output / "exposure.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    control, exposure = rollouts["exposure-control"], rollouts["exposure-stops"]
    if (control["initial_forward_commands_mps"] != exposure["initial_forward_commands_mps"]
        or control["initial_standing_draws"] != exposure["initial_standing_draws"]
        or not 0 < control["moving_to_zero"] < exposure["moving_to_zero"]):
        raise ValueError("CPU rollout did not show more moving-to-zero transitions with matched initial commands.")
    print(f"Verified moving-to-zero transitions: {control['moving_to_zero']} control, {exposure['moving_to_zero']} exposure.")
    smoke_resume(configs["exposure-stops"], args.parent_checkpoint, args.output)
    graph = onnx.load(args.output / "cpu-smoke/policy.onnx", load_external_data=False).graph
    if tuple(node.op_type for node in graph.node) != SINGLE_ACTOR_OPS:
        raise ValueError("Expected the upstream normalized single-MLP actor export.")


if __name__ == "__main__":
    main()
