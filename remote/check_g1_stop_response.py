"""Probe the stop-margin reward on pinned MJLab, with CUDA disabled."""

from __future__ import annotations

from argparse import ArgumentParser
from copy import deepcopy
from importlib.metadata import version
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

from check_g1_walk_retention import WIDE_RESPONSE_WORLDS
from train_g1_curriculum import SEED, STOP_PARENT, TASK, configure, load_parent_state, require_unitree_checkout

if TYPE_CHECKING:
    from scripts.train import TrainConfig
    from torch import Tensor

PROBE_WORLDS = 16
COHORT_PROBE_WORLDS = 54
PROBE_TICKS = 900


def probe(cfg: TrainConfig, actor_state: dict[str, Tensor], warm: tuple[Path, str], worlds: int, seed: int) -> dict:
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from rsl_rl.models import MLPModel

    from g1_stop_cohort import COHORT_PROTOCOL, StopCohortCommand
    from g1_stop_response import COST_NAME, PHASE_TICKS, StopResponseCommand
    from g1_walk_retention import warm_start

    cfg.env.scene.num_envs = worlds
    cfg.env.seed = seed
    env = ManagerBasedRlEnv(cfg=cfg.env, device="cpu")
    try:
        with torch.inference_mode():
            obs, _ = env.reset(seed=seed)
            model = MLPModel(obs=obs, obs_groups=cfg.agent.obs_groups, obs_set="actor", output_dim=29,
                             hidden_dims=cfg.agent.actor.hidden_dims, activation=cfg.agent.actor.activation,
                             obs_normalization=cfg.agent.actor.obs_normalization,
                             distribution_cfg=deepcopy(cfg.agent.actor.distribution_cfg))
            model.load_state_dict(actor_state, strict=True)
            warm_start(SimpleNamespace(actor=model), *warm)
            model.eval()
            term = env.command_manager.get_term("twist")
            if not isinstance(term, StopResponseCommand):
                raise ValueError("Missing stop-response sampler.")
            reward_index = env.reward_manager.active_terms.index(COST_NAME)

            def rate() -> Tensor:
                return env.reward_manager._step_reward[:, reward_index]

            robot = env.scene["robot"]
            obs, _, _, _, _ = env.step(model(obs))
            standing = ((term.command == 0).all(dim=1)).nonzero().flatten()[:1]
            if len(standing) != 1:
                raise ValueError("Probe needs at least one sampled standing reset.")
            robot.write_root_link_velocity_to_sim(torch.tensor([[0.18, 0.0, 0.0, 0.0, 0.0, 0.0]]), standing)
            env.sim.forward()
            env.step(model(obs))
            push_probe_speed = term.planar_speed()[standing].item()
            if push_probe_speed <= 0.12 or rate()[standing].item() != 0:
                raise ValueError("Perturbed stand-from-reset must receive zero stop penalty.")

            obs, _ = env.reset(seed=seed)
            first_samples = nonzero = checked_moving = checked_stand = cleared_resamples = 0
            cohort_switches = 0
            max_rate_error = 0.0
            reward_rate_speed = torch.empty(env.num_envs)
            metrics_compute = env.metrics_manager.compute

            def capture_reward_speed() -> None:
                reward_rate_speed.copy_(term.planar_speed())
                metrics_compute()

            env.metrics_manager.compute = capture_reward_speed
            for _ in range(PROBE_TICKS):
                active = term.cell >= 0
                prior_counter = term.command_counter.clone()
                before_forward = term.command[:, 0].clone()
                previous_age = env.common_step_counter - term.switch_step
                if isinstance(term, StopCohortCommand):
                    prior_walking = term.walking.clone()
                    prior_target = term.target_tick.clone()
                action = model(obs)
                obs, rewards, terminated, timeout, _ = env.step(action)
                uninterrupted = ~(terminated | timeout)
                speeds = term.planar_speed()
                unchanged = uninterrupted & (speeds == reward_rate_speed)
                torch.testing.assert_close(speeds[unchanged], robot.data.root_link_lin_vel_w[unchanged, :2].norm(dim=1),
                                           atol=1e-4, rtol=1e-4)
                expected = torch.where(active, -0.20 * ((reward_rate_speed - 0.08) / 0.04).clamp(0, 1).square(), 0)
                torch.testing.assert_close(rate(), expected, atol=3e-8, rtol=0)
                max_rate_error = max(max_rate_error, (rate() - expected).abs().max().item())
                if not torch.isfinite(rewards).all() or not torch.isfinite(obs["actor"]).all():
                    raise ValueError("Nonfinite stop-response probe output.")
                switched = (term.cell >= 0) & (term.switch_step == env.common_step_counter)
                if isinstance(term, StopCohortCommand):
                    attempts = term.cohort & prior_walking & uninterrupted & (term.command_counter == prior_counter + 1)
                    observed_phase = env.episode_length_buf % PHASE_TICKS
                    if (observed_phase[attempts] != prior_target[attempts]).any() or obs["actor"][attempts, 6:11].any():
                        raise ValueError("A scheduled stop missed its target clock tick or did not command zero.")
                    if ((term.time_left[attempts] < 4.25) | (term.time_left[attempts] > 5.25)).any():
                        raise ValueError("A scheduled stop assigned the wrong hold duration.")
                    enrolled = switched & term.cohort
                    if (enrolled & ~attempts).any() or (term.cell[enrolled] != term.cohort_cell[enrolled]).any():
                        raise ValueError("A scheduled stop was counted in the wrong speed/phase cell.")
                    cohort_switches += int(attempts.sum())
                if switched.any():
                    if rate()[switched].any() or obs["actor"][switched, 6:11].any():
                        raise ValueError("The handoff tick gets zero command and masked phase only after old rewards.")
                    torch.testing.assert_close(obs["actor"][switched, 69:], action[switched], atol=0, rtol=0)
                resampled = active & uninterrupted & (term.command_counter == prior_counter + 1)
                if (term.cell[resampled] >= 0).any():
                    raise ValueError("Stop state did not clear at the next command sample.")
                if (term.cell[~uninterrupted] >= 0).any():
                    raise ValueError("Stop state leaked across a reset.")
                first_samples += int((active & uninterrupted & (previous_age == 0)).sum())
                nonzero += int((rate() < 0).sum())
                checked_moving += int((uninterrupted & (before_forward > 0)).sum())
                checked_stand += int((uninterrupted & (before_forward == 0) & ~active).sum())
                cleared_resamples += int(resampled.sum())

            if min(first_samples, nonzero, checked_moving, checked_stand, cleared_resamples) == 0:
                raise ValueError("The live probe did not cover all stop reward cases.")
            active_ids = (term.cell >= 0).nonzero().flatten()
            if len(active_ids) == 0:
                raise ValueError("The reset probe needs a lane still in a stop.")
            env.reset(env_ids=active_ids)
            if (term.cell[active_ids] >= 0).any():
                raise ValueError("Explicit partial reset retained stop state.")
            cohort = {}
            if isinstance(term, StopCohortCommand):
                coverage = term.response_report()
                if (not all(count > 0 for count in coverage["cohort_attempts"])
                        or sum(coverage["cohort_attempts"]) != cohort_switches
                        or not term.walking[active_ids[term.cohort[active_ids]]].all()):
                    raise ValueError("The live probe missed scheduled phases or failed to restart a reset lane.")
                cohort = {"cohort_protocol": COHORT_PROTOCOL, "checked_cohort_switches": cohort_switches}
            return {"first_post_stop_samples": first_samples, "penalized_ticks": nonzero,
                    "moving_zero_penalty_ticks": checked_moving, "steady_zero_penalty_ticks": checked_stand,
                    "cleared_resamples": cleared_resamples, "cleared_explicit_resets": len(active_ids),
                    "perturbed_stand_speed_mps": push_probe_speed, "max_penalty_rate_error": max_rate_error,
                    "stop_response": term.response_report(), **cohort}
    finally:
        env.close()


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("warm", type=Path)
    parser.add_argument("warm_sha256")
    parser.add_argument("output", type=Path)
    protocol = parser.add_mutually_exclusive_group()
    protocol.add_argument("--wide", action="store_true")
    protocol.add_argument("--cohort", action="store_true")
    parser.add_argument("--seed", type=int, choices=(42, 43), default=SEED)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    require_unitree_checkout()

    import mjlab.tasks
    import src.tasks
    import torch
    from scripts.train import TrainConfig

    if torch.cuda.is_available():
        raise RuntimeError("Stop response preflight requires CPU.")
    torch.set_num_threads(1)
    cfg = TrainConfig.from_task(TASK)
    configure(cfg, "stop-cohort-penalty" if args.cohort else "stop-response-penalty", "m6-stop-response-probe")
    parent = load_parent_state(args.parent, STOP_PARENT)
    worlds = COHORT_PROBE_WORLDS if args.cohort else WIDE_RESPONSE_WORLDS if args.wide else PROBE_WORLDS
    results = probe(cfg, parent["actor_state_dict"], (args.warm, args.warm_sha256), worlds, args.seed)
    report = {"device": "cpu", "worlds": worlds, "ticks": PROBE_TICKS, "seed": args.seed,
              "parent_sha256": STOP_PARENT.sha256, "warm_sha256": args.warm_sha256,
              "packages": {name: version(name) for name in ("mjlab", "mujoco", "mujoco-warp", "rsl-rl-lib", "torch")},
              **results}
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report)


if __name__ == "__main__":
    main()
