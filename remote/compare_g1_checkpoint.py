"""Diagnose nominal G1 checkpoint behavior in the isolated upstream CPU task."""

import argparse
import json
import subprocess
import sys
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
from io import BytesIO
from math import isclose, sqrt
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from humanoid_learning.native_policy import DEFAULT_BUNDLE, verified_manifest
from humanoid_learning.official_policy import POLICY_SHA256, UNITREE_REVISION, actor_action, load_actor, load_official_actor
from humanoid_learning.policy_eval import FORWARD_COMMANDS_MPS, TRIAL_SECONDS, WARMUP_SECONDS
from reference_g1 import POLICY_PATH, SEED, TASK, describe_contract, make_reference_config

EXPORT_ACTION_ATOL = 5e-5


def load_checkpoint(path: Path, expected_sha256: str) -> tuple[MLPModel, dict[str, int]]:
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("Checkpoint checksum mismatch.")
    state = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    agent = load_rl_cfg(TASK)
    if agent.clip_actions is not None:
        raise ValueError("Expected the unclipped upstream G1 policy.")
    sample = TensorDict({"actor": torch.zeros(1, 98)}, batch_size=[1])
    actor = MLPModel(
        obs=sample, obs_groups=agent.obs_groups, obs_set="actor", output_dim=29,
        hidden_dims=agent.actor.hidden_dims, activation=agent.actor.activation,
        obs_normalization=agent.actor.obs_normalization, distribution_cfg=agent.actor.distribution_cfg,
    )
    actor.load_state_dict(state["actor_state_dict"], strict=True)
    return actor.eval(), {
        "iteration": state["iter"], "common_step_counter": state["infos"]["env_state"]["common_step_counter"],
    }


@torch.inference_mode()
def measure(
    env: ManagerBasedRlEnv, export: ort.InferenceSession, forward_mps: float,
    initial: dict[str, list[float]], checkpoint: MLPModel | None,
) -> tuple[dict[str, object], float]:
    obs, _ = env.reset(seed=SEED)
    data = env.sim.data
    robot = env.scene["robot"]
    for field, expected in initial.items():
        np.testing.assert_allclose(getattr(data, field)[0].numpy(), expected, rtol=0, atol=1e-6)
    expected_twist = np.array([forward_mps, 0, 0], dtype=np.float32)
    tracking: list[float] = []
    max_action_error = total_reward = 0.0
    reward_terms = dict.fromkeys(env.reward_manager.active_terms, 0.0)
    timed_out = fell = False
    warmup_steps = round(WARMUP_SECONDS / env.step_dt)
    for step in range(1, round(TRIAL_SECONDS / env.step_dt) + 1):
        observation = obs["actor"].numpy()
        if not np.array_equal(observation[0, 6:9], expected_twist):
            raise ValueError(f"Command changed at policy step {step}.")
        exported_action = actor_action(export, observation)
        action = torch.from_numpy(exported_action[None, :]) if checkpoint is None else checkpoint(obs)
        if action.shape != (1, 29) or action.dtype != torch.float32 or not torch.isfinite(action).all():
            raise ValueError(f"Invalid action at policy step {step}.")
        max_action_error = max(max_action_error, float(np.max(np.abs(action[0].numpy() - exported_action))))
        obs, reward, done, timeout, _ = env.step(action)
        total_reward += reward.item()
        for name, values in env.reward_manager.get_active_iterable_terms(0):
            reward_terms[name] += values[0] * env.step_dt
        fell, timed_out = bool(done.item()), bool(timeout.item())
        if fell or timed_out:
            break
        if int(env.episode_length_buf[0]) != step or not all(
            torch.isfinite(state).all() for state in (data.qpos, data.qvel)
        ):
            raise ValueError(f"Invalid or reset state at policy step {step}.")
        if step > warmup_steps:
            tracking.append(robot.data.root_link_lin_vel_b[0, 0].item())
    if not isclose(total_reward, sum(reward_terms.values()), abs_tol=1e-5):
        raise ValueError("Upstream reward contributions do not sum to the trial return.")
    displacement = None if fell or timed_out else data.qpos[0, 0].item() - initial["qpos"][0]
    return {
        "command_forward_mps": forward_mps, "elapsed_s": step * env.step_dt, "fell": fell, "timed_out": timed_out,
        "speed_samples": len(tracking), "mean_forward_mps": float(np.mean(tracking)) if tracking else None,
        "forward_rmse_mps": sqrt(float(np.mean(np.square(np.asarray(tracking) - forward_mps)))) if tracking else None,
        "world_x_displacement_m": displacement, "total_reward": total_reward, "reward_terms": reward_terms,
        "max_abs_checkpoint_vs_onnx_action_error": max_action_error if checkpoint is not None else None,
    }, max_action_error


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=Path("third_party/unitree_rl_mjlab"))
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--policy-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    git = ["git", "-C", str(args.checkout)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if revision != UNITREE_REVISION or subprocess.check_output([*git, "status", "--porcelain", "-uall"]):
        raise ValueError("Expected a clean, pinned Unitree checkout.")
    sys.path.insert(0, str(args.checkout.resolve()))
    import_module("src.tasks")

    torch.set_num_threads(1)
    manifest = verified_manifest(args.bundle)
    checkpoint, checkpoint_info = load_checkpoint(args.checkpoint, args.checkpoint_sha256)
    official = load_official_actor(args.checkout / POLICY_PATH)
    candidate = load_actor(args.policy, expected_sha256=args.policy_sha256)
    trials = []
    action_parity = True
    for speed in FORWARD_COMMANDS_MPS:
        cfg = make_reference_config(load_env_cfg(TASK))
        command = cfg.commands["twist"]
        if not isinstance(command, UniformVelocityCommandCfg) or not cfg.scale_rewards_by_dt:
            raise RuntimeError("Unexpected upstream command type or reward scaling.")
        command.ranges.lin_vel_x = (speed, speed)
        command.resampling_time_range = (TRIAL_SECONDS + 1.0,) * 2
        env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
        try:
            contract, _, _ = describe_contract(env)
            if json.loads(json.dumps(contract)) != manifest["contract"]:
                raise RuntimeError("Upstream task contract differs from the nominal reference.")
            official_trial, _ = measure(env, official, speed, manifest["initial"], checkpoint=None)
            candidate_trial, action_error = measure(env, candidate, speed, manifest["initial"], checkpoint)
            trials.append({"official": official_trial, "candidate": candidate_trial})
            action_parity &= action_error <= EXPORT_ACTION_ATOL
        finally:
            env.close()

    report = {
        "schema_version": 1, "task": TASK, "unitree_revision": revision, "device": "cpu", "seed": SEED,
        "trial_seconds": TRIAL_SECONDS, "warmup_seconds": WARMUP_SECONDS,
        "reference_manifest_sha256": sha256((args.bundle / "manifest.json").read_bytes()).hexdigest(),
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "official_policy_sha256": POLICY_SHA256,
        "checkpoint_sha256": args.checkpoint_sha256, "policy_sha256": args.policy_sha256, **checkpoint_info,
        "packages": {name: version(name) for name in ("mjlab", "mujoco", "mujoco-warp", "rsl-rl-lib", "torch", "onnxruntime")},
        "export_action_atol": EXPORT_ACTION_ATOL, "export_action_parity": action_parity, "trials": trials,
    }
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if action_parity else 1


if __name__ == "__main__":
    raise SystemExit(main())
