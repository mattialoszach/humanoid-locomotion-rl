"""Capture a nominal G1 flat-task ONNX reference in an isolated CPU runtime."""

import argparse
import json
import math
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import distributions
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionAction
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.utils.os import dump_yaml

from humanoid_learning.official_policy import DEFAULT_POLICY, JOINT_NAMES, OBSERVATION_SLICES, POLICY_SHA256, UNITREE_REVISION

TASK = "Unitree-G1-Flat"
SEED = 42
STEPS = 100
FORWARD_SPEED = 0.5
POLICY_PATH = DEFAULT_POLICY.relative_to("third_party/unitree_rl_mjlab")


def make_reference_config(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    cfg.seed = SEED
    cfg.scene.num_envs = 1
    cfg.observations["actor"].enable_corruption = False
    for event in ("foot_friction", "base_com", "encoder_bias", "push_robot"):
        del cfg.events[event]
    cfg.curriculum.clear()
    pose = cfg.events["reset_base"].params["pose_range"]
    for component in ("x", "y", "yaw"):
        pose[component] = (0.0, 0.0)
    command = cfg.commands["twist"]
    if not isinstance(command, UniformVelocityCommandCfg):
        raise RuntimeError("Expected the upstream uniform twist command")
    command.heading_command = False
    command.rel_standing_envs = 0.0
    command.init_velocity_prob = 0.0
    command.ranges.lin_vel_x = (FORWARD_SPEED, FORWARD_SPEED)
    command.ranges.lin_vel_y = (0.0, 0.0)
    command.ranges.ang_vel_z = (0.0, 0.0)
    command.ranges.heading = None
    return cfg


def describe_contract(env: ManagerBasedRlEnv) -> tuple[dict[str, object], JointPositionAction, list[int]]:
    model = env.sim.mj_model
    robot = env.scene["robot"]
    term = env.action_manager.get_term("joint_pos")
    if (
        not isinstance(term, JointPositionAction)
        or tuple(term.target_names) != JOINT_NAMES
        or tuple(robot.joint_names) != JOINT_NAMES
        or env.action_manager.total_action_dim != 29
        or (model.nq, model.nv, model.nu) != (36, 35, 29)
        or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE
        or env.cfg.decimation != 4
        or not math.isclose(env.physics_dt, 0.005)
        or not math.isclose(env.step_dt, 0.02)
    ):
        raise RuntimeError("Unexpected G1 action, model, or clock contract")
    observations = env.observation_manager
    term_widths = [(stop - start,) for start, stop in OBSERVATION_SLICES.values()]
    if tuple(observations.active_terms["actor"]) != tuple(OBSERVATION_SLICES) or (
        observations.group_obs_term_dim["actor"] != term_widths
    ):
        raise RuntimeError("Unexpected actor observation order or widths")
    if not isinstance(term.scale, torch.Tensor) or not isinstance(term.offset, torch.Tensor):
        raise RuntimeError("Expected per-joint scales and offsets")
    joint_map = []
    control_ids = []
    for name in JOINT_NAMES:
        joint = model.joint(f"robot/{name}").id
        matches = np.flatnonzero(
            (model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT) & (model.actuator_trnid[:, 0] == joint)
        )
        if matches.size != 1:
            raise RuntimeError(f"Expected one position actuator for {name}")
        actuator = int(matches[0])
        control_ids.append(actuator)
        joint_map.append({
            "name": name, "qpos": int(model.jnt_qposadr[joint]), "qvel": int(model.jnt_dofadr[joint]),
            "ctrl": actuator,
        })
    contract = {
        "physics_dt": env.physics_dt, "policy_dt": env.step_dt, "decimation": env.cfg.decimation,
        "model_gravity": model.opt.gravity.tolist(), "observation_slices": OBSERVATION_SLICES,
        "phase_period": env.cfg.observations["actor"].terms["phase"].params["period"],
        "q_default": term.offset[0].tolist(), "action_scale": term.scale[0].tolist(), "joints": joint_map,
    }
    return contract, term, control_ids


def capture(env: ManagerBasedRlEnv, actor: ort.InferenceSession, output: Path) -> dict[str, object]:
    contract, term, control_ids = describe_contract(env)
    mujoco.mj_saveModel(env.sim.mj_model, str(output / "scene.mjb"), None)
    obs, _ = env.reset(seed=SEED)
    data = env.sim.data
    initial = {"qpos": data.qpos[0].tolist(), "qvel": data.qvel[0].tolist()}
    steps = 0
    with torch.inference_mode(), (output / "trace.jsonl").open("w") as stream:
        for index in range(STEPS):
            observation = obs["actor"].numpy().copy()
            if observation.shape != (1, 98) or observation.dtype != np.float32 or not np.isfinite(observation).all():
                raise RuntimeError(f"Invalid observation at step {index}")
            if not np.array_equal(observation[0, 6:9], [FORWARD_SPEED, 0.0, 0.0]):
                raise RuntimeError(f"Unexpected command at step {index}")
            (action,) = actor.run(["actions"], {"obs": observation})
            if action.shape != (1, 29) or action.dtype != np.float32 or not np.isfinite(action).all():
                raise RuntimeError(f"Invalid action at step {index}")
            action_tensor = torch.from_numpy(action)
            target = term.offset + term.scale * action_tensor
            obs, reward, terminated, timed_out, _ = env.step(action_tensor)
            done = terminated.item() or timed_out.item()
            row = {
                "step": index, "time_before": index * env.step_dt, "observation": observation[0].tolist(),
                "action": action[0].tolist(), "target": target[0].tolist(), "reward": reward.item(),
                "terminated": bool(terminated.item()), "timed_out": bool(timed_out.item()),
            }
            if not done:
                control = data.ctrl[0, control_ids]
                if not torch.allclose(control, target[0], atol=1e-6, rtol=0):
                    raise RuntimeError(f"Resolved position controls disagree with targets at step {index}")
                row |= {"ctrl_after": control.tolist(), "qpos_after": data.qpos[0].tolist(),
                        "qvel_after": data.qvel[0].tolist()}
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            steps = index + 1
            if done:
                break
    return {
        "contract": contract, "initial": initial, "steps_requested": STEPS, "steps_recorded": steps,
        "completed_without_reset": not done,
    }


def run(checkout: Path, output: Path) -> None:
    git = ["git", "-C", str(checkout)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output([*git, "status", "--porcelain", "-uall"], text=True)
    if revision != UNITREE_REVISION or status:
        raise RuntimeError("Expected a clean, pinned Unitree checkout")
    policy = (checkout / POLICY_PATH).read_bytes()
    if sha256(policy).hexdigest() != POLICY_SHA256:
        raise RuntimeError("Policy checksum does not match the shipped actor")
    sys.path.insert(0, str(checkout))
    import src.tasks

    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(checkout / "LICENCE", output / "LICENCE")
    cfg = load_env_cfg(TASK)
    dump_yaml(output / "training-env.yaml", asdict(cfg))
    dump_yaml(output / "training-agent.yaml", asdict(load_rl_cfg(TASK)))
    cfg = make_reference_config(cfg)
    dump_yaml(output / "reference-env.yaml", asdict(cfg))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    actor = ort.InferenceSession(policy, sess_options=options, providers=["CPUExecutionProvider"])
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        result = capture(env, actor, output)
    finally:
        env.close()
    manifest = {
        "schema_version": 1, "task": TASK, "seed": SEED, "unitree_revision": revision,
        "policy_sha256": POLICY_SHA256, "device": "cpu", "platform": platform.platform(),
        "python": platform.python_version(), "python_packages": {
            dist.metadata["Name"]: dist.version for dist in distributions()
        },
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "files_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(output.iterdir())},
        **result,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    if not result["completed_without_reset"]:
        raise RuntimeError(f"Flat-task reference terminated early; see {output / 'manifest.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=Path("third_party/unitree_rl_mjlab"))
    parser.add_argument("--output", type=Path, required=True, help="New directory for the artifact bundle")
    args = parser.parse_args()
    run(args.checkout.resolve(), args.output)
