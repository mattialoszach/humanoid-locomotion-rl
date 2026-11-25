"""Run a fixed four-case experiment on the native G1 torque preview."""

from hashlib import sha256
from pathlib import Path

import mujoco
import numpy as np

from .control import NominalJointPD
from .model import load_model
from .simulation import Simulation

UNITREE_REVISION = "1425b15f73bd4095f0df53709d7c389c3eb9e790"
SCENE_SHA256 = "f96a137240a2ed248e115fb6e5253959a54cc23216188ac538456d2ac179b6fd"
HOME_GAINS_SOURCE_SHA256 = "136b59af97082a74fd3a2a4250bc2e290b3ba6a26533b1492be52114dd844c5d"
ROLLOUT_STEPS = 2500
PUSH_START_STEP = 75
PUSH_STEPS = 50
PUSH_FORCE_N = (25.0, 0.0, 0.0)
FALL_HEIGHT_M = 0.50
FALL_TILT_DEG = 45.0
CONTACT_MIN_NORMAL_N = 1.0


def run_baseline(scene_path: Path) -> dict[str, object]:
    """Compare passive and PD rollouts with identical initial states and force schedules."""
    if not scene_path.is_file():
        raise FileNotFoundError(f"Model not found: {scene_path}. Fetch the pinned assets in README.md.")
    if sha256(scene_path.read_bytes()).hexdigest() != SCENE_SHA256:
        raise ValueError("The baseline requires the pinned scene_g1.xml from README.md.")
    model = load_model(scene_path)
    simulation = Simulation(model)
    controller = NominalJointPD(simulation)
    timestep = model.opt.timestep
    return {
        "scene": scene_path.name,
        "policy_compatible": False,
        "unitree_revision": UNITREE_REVISION,
        "scene_sha256": SCENE_SHA256,
        "home_gains_source_sha256": HOME_GAINS_SOURCE_SHA256,
        "mujoco_version": mujoco.__version__,
        "physics_timestep_s": timestep,
        "steps": ROLLOUT_STEPS,
        "reset_base_position_world_m": model.qpos0[:3].tolist(),
        "reset_base_quaternion_wxyz": model.qpos0[3:7].tolist(),
        "gravity_world_m_s2": model.opt.gravity.tolist(),
        "push": {
            "start_step_zero_based": PUSH_START_STEP,
            "start_s": PUSH_START_STEP * timestep,
            "steps": PUSH_STEPS,
            "force_world_n": PUSH_FORCE_N,
            "impulse_world_ns": [force * PUSH_STEPS * timestep for force in PUSH_FORCE_N],
        },
        "fall_height_below_m": FALL_HEIGHT_M,
        "fall_tilt_above_deg": FALL_TILT_DEG,
        "contact_min_normal_n": CONTACT_MIN_NORMAL_N,
        "joints": controller.describe(),
        "trials": {
            f"{mode}_{condition}": _rollout(
                simulation, controller, pd=(mode == "pd"), pushed=(condition == "push")
            )
            for mode in ("passive", "pd")
            for condition in ("gravity", "push")
        },
    }


def _rollout(
    simulation: Simulation, controller: NominalJointPD, *, pd: bool, pushed: bool
) -> dict[str, object]:
    controller.reset_home()
    model, data = simulation.model, simulation.data
    floor_id = model.geom("floor").id
    feet = {model.body(f"{side}_ankle_roll_link").id: side for side in ("left", "right")}
    wrench = np.zeros(6)
    foot_steps = dict.fromkeys(feet.values(), 0)
    first_nonfoot_s = None
    fall_time_s = None
    squared_errors = np.empty(ROLLOUT_STEPS)
    min_height = float(data.qpos[2])
    max_tilt = 0.0
    clipped = 0
    for step_index in range(ROLLOUT_STEPS):
        if pushed and step_index == PUSH_START_STEP:
            simulation.push_pelvis(PUSH_FORCE_N, PUSH_STEPS)
        if pd:
            clipped += controller.apply()
        simulation.step()
        mujoco.mj_forward(model, data)
        squared_errors[step_index] = np.mean(controller.position_error() ** 2)
        height = float(data.qpos[2])
        tilt = float(np.degrees(np.arccos(np.clip(data.xmat[simulation.pelvis_id, 8], -1, 1))))
        min_height = min(min_height, height)
        max_tilt = max(max_tilt, tilt)
        if fall_time_s is None and (height < FALL_HEIGHT_M or tilt > FALL_TILT_DEG):
            fall_time_s = data.time

        loaded_feet = set()
        for contact_id in range(data.ncon):
            contact = data.contact[contact_id]
            if floor_id not in contact.geom or contact.efc_address < 0:
                continue
            mujoco.mj_contactForce(model, data, contact_id, wrench)
            if wrench[0] >= CONTACT_MIN_NORMAL_N:
                other_geom = contact.geom[1] if contact.geom[0] == floor_id else contact.geom[0]
                side = feet.get(model.geom_bodyid[other_geom])
                if side is not None:
                    loaded_feet.add(side)
                elif first_nonfoot_s is None:
                    first_nonfoot_s = data.time
        for side in loaded_feet:
            foot_steps[side] += 1

    return {
        "duration_s": data.time,
        "joint_rms_error_pre_push_window_rad": float(np.sqrt(squared_errors[:PUSH_START_STEP].mean())),
        "joint_rms_error_full_trial_rad": float(np.sqrt(squared_errors.mean())),
        "clipped_motor_sample_fraction": clipped / (ROLLOUT_STEPS * model.nu),
        "min_pelvis_height_m": min_height,
        "max_pelvis_tilt_deg": max_tilt,
        "fall_time_s": fall_time_s,
        "first_loaded_nonfoot_floor_contact_s": first_nonfoot_s,
        "loaded_floor_contact_time_s_by_foot": {
            side: steps * model.opt.timestep for side, steps in foot_steps.items()
        },
    }
