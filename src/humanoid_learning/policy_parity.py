"""Validate native observations and a bounded closed-loop reference rollout."""

import json
from pathlib import Path

import numpy as np

from .native_policy import DECIMATION, POLICY_DT, POLICY_STEPS, NativePolicyRun, finite_vector
from .official_policy import OBSERVATION_SLICES, actor_action

OBSERVATION_TOL = 1e-5
ACTION_TOL = 1e-5
TARGET_TOL_RAD = 1e-5
PELVIS_TOL_M = 0.01
JOINT_TOL_RAD = 0.03
TILT_LIMIT_DEG = 70.0


def check_native_parity(run: NativePolicyRun, bundle: Path) -> dict[str, object]:
    rows = [json.loads(line) for line in (bundle / "trace.jsonl").read_text().splitlines()]
    if len(rows) != POLICY_STEPS:
        raise ValueError("Unexpected length for the nominal reference trace.")
    state_qpos, state_qvel = run.initial_qpos, run.initial_qvel
    previous = np.zeros(29, dtype=np.float32)
    observation_error = np.zeros(98)
    action_error = target_error = 0.0
    for index, row in enumerate(rows):
        if row["step"] != index or row["time_before"] != index * POLICY_DT or row["terminated"] or row["timed_out"]:
            raise ValueError(f"Unexpected clock or reset at reference step {index}.")
        run.data.qpos[:] = state_qpos
        run.data.qvel[:] = state_qvel
        observation = run.observation(index, previous)
        action = actor_action(run.actor, observation)
        observation_error = np.maximum(observation_error, np.abs(observation[0] - finite_vector(row["observation"], 98)))
        previous = finite_vector(row["action"], 29).astype(np.float32)
        action_error = max(action_error, float(np.max(np.abs(action - previous))))
        target = run.home + run.scale * action
        target_error = max(target_error, float(np.max(np.abs(target - finite_vector(row["target"], 29)))))
        state_qpos = finite_vector(row["qpos_after"], 36)
        state_qvel = finite_vector(row["qvel_after"], 35)
    if observation_error.max() > OBSERVATION_TOL or action_error > ACTION_TOL or target_error > TARGET_TOL_RAD:
        raise ValueError("Paired-state parity failed for observations, actions, or position targets.")

    run.reset()
    pelvis_error = joint_error = max_tilt = 0.0
    contact_steps = 0
    for row in rows:
        for _ in range(DECIMATION):
            run.step()
        if not np.isfinite(run.data.qpos).all() or not np.isfinite(run.data.qvel).all():
            raise ValueError("Non-finite state in the native closed-loop trajectory.")
        difference = np.abs(run.data.qpos - row["qpos_after"])
        pelvis_error = max(pelvis_error, float(difference[:3].max()))
        joint_error = max(joint_error, float(difference[run.qpos_ids].max()))
        up_cosine = 1 - 2 * np.sum(run.data.qpos[4:6] ** 2)
        max_tilt = max(max_tilt, float(np.degrees(np.arccos(np.clip(up_cosine, -1, 1)))))
        contact_steps += any(run.data.sensor(f"feet_ground_contact_{side}_ankle_roll_link_found").data[0] > 0
                             for side in ("left", "right"))
    if pelvis_error > PELVIS_TOL_M or joint_error > JOINT_TOL_RAD or max_tilt >= TILT_LIMIT_DEG or not contact_steps:
        raise ValueError("Native closed-loop parity failed (pelvis, joints, tilt, or no foot contact).")
    return {
        "policy_steps": POLICY_STEPS, "duration_s": float(run.data.time),
        "max_abs_observation_error_by_term": {
            term: float(observation_error[start:stop].max()) for term, (start, stop) in OBSERVATION_SLICES.items()
        },
        "max_abs_action_error": action_error, "max_abs_target_error_rad": target_error,
        "max_abs_pelvis_error_m": pelvis_error, "max_abs_joint_error_rad": joint_error,
        "max_tilt_deg": max_tilt, "steps_with_foot_contact": contact_steps,
        "forward_displacement_m": float(run.data.qpos[0] - run.initial_qpos[0]),
    }
