"""Native nominal G1 policy playback, separate from the raw preview."""

from __future__ import annotations

import json
from hashlib import file_digest
from math import cos, sin, tau
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np
from numpy.typing import NDArray

from .official_policy import JOINT_NAMES, OBSERVATION_SLICES, POLICY_SHA256, UNITREE_REVISION, actor_action

if TYPE_CHECKING:
    from onnxruntime import InferenceSession

DEFAULT_BUNDLE = Path("artifacts/g1-reference/nominal-v1")
PHYSICS_DT = 0.005
POLICY_DT = 0.02
DECIMATION = 4
PHASE_PERIOD = 0.6
COMMAND = (0.5, 0.0, 0.0)
POLICY_STEPS = 100


def finite_vector(value: object, size: int) -> NDArray[np.float64]:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"Expected a finite vector of length {size} in the reference bundle.")
    return vector


def verified_manifest(bundle: Path) -> dict[str, Any]:
    try:
        manifest = json.loads((bundle / "manifest.json").read_text())
    except FileNotFoundError as error:
        raise ValueError(f"Missing reference bundle at {bundle}; see docs/official-baseline.md.") from error
    if not isinstance(manifest, dict) or any(manifest.get(key) != expected for key, expected in {
        "schema_version": 1, "task": "Unitree-G1-Flat", "seed": 42, "unitree_revision": UNITREE_REVISION,
        "policy_sha256": POLICY_SHA256, "device": "cpu", "steps_requested": POLICY_STEPS,
        "steps_recorded": POLICY_STEPS, "completed_without_reset": True,
    }.items()) or manifest["python_packages"]["mujoco"] != mujoco.__version__:
        raise ValueError("Unexpected flat-task reference provenance, run length, or MuJoCo version.")
    for filename in ("scene.mjb", "trace.jsonl"):
        with (bundle / filename).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != manifest["files_sha256"][filename]:
                raise ValueError(f"Checksum mismatch for {filename}.")
    return manifest


class NativePolicyRun:
    def __init__(self, bundle: Path, actor: InferenceSession) -> None:
        manifest = verified_manifest(bundle)
        contract = manifest["contract"]
        if any(contract[key] != expected for key, expected in {
            "physics_dt": PHYSICS_DT, "policy_dt": POLICY_DT, "decimation": DECIMATION,
            "phase_period": PHASE_PERIOD,
            "observation_slices": {name: list(bounds) for name, bounds in OBSERVATION_SLICES.items()},
        }.items()):
            raise ValueError("Unexpected reference clocks or observation layout.")
        self.model = mujoco.MjModel.from_binary_path(str(bundle / "scene.mjb"))
        self.data = mujoco.MjData(self.model)
        self.pelvis_id = self.model.body("robot/pelvis").id
        gyro = self.model.sensor("robot/imu_ang_vel").id
        if (
            (self.model.nq, self.model.nv, self.model.nu, self.model.njnt) != (36, 35, 29, 30)
            or self.model.opt.timestep != PHYSICS_DT
            or self.model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE
            or self.model.jnt_bodyid[0] != self.pelvis_id
            or self.model.sensor_type[gyro] != mujoco.mjtSensor.mjSENS_GYRO
            or self.model.sensor_dim[gyro] != 3
            or not np.array_equal(self.model.opt.gravity, (0.0, 0.0, -9.81))
            or not np.array_equal(self.model.opt.gravity, contract["model_gravity"])
        ):
            raise ValueError("Unexpected scene physics, free joint, or IMU.")
        self.gravity_direction = self.model.opt.gravity / np.linalg.norm(self.model.opt.gravity)
        self.qpos_ids: list[int] = []
        self.qvel_ids: list[int] = []
        self.control_ids: list[int] = []
        if tuple(joint["name"] for joint in contract["joints"]) != JOINT_NAMES:
            raise ValueError("Unexpected reference joint order.")
        for joint in contract["joints"]:
            name = f"robot/{joint['name']}"
            joint_id = self.model.joint(name).id
            control_id = self.model.actuator(name).id
            if (
                self.model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE
                or self.model.jnt_qposadr[joint_id] != joint["qpos"]
                or self.model.jnt_dofadr[joint_id] != joint["qvel"]
                or control_id != joint["ctrl"]
                or self.model.actuator_trntype[control_id] != mujoco.mjtTrn.mjTRN_JOINT
                or self.model.actuator_trnid[control_id, 0] != joint_id
                or self.model.actuator_gaintype[control_id] != mujoco.mjtGain.mjGAIN_FIXED
                or self.model.actuator_biastype[control_id] != mujoco.mjtBias.mjBIAS_AFFINE
                or self.model.actuator_gainprm[control_id, 0] <= 0
                or self.model.actuator_gainprm[control_id, 0] != -self.model.actuator_biasprm[control_id, 1]
            ):
                raise ValueError(f"Unexpected joint or position actuator mapping for {name}.")
            self.qpos_ids.append(joint["qpos"])
            self.qvel_ids.append(joint["qvel"])
            self.control_ids.append(control_id)
        self.home = finite_vector(contract["q_default"], 29).astype(np.float32)
        self.scale = finite_vector(contract["action_scale"], 29).astype(np.float32)
        self.initial_qpos = finite_vector(manifest["initial"]["qpos"], 36)
        self.initial_qvel = finite_vector(manifest["initial"]["qvel"], 35)
        self.actor = actor
        self.reset()

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.initial_qpos
        self.data.qvel[:] = self.initial_qvel
        self.substep = 0
        self.previous_action = np.zeros(29, dtype=np.float32)
        self.target = self.home.copy()
        self.data.ctrl[self.control_ids] = self.target
        mujoco.mj_forward(self.model, self.data)

    def observation(self, policy_step: int, previous_action: NDArray[np.float32]) -> NDArray[np.float32]:
        mujoco.mj_forward(self.model, self.data)
        rotation = self.data.xmat[self.pelvis_id].reshape(3, 3)
        phase = tau * ((policy_step * POLICY_DT) % PHASE_PERIOD) / PHASE_PERIOD
        return np.concatenate((
            self.data.sensor("robot/imu_ang_vel").data, rotation.T @ self.gravity_direction,
            COMMAND, (sin(phase), cos(phase)), self.data.qpos[self.qpos_ids].astype(np.float32) - self.home,
            self.data.qvel[self.qvel_ids], previous_action,
        ), dtype=np.float32).reshape(1, 98)

    def finished(self) -> bool:
        return self.substep >= POLICY_STEPS * DECIMATION

    def step(self) -> None:
        if self.finished():
            return
        if self.substep % DECIMATION == 0:
            self.previous_action = actor_action(
                self.actor, self.observation(self.substep // DECIMATION, self.previous_action)
            )
            self.target = self.home + self.scale * self.previous_action
        self.data.ctrl[self.control_ids] = self.target
        mujoco.mj_step(self.model, self.data)
        self.substep += 1
