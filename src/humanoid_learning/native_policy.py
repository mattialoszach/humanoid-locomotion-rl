"""Native nominal G1 policy playback, separate from the raw preview."""

from __future__ import annotations

import json
from hashlib import file_digest
from math import acos, cos, degrees, hypot, isclose, sin, tau
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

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
PHASE_STAND_COMMAND_NORM = 0.1
COMMAND = (0.5, 0.0, 0.0)
STAND_COMMAND = (0.0, 0.0, 0.0)
FORWARD_MPS_RANGE = (0.1, 1.0)
REFERENCE_SECONDS = 2
MAX_WALK_SECONDS = 20
MAX_STAND_SECONDS = 60
POLICY_STEPS = round(REFERENCE_SECONDS / POLICY_DT)
TILT_LIMIT_DEG = 70.0
NUMERICAL_WARNINGS = (
    mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
    mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADCTRL,
)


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
            or self.model.jnt_qposadr[0] != 0
            or self.model.jnt_dofadr[0] != 0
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

    def reset(self, *, seconds: int = REFERENCE_SECONDS, forward_mps: float = COMMAND[0]) -> None:
        if not REFERENCE_SECONDS <= seconds <= MAX_WALK_SECONDS:
            raise ValueError(f"Walk duration must be between {REFERENCE_SECONDS} and {MAX_WALK_SECONDS} seconds.")
        self._reset(seconds, self._forward_command(forward_mps))

    @staticmethod
    def _forward_command(forward_mps: float) -> tuple[float, float, float]:
        min_speed, max_speed = FORWARD_MPS_RANGE
        if not min_speed <= forward_mps <= max_speed:
            raise ValueError(f"Forward walk command must be between {min_speed} and {max_speed} m/s.")
        return (forward_mps, 0.0, 0.0)

    def reset_stand(self, *, seconds: int) -> None:
        if not REFERENCE_SECONDS <= seconds <= MAX_STAND_SECONDS:
            raise ValueError(f"Standing duration must be between {REFERENCE_SECONDS} and {MAX_STAND_SECONDS} seconds.")
        self._reset(seconds, STAND_COMMAND)

    def stop_walking(self) -> None:
        """Change the command to zero without resetting or pausing physics."""
        if self.finished() or self.substep % DECIMATION:
            raise ValueError("Switch to standing only at an active policy boundary.")
        self.command = STAND_COMMAND

    def restart_walking(self, forward_mps: float) -> None:
        """Resume walking on the same policy and simulation clocks."""
        if self.finished() or self.substep % DECIMATION or self.command != STAND_COMMAND:
            raise ValueError("Restart only from standing at an active policy boundary.")
        self.command = self._forward_command(forward_mps)

    def _reset(self, seconds: int, command: tuple[float, float, float]) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.initial_qpos
        self.data.qvel[:] = self.initial_qvel
        self.command = command
        self.substep = 0
        self.substep_limit = round(seconds / PHYSICS_DT)
        self.stop_reason: Literal["duration_reached", "tilt_limit", "height_limit"] | None = None
        self.peak_tilt_deg = 0.0
        self.previous_action = np.zeros(29, dtype=np.float32)
        self.target = self.home.copy()
        self.data.ctrl[self.control_ids] = self.target
        mujoco.mj_forward(self.model, self.data)

    def observation(self, policy_step: int, previous_action: NDArray[np.float32]) -> NDArray[np.float32]:
        mujoco.mj_forward(self.model, self.data)
        rotation = self.data.xmat[self.pelvis_id].reshape(3, 3)
        if hypot(*self.command) < PHASE_STAND_COMMAND_NORM:
            phase_features = (0.0, 0.0)
        else:
            phase = tau * ((policy_step * POLICY_DT) % PHASE_PERIOD) / PHASE_PERIOD
            phase_features = (sin(phase), cos(phase))
        return np.concatenate((
            self.data.sensor("robot/imu_ang_vel").data, rotation.T @ self.gravity_direction,
            self.command, phase_features, self.data.qpos[self.qpos_ids].astype(np.float32) - self.home,
            self.data.qvel[self.qvel_ids], previous_action,
        ), dtype=np.float32).reshape(1, 98)

    def finished(self) -> bool:
        return self.stop_reason is not None

    def infer_action(self, observation: NDArray[np.float32]) -> NDArray[np.float32]:
        return actor_action(self.actor, observation)

    def step(self) -> None:
        if self.finished():
            return
        if self.substep % DECIMATION == 0:
            self.previous_action = self.infer_action(self.observation(self.substep // DECIMATION, self.previous_action))
            self.target = self.home + self.scale * self.previous_action
        self.data.ctrl[self.control_ids] = self.target
        mujoco.mj_step(self.model, self.data)
        self.substep += 1
        if not isclose(self.data.time, self.substep * PHYSICS_DT, rel_tol=0, abs_tol=1e-9):
            raise ValueError("Unexpected simulation clock advance or reset in the native policy rollout.")
        if any(self.data.warning[warning].number for warning in NUMERICAL_WARNINGS):
            raise ValueError("MuJoCo reported a numerical warning in the native policy rollout.")
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise ValueError("Non-finite state in the native policy rollout.")
        up_cosine = float(1 - 2 * np.sum(self.data.qpos[4:6] ** 2))
        tilt_deg = degrees(acos(min(1.0, max(-1.0, up_cosine))))
        self.peak_tilt_deg = max(self.peak_tilt_deg, tilt_deg)
        if tilt_deg >= TILT_LIMIT_DEG:
            self.stop_reason = "tilt_limit"
        elif self.substep >= self.substep_limit:
            self.stop_reason = "duration_reached"


def explore_walk(run: NativePolicyRun, seconds: int, *, forward_mps: float = COMMAND[0]) -> dict[str, object]:
    """Measure an exploratory nominal walk."""
    run.reset(seconds=seconds, forward_mps=forward_mps)
    while not run.finished():
        run.step()
    displacement = run.data.qpos[:3] - run.initial_qpos[:3]
    return {
        "requested_seconds": seconds, "elapsed_seconds": run.substep * PHYSICS_DT,
        "stop_reason": run.stop_reason, "peak_tilt_deg": run.peak_tilt_deg,
        "forward_displacement_m": float(displacement[0]), "lateral_displacement_m": float(displacement[1]),
    }
