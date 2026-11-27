"""Milestone 5: matched zero-command standing and push recovery on CPU."""

from dataclasses import dataclass
from hashlib import sha256
from math import cos, hypot, radians, sin
from pathlib import Path
from typing import Literal, TypedDict

import mujoco
import numpy as np
from numpy.typing import NDArray

from .native_policy import DECIMATION, PHYSICS_DT, POLICY_DT, TILT_LIMIT_DEG, NativePolicyRun
from .official_policy import POLICY_SHA256, UNITREE_REVISION, load_compatible_actor, load_official_actor
from .policy_parity import check_native_parity

NOMINAL_SECONDS = 60
PERTURBED_SECONDS = 20
RESET_TILT_DEG = 3.0
FALL_HEIGHT_M = 0.50
QUIET_SPEED_MPS = 0.10
QUIET_YAW_RADPS = 0.15
QUIET_SECONDS = 2.0
QUIET_SAMPLES = round(QUIET_SECONDS / POLICY_DT)
PUSH_START_S = 5.0
PUSH_DURATION_S = 0.10
PUSH_START_STEP = round(PUSH_START_S / PHYSICS_DT)
PUSH_RELEASE_STEP = PUSH_START_STEP + round(PUSH_DURATION_S / PHYSICS_DT)
PUSH_FORCE_N = 30.0
PUSH_HEADINGS_DEG = tuple(range(0, 360, 18))
RECOVERY_DEADLINE_S = 2.0
MIN_PUSH_PASSES = 18


@dataclass(frozen=True)
class StandingTrial:
    seconds: int
    reset_axis: Literal["roll", "pitch"] | None = None
    reset_angle_deg: float = 0.0
    push_heading_deg: int | None = None


@dataclass(frozen=True)
class MotionSample:
    substep: int
    planar_speed_mps: float
    yaw_speed_radps: float

    def quiet(self) -> bool:
        return self.planar_speed_mps < QUIET_SPEED_MPS and self.yaw_speed_radps < QUIET_YAW_RADPS


class StandingScore(TypedDict):
    duration_s: int
    elapsed_s: float
    fall: Literal["tilt_limit", "height_limit"] | None
    reset_axis: Literal["roll", "pitch"] | None
    reset_angle_deg: float
    push_heading_deg: int | None
    push_force_world_n: tuple[float, float, float] | None
    pre_push_quiet: bool | None
    recovery_s_after_release: float | None
    final_quiet: bool
    final_window_peak_planar_speed_mps: float | None
    final_window_peak_yaw_speed_radps: float | None
    min_pelvis_height_m: float
    peak_tilt_deg: float
    peak_planar_drift_m: float
    passed: bool


class StandingSuite(TypedDict):
    policy_sha256: str
    nominal: StandingScore
    reset_tilt_trials: list[StandingScore]
    push_trials: list[StandingScore]
    push_passes: int
    passed: bool


def quiet_window(samples: list[MotionSample]) -> bool:
    return len(samples) == QUIET_SAMPLES and all(sample.quiet() for sample in samples)


def sample_motion(run: NativePolicyRun, rotation: NDArray[np.float64]) -> MotionSample:
    mujoco.mju_quat2Mat(rotation, run.data.qpos[3:7])
    return MotionSample(run.substep, hypot(*run.data.qvel[:2]), abs(float(rotation[6:] @ run.data.qvel[3:6])))


def quiet_onset_steps(samples: list[MotionSample], *, after_step: int) -> int | None:
    consecutive = 0
    previous_step = after_step
    for sample in samples:
        if sample.substep <= after_step:
            continue
        if sample.substep - previous_step != DECIMATION:
            consecutive = 0
        previous_step = sample.substep
        consecutive = consecutive + 1 if sample.quiet() else 0
        if consecutive == QUIET_SAMPLES:
            return sample.substep - (QUIET_SAMPLES - 1) * DECIMATION - after_step
    return None


def recovery_delay(samples: list[MotionSample]) -> float | None:
    delay = quiet_onset_steps(samples, after_step=PUSH_RELEASE_STEP)
    if delay is not None and delay <= round(RECOVERY_DEADLINE_S / PHYSICS_DT):
        return delay * PHYSICS_DT
    return None


def reset_pose(run: NativePolicyRun, trial: StandingTrial) -> None:
    run.reset_stand(seconds=trial.seconds)
    if trial.reset_axis is not None:
        axis = (1, 0, 0) if trial.reset_axis == "roll" else (0, 1, 0)
        tilt, orientation = np.empty(4), np.empty(4)
        mujoco.mju_axisAngle2Quat(tilt, np.asarray(axis, dtype=np.float64), radians(trial.reset_angle_deg))
        mujoco.mju_mulQuat(orientation, tilt, run.data.qpos[3:7])
        run.data.qpos[3:7] = orientation
        mujoco.mj_forward(run.model, run.data)


def measure_standing(run: NativePolicyRun, trial: StandingTrial) -> StandingScore:
    reset_pose(run, trial)
    force = None
    if trial.push_heading_deg is not None:
        heading = radians(trial.push_heading_deg)
        force = (PUSH_FORCE_N * cos(heading), PUSH_FORCE_N * sin(heading), 0.0)
    wrench = run.data.xfrc_applied[run.pelvis_id]
    rotation = np.empty(9)
    samples: list[MotionSample] = []
    peak_drift = 0.0
    min_height = float(run.data.qpos[2])
    try:
        while not run.finished() and min_height >= FALL_HEIGHT_M:
            if force is not None and run.substep == PUSH_START_STEP:
                wrench[:3] = force
            run.step()
            if run.substep == PUSH_RELEASE_STEP:
                wrench[:3] = 0.0
            peak_drift = max(peak_drift, hypot(*(run.data.qpos[:2] - run.initial_qpos[:2])))
            min_height = min(min_height, float(run.data.qpos[2]))
            if run.substep % DECIMATION == 0:
                samples.append(sample_motion(run, rotation))
    finally:
        wrench[:] = 0.0

    fall: Literal["tilt_limit", "height_limit"] | None = None
    if run.stop_reason == "tilt_limit":
        fall = "tilt_limit"
    elif min_height < FALL_HEIGHT_M:
        fall = "height_limit"
    completed = fall is None and run.stop_reason == "duration_reached"
    tail = samples[-QUIET_SAMPLES:] if completed else []
    final_quiet = quiet_window(tail)
    pre_push_quiet, recovery = None, None
    passed = completed and final_quiet
    if force is not None:
        pre_push_quiet = quiet_window([
            sample for sample in samples
            if PUSH_START_STEP - QUIET_SAMPLES * DECIMATION < sample.substep <= PUSH_START_STEP
        ])
        recovery = recovery_delay(samples)
        passed = passed and pre_push_quiet and recovery is not None
    return {
        "duration_s": trial.seconds, "elapsed_s": run.substep * PHYSICS_DT, "fall": fall,
        "reset_axis": trial.reset_axis, "reset_angle_deg": trial.reset_angle_deg,
        "push_heading_deg": trial.push_heading_deg, "push_force_world_n": force,
        "pre_push_quiet": pre_push_quiet, "recovery_s_after_release": recovery, "final_quiet": final_quiet,
        "final_window_peak_planar_speed_mps": max((sample.planar_speed_mps for sample in tail), default=None),
        "final_window_peak_yaw_speed_radps": max((sample.yaw_speed_radps for sample in tail), default=None),
        "min_pelvis_height_m": min_height, "peak_tilt_deg": run.peak_tilt_deg,
        "peak_planar_drift_m": peak_drift, "passed": passed,
    }


def measure_suite(run: NativePolicyRun, digest: str) -> StandingSuite:
    nominal = measure_standing(run, StandingTrial(NOMINAL_SECONDS))
    tilted = [measure_standing(run, StandingTrial(PERTURBED_SECONDS, axis, angle))
              for axis in ("roll", "pitch") for angle in (-RESET_TILT_DEG, RESET_TILT_DEG)]
    pushed = [measure_standing(run, StandingTrial(PERTURBED_SECONDS, push_heading_deg=heading))
              for heading in PUSH_HEADINGS_DEG]
    push_passes = sum(score["passed"] for score in pushed)
    return {
        "policy_sha256": digest, "nominal": nominal, "reset_tilt_trials": tilted, "push_trials": pushed,
        "push_passes": push_passes,
        "passed": nominal["passed"] and all(score["passed"] for score in tilted) and push_passes >= MIN_PUSH_PASSES,
    }


def evaluate_standing(
    bundle: Path, official_path: Path, candidate: tuple[Path, str] | None = None,
) -> tuple[dict[str, object], bool]:
    official_actor = load_official_actor(official_path)
    from onnxruntime import __version__

    run = NativePolicyRun(bundle, official_actor)
    parity = check_native_parity(run, bundle)
    candidate_actor = load_compatible_actor(*candidate, official_actor) if candidate is not None else None
    official = measure_suite(run, POLICY_SHA256)
    report: dict[str, object] = {
        "schema_version": 1, "protocol_id": "m5-standing-v1", "task": "Unitree-G1-Flat",
        "unitree_revision": UNITREE_REVISION,
        "reference_manifest_sha256": sha256((bundle / "manifest.json").read_bytes()).hexdigest(),
        "mujoco_version": mujoco.__version__, "onnxruntime_version": __version__,
        "protocol": {
            "command": [0.0, 0.0, 0.0], "physics_dt_s": PHYSICS_DT, "motion_sample_period_s": POLICY_DT,
            "fall_height_m": FALL_HEIGHT_M, "fall_tilt_deg": TILT_LIMIT_DEG,
            "quiet_planar_speed_below_mps": QUIET_SPEED_MPS, "quiet_yaw_speed_below_radps": QUIET_YAW_RADPS,
            "quiet_window_s": QUIET_SECONDS, "push_start_s": PUSH_START_S, "push_duration_s": PUSH_DURATION_S,
            "push_force_n": PUSH_FORCE_N, "recovery_deadline_s_after_release": RECOVERY_DEADLINE_S,
            "min_push_passes": MIN_PUSH_PASSES,
        },
        "official_reference_parity": parity, "official": official,
    }
    if candidate is not None and candidate_actor is not None:
        run.actor = candidate_actor
        trained = measure_suite(run, candidate[1])
        report["candidate"] = trained
        return report, trained["passed"]
    return report, official["passed"]
