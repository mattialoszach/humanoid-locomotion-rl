"""Milestone 6: matched forward-to-zero command transitions on CPU."""

from hashlib import sha256
from math import hypot, isclose, sqrt
from pathlib import Path
from typing import Literal, TypedDict

import mujoco
import numpy as np

from .native_policy import DECIMATION, PHYSICS_DT, POLICY_DT, STAND_COMMAND, TILT_LIMIT_DEG, NativePolicyRun
from .official_policy import POLICY_SHA256, UNITREE_REVISION, load_compatible_actor, load_official_actor
from .policy_eval import FORWARD_COMMANDS_MPS, SPEED_MARGIN_MPS, TRIAL_SECONDS, WARMUP_SECONDS
from .policy_parity import check_native_parity
from .standing_eval import (
    FALL_HEIGHT_M,
    QUIET_SAMPLES,
    QUIET_SECONDS,
    QUIET_SPEED_MPS,
    QUIET_YAW_RADPS,
    MotionSample,
    quiet_onset_steps,
    quiet_window,
    sample_motion,
)

SWITCH_TIMES_S = (4.6, 4.8, 5.0)
SETTLE_DEADLINE_S = 2.0


class StopScore(TypedDict):
    command_forward_mps: float
    switch_s: float
    elapsed_s: float
    fall: Literal["tilt_limit", "height_limit"] | None
    pre_stop_speed_samples: int
    pre_stop_forward_rmse_mps: float | None
    quiet_onset_s_after_switch: float | None
    final_quiet: bool
    final_window_peak_planar_speed_mps: float | None
    final_window_peak_yaw_speed_radps: float | None
    peak_post_switch_displacement_m: float | None
    min_pelvis_height_m: float
    peak_tilt_deg: float


def measure_stop(run: NativePolicyRun, forward_mps: float, switch_s: float) -> StopScore:
    if switch_s not in SWITCH_TIMES_S:
        raise ValueError("Use a switch time in the frozen walk-to-stop protocol.")
    return measure_forward_stop(run, forward_mps, switch_s)


def measure_forward_stop(run: NativePolicyRun, forward_mps: float, switch_s: float) -> StopScore:
    """Measure a forward stop at a policy tick; callers define and version their schedules."""
    if not WARMUP_SECONDS < switch_s <= TRIAL_SECONDS - QUIET_SECONDS:
        raise ValueError("A switch must leave a tracking window and a full final quiet window.")
    switch_tick = round(switch_s / POLICY_DT)
    if not isclose(switch_tick * POLICY_DT, switch_s, abs_tol=1e-9, rel_tol=0):
        raise ValueError("Switch only at a policy tick.")
    switch_step = switch_tick * DECIMATION
    warmup_steps = round(WARMUP_SECONDS / PHYSICS_DT)
    run.reset(seconds=TRIAL_SECONDS, forward_mps=forward_mps)
    rotation = np.empty(9)
    switch_xy = None
    peak_displacement = None
    min_height = float(run.data.qpos[2])
    squared_error = 0.0
    speed_samples = 0
    post_switch: list[MotionSample] = []
    while not run.finished() and min_height >= FALL_HEIGHT_M:
        if run.substep == switch_step:
            switch_xy = run.data.qpos[:2].copy()
            peak_displacement = 0.0
            run.stop_walking()
        run.step()
        min_height = min(min_height, float(run.data.qpos[2]))
        if switch_xy is not None and peak_displacement is not None:
            peak_displacement = max(peak_displacement, hypot(*(run.data.qpos[:2] - switch_xy)))
        if run.substep % DECIMATION == 0:
            if run.substep > switch_step:
                post_switch.append(sample_motion(run, rotation))
            elif run.substep > warmup_steps:
                mujoco.mju_quat2Mat(rotation, run.data.qpos[3:7])
                speed = float(rotation[::3] @ run.data.qvel[:3])
                squared_error += (speed - forward_mps) ** 2
                speed_samples += 1

    fall: Literal["tilt_limit", "height_limit"] | None = None
    if run.stop_reason == "tilt_limit":
        fall = "tilt_limit"
    elif min_height < FALL_HEIGHT_M:
        fall = "height_limit"
    tail = post_switch[-QUIET_SAMPLES:] if fall is None and run.stop_reason == "duration_reached" else []
    onset_steps = quiet_onset_steps(post_switch, after_step=switch_step)
    return {
        "command_forward_mps": forward_mps, "switch_s": switch_s, "elapsed_s": run.substep * PHYSICS_DT,
        "fall": fall, "pre_stop_speed_samples": speed_samples,
        "pre_stop_forward_rmse_mps": sqrt(squared_error / speed_samples) if speed_samples else None,
        "quiet_onset_s_after_switch": onset_steps * PHYSICS_DT if onset_steps is not None else None,
        "final_quiet": quiet_window(tail),
        "final_window_peak_planar_speed_mps": max((sample.planar_speed_mps for sample in tail), default=None),
        "final_window_peak_yaw_speed_radps": max((sample.yaw_speed_radps for sample in tail), default=None),
        "peak_post_switch_displacement_m": peak_displacement, "min_pelvis_height_m": min_height,
        "peak_tilt_deg": run.peak_tilt_deg,
    }


def score_suite(scores: list[StopScore], references: list[StopScore], digest: str) -> tuple[dict[str, object], bool]:
    trials = []
    passes = 0
    for score, reference in zip(scores, references, strict=True):
        if score["command_forward_mps"] != reference["command_forward_mps"] or score["switch_s"] != reference["switch_s"]:
            raise ValueError("Cannot compare different walk-to-stop schedules.")
        failures = []
        if score["fall"] is not None or score["elapsed_s"] != TRIAL_SECONDS:
            failures.append("did not complete without a fall")
        samples = round((score["switch_s"] - WARMUP_SECONDS) / POLICY_DT)
        reference_rmse, rmse = reference["pre_stop_forward_rmse_mps"], score["pre_stop_forward_rmse_mps"]
        limit = (reference_rmse + SPEED_MARGIN_MPS
                 if reference_rmse is not None and reference["pre_stop_speed_samples"] == samples else None)
        if limit is None or rmse is None or score["pre_stop_speed_samples"] != samples:
            failures.append("incomplete pre-stop tracking window")
        elif rmse > limit:
            failures.append("pre-stop forward RMSE exceeds allowance")
        delay = score["quiet_onset_s_after_switch"]
        if delay is None or delay > SETTLE_DEADLINE_S:
            failures.append("did not settle by deadline")
        if not score["final_quiet"]:
            failures.append("final window not quiet")
        trial_passed = not failures
        passes += trial_passed
        trials.append({**score, "pre_stop_forward_rmse_limit_mps": limit, "failures": failures, "passed": trial_passed})
    passed = passes == len(FORWARD_COMMANDS_MPS) * len(SWITCH_TIMES_S)
    return {"policy_sha256": digest, "trials": trials, "passes": passes, "passed": passed}, passed


def evaluate_stopping(
    bundle: Path, official_path: Path, candidate: tuple[Path, str] | None = None,
) -> tuple[dict[str, object], bool]:
    from onnxruntime import __version__

    official_actor = load_official_actor(official_path)
    run = NativePolicyRun(bundle, official_actor)
    parity = check_native_parity(run, bundle)
    candidate_actor = load_compatible_actor(*candidate, official_actor) if candidate is not None else None
    schedule = [(speed, switch_s) for speed in FORWARD_COMMANDS_MPS for switch_s in SWITCH_TIMES_S]
    official = [measure_stop(run, speed, switch_s) for speed, switch_s in schedule]
    official_report, passed = score_suite(official, official, POLICY_SHA256)
    report: dict[str, object] = {
        "schema_version": 1, "protocol_id": "m6-walk-to-stop-v1", "task": "Unitree-G1-Flat",
        "unitree_revision": UNITREE_REVISION,
        "reference_manifest_sha256": sha256((bundle / "manifest.json").read_bytes()).hexdigest(),
        "mujoco_version": mujoco.__version__, "onnxruntime_version": __version__,
        "protocol": {
            "forward_commands_mps": FORWARD_COMMANDS_MPS, "switch_times_s": SWITCH_TIMES_S,
            "stop_command": STAND_COMMAND, "duration_s": TRIAL_SECONDS, "warmup_s": WARMUP_SECONDS,
            "physics_dt_s": PHYSICS_DT, "motion_sample_period_s": POLICY_DT,
            "fall_height_m": FALL_HEIGHT_M, "fall_tilt_deg": TILT_LIMIT_DEG,
            "pre_stop_forward_rmse_margin_mps": SPEED_MARGIN_MPS,
            "quiet_planar_speed_below_mps": QUIET_SPEED_MPS, "quiet_yaw_speed_below_radps": QUIET_YAW_RADPS,
            "quiet_window_s": QUIET_SECONDS, "settle_deadline_s_after_switch": SETTLE_DEADLINE_S,
        },
        "official_reference_parity": parity, "official": official_report,
    }
    if candidate is not None and candidate_actor is not None:
        run.actor = candidate_actor
        scores = [measure_stop(run, speed, switch_s) for speed, switch_s in schedule]
        report["candidate"], passed = score_suite(scores, official, candidate[1])
    return report, passed
