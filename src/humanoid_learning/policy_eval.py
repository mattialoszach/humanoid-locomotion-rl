"""Matched nominal flat-ground walks for the Milestone 4 comparison."""

from hashlib import sha256
from math import sqrt
from pathlib import Path
from typing import TypedDict

import mujoco
import numpy as np

from .native_policy import DECIMATION, PHYSICS_DT, POLICY_DT, TILT_LIMIT_DEG, NativePolicyRun
from .official_policy import POLICY_SHA256, UNITREE_REVISION, load_actor, load_official_actor
from .policy_parity import check_native_parity

FORWARD_COMMANDS_MPS = (0.25, 0.5, 0.75)
TRIAL_SECONDS = 10
WARMUP_SECONDS = 2
SPEED_MARGIN_MPS = 0.05
DRIFT_MARGIN_M = 0.10


class WalkScore(TypedDict):
    command_forward_mps: float
    elapsed_s: float
    fell: bool
    peak_tilt_deg: float
    speed_samples: int
    forward_rmse_mps: float | None
    final_lateral_displacement_m: float
    peak_lateral_drift_m: float


def measure_walk(run: NativePolicyRun, forward_mps: float) -> WalkScore:
    run.reset(seconds=TRIAL_SECONDS, forward_mps=forward_mps)
    warmup_substeps = round(WARMUP_SECONDS / PHYSICS_DT)
    rotation = np.empty(9)
    squared_error = 0.0
    samples = 0
    lateral = peak_drift = 0.0
    while not run.finished():
        run.step()
        lateral = float(run.data.qpos[1] - run.initial_qpos[1])
        peak_drift = max(peak_drift, abs(lateral))
        if run.substep > warmup_substeps and run.substep % DECIMATION == 0:
            mujoco.mju_quat2Mat(rotation, run.data.qpos[3:7])
            forward = float(rotation.reshape(3, 3)[:, 0] @ run.data.qvel[:3])
            squared_error += (forward - forward_mps) ** 2
            samples += 1
    return {
        "command_forward_mps": forward_mps, "elapsed_s": run.substep * PHYSICS_DT,
        "fell": run.stop_reason == "tilt_limit", "peak_tilt_deg": run.peak_tilt_deg,
        "speed_samples": samples, "forward_rmse_mps": sqrt(squared_error / samples) if samples else None,
        "final_lateral_displacement_m": lateral, "peak_lateral_drift_m": peak_drift,
    }


def comparison_failures(official: WalkScore, candidate: WalkScore) -> list[str]:
    failures: list[str] = []
    if official["command_forward_mps"] != candidate["command_forward_mps"]:
        raise ValueError("Cannot compare trials with different commands.")
    expected_samples = round((TRIAL_SECONDS - WARMUP_SECONDS) / POLICY_DT)
    for label, score in (("official", official), ("candidate", candidate)):
        if score["fell"]:
            failures.append(f"{label} fell")
        elif score["speed_samples"] != expected_samples or score["elapsed_s"] != TRIAL_SECONDS:
            failures.append(f"{label} did not complete the trial")
    if failures:
        return failures
    baseline_rmse, candidate_rmse = official["forward_rmse_mps"], candidate["forward_rmse_mps"]
    if baseline_rmse is None or candidate_rmse is None:
        failures.append("missing forward-speed samples")
    elif candidate_rmse > baseline_rmse + SPEED_MARGIN_MPS:
        failures.append("forward RMSE exceeds allowance")
    if candidate["peak_lateral_drift_m"] > official["peak_lateral_drift_m"] + DRIFT_MARGIN_M:
        failures.append("peak lateral drift exceeds allowance")
    return failures


def evaluate_policies(
    bundle: Path, official_path: Path, candidate: tuple[Path, str] | None = None,
) -> tuple[dict[str, object], bool]:
    official_actor = load_official_actor(official_path)
    from onnxruntime import __version__

    run = NativePolicyRun(bundle, official_actor)
    parity = check_native_parity(run, bundle)
    official_scores = [measure_walk(run, speed) for speed in FORWARD_COMMANDS_MPS]
    report: dict[str, object] = {
        "schema_version": 1, "task": "Unitree-G1-Flat", "unitree_revision": UNITREE_REVISION,
        "reference_manifest_sha256": sha256((bundle / "manifest.json").read_bytes()).hexdigest(),
        "mujoco_version": mujoco.__version__, "onnxruntime_version": __version__,
        "protocol": {
            "duration_s": TRIAL_SECONDS, "warmup_s": WARMUP_SECONDS, "speed_sample_period_s": POLICY_DT,
            "fall_tilt_deg": TILT_LIMIT_DEG, "forward_rmse_margin_mps": SPEED_MARGIN_MPS,
            "peak_lateral_drift_margin_m": DRIFT_MARGIN_M,
        },
        "official_reference_parity": parity,
        "official": {"policy_sha256": POLICY_SHA256, "trials": official_scores,
                     "falls": sum(score["fell"] for score in official_scores)},
    }
    if candidate is None:
        return report, not any(score["fell"] for score in official_scores)

    candidate_path, digest = candidate
    actor = load_actor(candidate_path, expected_sha256=digest)
    official_metadata = official_actor.get_modelmeta().custom_metadata_map
    candidate_metadata = actor.get_modelmeta().custom_metadata_map
    for key in ("default_joint_pos", "action_scale", "joint_stiffness", "joint_damping"):
        if candidate_metadata.get(key) != official_metadata[key]:
            raise ValueError(f"Candidate ONNX metadata disagrees with the nominal contract for {key}.")
    run.actor = actor
    candidate_scores = [measure_walk(run, speed) for speed in FORWARD_COMMANDS_MPS]
    comparisons = [
        {"command_forward_mps": official["command_forward_mps"], "failures": comparison_failures(official, trained)}
        for official, trained in zip(official_scores, candidate_scores, strict=True)
    ]
    passed = not any(trial["failures"] for trial in comparisons)
    report["candidate"] = {"policy_sha256": digest, "trials": candidate_scores,
                           "falls": sum(score["fell"] for score in candidate_scores)}
    report["comparison"] = {"passed": passed, "trials": comparisons}
    return report, passed
