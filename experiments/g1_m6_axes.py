"""Measure one signed non-forward command family and its stop on CPU."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np

from humanoid_learning.native_policy import DECIMATION, DEFAULT_BUNDLE, PHYSICS_DT, POLICY_DT, NativePolicyRun
from humanoid_learning.official_policy import DEFAULT_POLICY, POLICY_SHA256, load_compatible_actor, load_official_actor
from humanoid_learning.policy_parity import check_native_parity
from humanoid_learning.standing_eval import (
    FALL_HEIGHT_M, QUIET_SAMPLES, QUIET_SPEED_MPS, QUIET_YAW_RADPS, MotionSample, quiet_onset_steps, quiet_window,
    sample_motion,
)
from humanoid_learning.stopping_eval import SETTLE_DEADLINE_S, SWITCH_TIMES_S

Axis = Literal["reverse", "lateral", "turn"]
COMMANDS: dict[Axis, tuple[float, ...]] = {"reverse": (-0.25,), "lateral": (-0.25, 0.25), "turn": (-0.50, 0.50)}
ACTIVE_SECONDS = 10
TRIAL_SECONDS = 16
ACTIVE_SAMPLES = round(ACTIVE_SECONDS / POLICY_DT)
RMSE_LIMIT = {"reverse": 0.15, "lateral": 0.15, "turn": 0.20}
SWITCH_TICKS = tuple(round((switch + 6.0) / POLICY_DT) for switch in SWITCH_TIMES_S)


@dataclass(frozen=True)
class AxisCase:
    axis: Axis
    value: float
    switch_tick: int

    @property
    def command(self) -> tuple[float, float, float]:
        if self.axis == "reverse":
            return (self.value, 0.0, 0.0)
        if self.axis == "lateral":
            return (0.0, self.value, 0.0)
        return (0.0, 0.0, self.value)


class AxisRun(NativePolicyRun):
    def reset_axis(self, case: AxisCase) -> None:
        if case.value not in COMMANDS[case.axis] or case.switch_tick not in SWITCH_TICKS:
            raise ValueError("Use a case in the frozen isolated-axis schedule.")
        self._reset(TRIAL_SECONDS, case.command)


def signed_speed(run: NativePolicyRun, axis: Axis | Literal["forward"], rotation: np.ndarray) -> float:
    if axis == "turn":
        return float(run.data.qvel[5])
    mujoco.mju_quat2Mat(rotation, run.data.qpos[3:7])
    axis_index = int(axis == "lateral")
    return float(rotation[axis_index::3] @ run.data.qvel[:3])


def measure(run: AxisRun, case: AxisCase) -> dict:
    run.reset_axis(case)
    switch_step = case.switch_tick * DECIMATION
    window_start = switch_step - ACTIVE_SAMPLES * DECIMATION
    rotation = np.empty(9)
    samples: list[float] = []
    post_switch: list[MotionSample] = []
    height = float(run.data.qpos[2])
    while not run.finished() and height >= FALL_HEIGHT_M:
        if run.substep == switch_step:
            run.stop_walking()
        run.step()
        height = min(height, float(run.data.qpos[2]))
        if run.substep % DECIMATION:
            continue
        if run.substep > switch_step:
            post_switch.append(sample_motion(run, rotation))
        elif run.substep > window_start:
            samples.append(signed_speed(run, case.axis, rotation))
    completed = run.stop_reason == "duration_reached" and height >= FALL_HEIGHT_M
    onset = quiet_onset_steps(post_switch, after_step=switch_step)
    delay = onset * PHYSICS_DT if onset is not None else None
    tail = post_switch[-QUIET_SAMPLES:] if completed else []
    deadline_step = switch_step + round(SETTLE_DEADLINE_S / PHYSICS_DT)
    late = [sample for sample in post_switch if sample.substep > deadline_step]
    rmse = sqrt(sum((speed - case.value) ** 2 for speed in samples) / len(samples)) if samples else None
    failures = []
    if not completed:
        failures.append("did not complete without a fall")
    if len(samples) != ACTIVE_SAMPLES or rmse is None or rmse > RMSE_LIMIT[case.axis]:
        failures.append("active tracking gate")
    if delay is None or delay > SETTLE_DEADLINE_S:
        failures.append("did not settle by deadline")
    if not quiet_window(tail):
        failures.append("final two seconds not quiet")
    return {"command": case.command, "switch_tick": case.switch_tick, "switch_s": case.switch_tick * POLICY_DT,
            "elapsed_s": run.substep * PHYSICS_DT, "stop_reason": "height_limit" if height < FALL_HEIGHT_M else run.stop_reason,
            "min_pelvis_height_m": height, "peak_tilt_deg": run.peak_tilt_deg, "active_samples": len(samples),
            "active_signed_mean": sum(samples) / len(samples) if samples else None, "active_rmse": rmse,
            "rmse_limit": RMSE_LIMIT[case.axis], "quiet_onset_s": delay,
            "late_planar_ticks": sum(sample.planar_speed_mps >= QUIET_SPEED_MPS for sample in late),
            "late_yaw_ticks": sum(sample.yaw_speed_radps >= QUIET_YAW_RADPS for sample in late),
            "final_peak_planar_mps": max((sample.planar_speed_mps for sample in tail), default=None),
            "final_peak_world_yaw_radps": max((sample.yaw_speed_radps for sample in tail), default=None),
            "failures": failures, "passed": not failures}


def suite(run: AxisRun, axis: Axis, digest: str) -> dict:
    trials = [measure(run, AxisCase(axis, value, tick)) for value in COMMANDS[axis] for tick in SWITCH_TICKS]
    passes = sum(trial["passed"] for trial in trials)
    return {"policy_sha256": digest, "passes": passes, "passed": passes == len(trials), "trials": trials}


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("axis", choices=COMMANDS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidate", nargs=2, metavar=("ONNX", "SHA256"))
    args = parser.parse_args()
    official = load_official_actor(DEFAULT_POLICY)
    run = AxisRun(DEFAULT_BUNDLE, official)
    parity = check_native_parity(run, DEFAULT_BUNDLE)
    report = {"protocol": "m6-isolated-axes-v1", "axis": args.axis, "trial_s": TRIAL_SECONDS,
              "active_window_s": ACTIVE_SECONDS, "rmse_units": "rad/s" if args.axis == "turn" else "m/s",
              "reference_manifest_sha256": sha256((DEFAULT_BUNDLE / "manifest.json").read_bytes()).hexdigest(),
              "official_reference_parity": parity, "official": suite(run, args.axis, POLICY_SHA256)}
    gate = "official"
    if args.candidate:
        path, digest = args.candidate
        run.actor = load_compatible_actor(Path(path), digest, official)
        report["candidate"] = suite(run, args.axis, digest)
        gate = "candidate"
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if report[gate]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
