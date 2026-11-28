"""Score matched forward-to-zero-to-forward trials on the resolved native scene."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path

import mujoco
import numpy as np

from humanoid_learning.native_policy import DECIMATION, DEFAULT_BUNDLE, PHYSICS_DT, POLICY_DT, NativePolicyRun
from humanoid_learning.official_policy import DEFAULT_POLICY, POLICY_SHA256, load_compatible_actor, load_official_actor
from humanoid_learning.policy_eval import FORWARD_COMMANDS_MPS, SPEED_MARGIN_MPS, WARMUP_SECONDS
from humanoid_learning.policy_parity import check_native_parity
from humanoid_learning.standing_eval import FALL_HEIGHT_M, QUIET_SAMPLES, MotionSample, quiet_onset_steps, quiet_window, sample_motion
from humanoid_learning.stopping_eval import SETTLE_DEADLINE_S, SWITCH_TIMES_S

PROTOCOL = "m6-forward-restart-v1"
TRIAL_SECONDS = 15
HOLD_SECONDS = 4.50
WARMUP_TICKS = round(WARMUP_SECONDS / POLICY_DT)
TOTAL_TICKS = round(TRIAL_SECONDS / POLICY_DT)


@dataclass(frozen=True)
class RestartCase:
    forward_mps: float
    stop_tick: int
    restart_mps: float

    @property
    def restart_tick(self) -> int:
        return self.stop_tick + round(HOLD_SECONDS / POLICY_DT)


SCHEDULE = tuple(RestartCase(speed, round(switch / POLICY_DT), restart)
                 for index, speed in enumerate(FORWARD_COMMANDS_MPS) for switch in SWITCH_TIMES_S
                 for restart in (speed, FORWARD_COMMANDS_MPS[(index + 1) % len(FORWARD_COMMANDS_MPS)]))


@dataclass(frozen=True)
class RestartScore:
    tracking_samples: tuple[int, int]
    forward_rmse_mps: tuple[float | None, float | None]
    elapsed_s: float
    stop_reason: str | None
    quiet_onset_s: float | None
    pre_restart_quiet: bool
    pre_restart_peak_planar_mps: float | None
    pre_restart_peak_yaw_radps: float | None
    min_pelvis_height_m: float
    peak_tilt_deg: float


def measure(run: NativePolicyRun, case: RestartCase) -> RestartScore:
    run.reset(seconds=TRIAL_SECONDS, forward_mps=case.forward_mps)
    stop_step, restart_step = case.stop_tick * DECIMATION, case.restart_tick * DECIMATION
    post_walk_start = (case.restart_tick + WARMUP_TICKS) * DECIMATION
    rotation = np.empty(9)
    quiet: list[MotionSample] = []
    squared_error = [0.0, 0.0]
    samples = [0, 0]
    height = float(run.data.qpos[2])
    while not run.finished() and height >= FALL_HEIGHT_M:
        if run.substep == stop_step:
            run.stop_walking()
        elif run.substep == restart_step:
            run.restart_walking(case.restart_mps)
        run.step()
        height = min(height, float(run.data.qpos[2]))
        if run.substep % DECIMATION:
            continue
        if stop_step < run.substep <= restart_step:
            quiet.append(sample_motion(run, rotation))
        elif WARMUP_TICKS * DECIMATION < run.substep <= stop_step or run.substep > post_walk_start:
            moving_index = int(run.substep > post_walk_start)
            command = case.restart_mps if moving_index else case.forward_mps
            mujoco.mju_quat2Mat(rotation, run.data.qpos[3:7])
            measured = float(rotation[::3] @ run.data.qvel[:3])
            squared_error[moving_index] += (measured - command) ** 2
            samples[moving_index] += 1
    onset = quiet_onset_steps(quiet, after_step=stop_step)
    tail = quiet[-QUIET_SAMPLES:] if len(quiet) == case.restart_tick - case.stop_tick else []
    rmse = [sqrt(error / count) if count else None for error, count in zip(squared_error, samples, strict=True)]
    return RestartScore((samples[0], samples[1]), (rmse[0], rmse[1]), run.substep * PHYSICS_DT,
                        "height_limit" if height < FALL_HEIGHT_M else run.stop_reason,
                        onset * PHYSICS_DT if onset is not None else None, quiet_window(tail),
                        max((sample.planar_speed_mps for sample in tail), default=None),
                        max((sample.yaw_speed_radps for sample in tail), default=None), height, run.peak_tilt_deg)


def score(case: RestartCase, result: RestartScore, reference: RestartScore) -> dict:
    expected_samples = (case.stop_tick - WARMUP_TICKS, TOTAL_TICKS - case.restart_tick - WARMUP_TICKS)
    limits = [rmse + SPEED_MARGIN_MPS if rmse is not None and count == expected else None for rmse, count, expected in
              zip(reference.forward_rmse_mps, reference.tracking_samples, expected_samples, strict=True)]
    failures = []
    if result.stop_reason != "duration_reached" or result.elapsed_s != TRIAL_SECONDS:
        failures.append("did not complete without a fall")
    if result.quiet_onset_s is None or result.quiet_onset_s > SETTLE_DEADLINE_S:
        failures.append("did not settle by deadline")
    if not result.pre_restart_quiet:
        failures.append("last two seconds before restart not quiet")
    for stage, rmse, count, expected, limit in zip(
        ("pre-stop", "post-restart"), result.forward_rmse_mps, result.tracking_samples,
        expected_samples, limits, strict=True,
    ):
        if rmse is None or count != expected or limit is None or rmse > limit:
            failures.append(f"{stage} tracking gate")
    return {**asdict(case), "restart_tick": case.restart_tick, **asdict(result), "rmse_limits_mps": limits,
            "failures": failures, "passed": not failures}


def report(results: list[RestartScore], references: list[RestartScore], digest: str) -> dict:
    trials = [score(case, result, ref) for case, result, ref in zip(SCHEDULE, results, references, strict=True)]
    passes = sum(trial["passed"] for trial in trials)
    return {"policy_sha256": digest, "passes": passes, "passed": passes == len(SCHEDULE), "trials": trials}


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidate", nargs=2, metavar=("ONNX", "SHA256"))
    args = parser.parse_args()
    official = load_official_actor(DEFAULT_POLICY)
    run = NativePolicyRun(DEFAULT_BUNDLE, official)
    parity = check_native_parity(run, DEFAULT_BUNDLE)
    reference = [measure(run, case) for case in SCHEDULE]
    report_data = {"protocol": PROTOCOL, "trial_s": TRIAL_SECONDS, "zero_hold_s": HOLD_SECONDS,
                   "reference_manifest_sha256": sha256((DEFAULT_BUNDLE / "manifest.json").read_bytes()).hexdigest(),
                   "official_reference_parity": parity, "official": report(reference, reference, POLICY_SHA256)}
    gate = "official"
    if args.candidate:
        export, digest = args.candidate
        run.actor = load_compatible_actor(Path(export), digest, official)
        report_data["candidate"] = report([measure(run, case) for case in SCHEDULE], reference, digest)
        gate = "candidate"
    with args.output.open("x") as stream:
        stream.write(json.dumps(report_data, indent=2, allow_nan=False) + "\n")
    return 0 if report_data[gate]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
