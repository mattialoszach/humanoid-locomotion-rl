"""Freeze and score 100 independent flat-ground command episodes for V1."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import cos, pi, sin, sqrt
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np

from g1_m6_axes import Axis, signed_speed
from humanoid_learning.native_policy import DECIMATION, DEFAULT_BUNDLE, PHYSICS_DT, POLICY_DT, NativePolicyRun
from humanoid_learning.official_policy import DEFAULT_POLICY, load_compatible_actor, load_official_actor
from humanoid_learning.policy_parity import check_native_parity
from humanoid_learning.standing_eval import FALL_HEIGHT_M, MotionSample, QUIET_SAMPLES, quiet_window, sample_motion

Mode = Literal["stand", "forward", "reverse", "lateral", "turn"]
MODES: tuple[Mode, ...] = ("stand", "forward", "reverse", "lateral", "turn")
PROTOCOL = "m6-v1-cross-mode-v1"
SEED = 6288_1191
TRIAL_SECONDS = 20
ACTIVE_SAMPLES = round(10 / POLICY_DT)
EPISODES_PER_MODE = 20
MIN_PASSES_PER_MODE = 18
LIMITS = {"forward": 0.15, "reverse": 0.15, "lateral": 0.15, "turn": 0.20}
AXES: dict[Mode, Axis | Literal["forward"]] = {
    "forward": "forward", "reverse": "reverse", "lateral": "lateral", "turn": "turn",
}


@dataclass(frozen=True)
class Episode:
    mode: Mode
    heading_rad: float
    switch_tick: int | None
    command: tuple[float, float, float]


def schedule(*, seed: int = SEED) -> tuple[Episode, ...]:
    rng = np.random.default_rng(seed)
    result = []
    for mode in MODES:
        headings = rng.uniform(-pi, pi, EPISODES_PER_MODE)
        ticks = np.concatenate([rng.choice([tick for tick in range(580, 746) if tick % 30 // 10 == phase],
                                           size=count, replace=False) for phase, count in enumerate((7, 7, 6))])
        rng.shuffle(ticks)
        signs = np.repeat((-1, 1), EPISODES_PER_MODE // 2)
        rng.shuffle(signs)
        for heading, tick, sign in zip(headings, ticks, signs, strict=True):
            commands = {"stand": (0.0, 0.0, 0.0), "forward": (0.5, 0.0, 0.0), "reverse": (-0.25, 0.0, 0.0),
                        "lateral": (0.0, 0.25 * float(sign), 0.0), "turn": (0.0, 0.0, 0.5 * float(sign))}
            result.append(Episode(mode, float(heading), None if mode == "stand" else int(tick), commands[mode]))
    return tuple(result)


def bank_payload(episodes: tuple[Episode, ...]) -> bytes:
    return (json.dumps({"protocol": PROTOCOL, "seed": SEED, "trial_seconds": TRIAL_SECONDS,
                        "episodes": [asdict(case) for case in episodes]}, indent=2, allow_nan=False) + "\n").encode()


class CrossModeRun(NativePolicyRun):
    def reset_episode(self, episode: Episode) -> None:
        self._reset(TRIAL_SECONDS, episode.command)
        half = episode.heading_rad / 2
        yaw = np.array((cos(half), 0, 0, sin(half)))
        mujoco.mju_mulQuat(self.data.qpos[3:7], yaw, self.initial_qpos[3:7])
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, yaw)
        self.data.qvel[:3] = rotation.reshape(3, 3) @ self.initial_qvel[:3]
        mujoco.mj_forward(self.model, self.data)


def measure(run: CrossModeRun, episode: Episode) -> dict:
    run.reset_episode(episode)
    switch = episode.switch_tick * DECIMATION if episode.switch_tick is not None else None
    active_start = switch - ACTIVE_SAMPLES * DECIMATION if switch is not None else 0
    axis = AXES.get(episode.mode)
    target = next((speed for speed in episode.command if speed != 0), 0.0)
    rotation = np.empty(9)
    tail: list[MotionSample] = []
    tail_start = run.substep_limit - QUIET_SAMPLES * DECIMATION
    samples, squared_error = 0, 0.0
    height = float(run.data.qpos[2])
    while not run.finished() and height >= FALL_HEIGHT_M:
        if run.substep == switch:
            run.stop_walking()
        run.step()
        height = min(height, float(run.data.qpos[2]))
        if run.substep % DECIMATION:
            continue
        if axis is not None and switch is not None and active_start < run.substep <= switch:
            squared_error += (signed_speed(run, axis, rotation) - target) ** 2
            samples += 1
        elif run.substep > tail_start:
            tail.append(sample_motion(run, rotation))
    survived = run.stop_reason == "duration_reached" and height >= FALL_HEIGHT_M
    limit = LIMITS.get(episode.mode)
    rmse = sqrt(squared_error / samples) if samples else None
    quiet = survived and quiet_window(tail)
    tracked = limit is None or (samples == ACTIVE_SAMPLES and rmse is not None and rmse <= limit)
    return {**asdict(episode), "elapsed_s": run.substep * PHYSICS_DT, "survived": survived,
            "stop_reason": "height_limit" if height < FALL_HEIGHT_M else run.stop_reason,
            "min_height_m": height, "peak_tilt_deg": run.peak_tilt_deg, "active_samples": samples,
            "active_squared_error": squared_error, "active_rmse": rmse, "quiet_completed": quiet,
            "final_peak_planar_mps": max((point.planar_speed_mps for point in tail), default=None),
            "final_peak_world_yaw_radps": max((point.yaw_speed_radps for point in tail), default=None),
            "passed": quiet and tracked}


def summarize(trials: list[dict]) -> dict:
    if len(trials) != EPISODES_PER_MODE * len(MODES):
        raise ValueError("Expected 100 episodes, including all failures.")
    by_mode = {}
    for mode in MODES:
        rows = [trial for trial in trials if trial["mode"] == mode]
        if len(rows) != EPISODES_PER_MODE:
            raise ValueError("Each mode must report all 20 episodes, including falls.")
        samples = sum(trial["active_samples"] for trial in rows)
        pooled = sqrt(sum(trial["active_squared_error"] for trial in rows) / samples) if samples else None
        limit = LIMITS.get(mode)
        passes = sum(trial["passed"] for trial in rows)
        by_mode[mode] = {"survived": sum(trial["survived"] for trial in rows),
                         "quiet_completed": sum(trial["quiet_completed"] for trial in rows), "passes": passes,
                         "active_samples": samples, "pooled_rmse": pooled, "rmse_limit": limit,
                         "passed": passes >= MIN_PASSES_PER_MODE and (limit is None or (pooled is not None and pooled <= limit))}
    survivors = sum(trial["survived"] for trial in trials)
    survival = survivors / len(trials)
    return {"survivors": survivors, "survival_fraction": survival, "modes": by_mode,
            "passed": survival >= .90 and all(mode["passed"] for mode in by_mode.values())}


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--candidate", nargs=2, metavar=("ONNX", "SHA256"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    episodes = schedule()
    expected = bank_payload(episodes)
    digest = sha256(expected).hexdigest()
    if args.freeze:
        if args.candidate or args.output:
            parser.error("Freeze the bank before selecting an actor.")
        args.bank.parent.mkdir(parents=True, exist_ok=True)
        with args.bank.open("xb") as stream:
            stream.write(expected)
        print(digest)
        return 0
    if not args.candidate or not args.output:
        parser.error("Scoring requires --candidate and --output.")
    if args.bank.read_bytes() != expected:
        raise ValueError("The frozen episode bank does not match this protocol.")
    path, checksum = args.candidate
    official = load_official_actor(DEFAULT_POLICY)
    run = CrossModeRun(DEFAULT_BUNDLE, official)
    parity = check_native_parity(run, DEFAULT_BUNDLE)
    run.actor = load_compatible_actor(Path(path), checksum, official)
    trials = [measure(run, case) for case in episodes]
    result = summarize(trials)
    with args.output.open("x") as stream:
        stream.write(json.dumps({"protocol": PROTOCOL, "bank_sha256": digest, "policy_sha256": checksum,
                                 "official_parity": parity, "summary": result, "trials": trials},
                                indent=2, allow_nan=False) + "\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
