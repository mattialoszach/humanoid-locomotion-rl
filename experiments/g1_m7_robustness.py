"""Freeze and score paired flat-ground CPU robustness trials for the M6 actor."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import json
from math import cos, pi, radians, sin, sqrt
from pathlib import Path
from typing import Literal, TypedDict

import mujoco
import numpy as np
from numpy.typing import NDArray

from g1_m6_axes import signed_speed
from g1_m6_cross_mode import ACTIVE_SAMPLES, AXES, LIMITS, MODES, CrossModeRun, Episode, schedule, summarize
from g1_m7_physics import PhysicsAudit, foot_colliders, velocity_before_audit_sample
from humanoid_learning.native_policy import DECIMATION, DEFAULT_BUNDLE, PHYSICS_DT
from humanoid_learning.official_policy import DEFAULT_POLICY, load_compatible_actor, load_official_actor
from humanoid_learning.policy_parity import check_native_parity
from humanoid_learning.standing_eval import (
    FALL_HEIGHT_M, MIN_PUSH_PASSES, PUSH_FORCE_N, PUSH_RELEASE_STEP, PUSH_START_STEP, QUIET_SAMPLES,
    MotionSample, quiet_window, recovery_delay, sample_motion,
)

PROTOCOL = "m7-paired-flat-v1"
SCENE_SEED = 762026
PERTURBATION_SEED = 762027
Variant = Literal["nominal", "push", "state", "friction", "mass", "actuator", "sensor", "combined"]
VARIANTS: tuple[Variant, ...] = ("nominal", "push", "state", "friction", "mass", "actuator", "sensor", "combined")
ACCEPTANCE = Path("experiments/g1_m6_acceptance.json")


class Levels(TypedDict):
    push_n: float
    push_step: int
    release_step: int
    tilt_deg: float
    reset_planar_mps_per_axis: float
    foot_friction_scale: tuple[float, float]
    mass_inertia_scale: tuple[float, float]
    pd_gain_scale: tuple[float, float]
    gyro_radps: float
    encoder_rad: float
    encoder_radps: float


LEVELS: Levels = {"push_n": PUSH_FORCE_N, "push_step": PUSH_START_STEP, "release_step": PUSH_RELEASE_STEP,
                  "tilt_deg": 3.0, "reset_planar_mps_per_axis": 0.10, "foot_friction_scale": (0.70, 1.30),
                  "mass_inertia_scale": (0.90, 1.10), "pd_gain_scale": (0.90, 1.10), "gyro_radps": 0.05,
                  "encoder_rad": 0.01, "encoder_radps": 0.10}


def cases() -> tuple[tuple[Episode, int], ...]:
    rng = np.random.default_rng(PERTURBATION_SEED)
    return tuple((case, int(rng.integers(2**32))) for case in schedule(seed=SCENE_SEED))


def bank_payload() -> bytes:
    return (json.dumps({"protocol": PROTOCOL, "scene_seed": SCENE_SEED, "perturbation_seed": PERTURBATION_SEED,
                        "variants": VARIANTS, "levels": LEVELS,
                        "episodes": [{**asdict(case), "seed": seed} for case, seed in cases()]},
                       indent=2, allow_nan=False) + "\n").encode()


class RobustnessRun(CrossModeRun):
    def configure(self) -> None:
        model = self.model
        self.foot_geoms = list(foot_colliders(model))
        if model.npair != 0 or not np.all(model.geom_priority[self.foot_geoms] == 1):
            raise ValueError("Unexpected foot friction precedence.")
        self.robot_bodies = [body for body in range(model.nbody) if model.body(body).name.startswith("robot/")]
        if len(self.robot_bodies) != 30:
            raise ValueError("Unexpected robot body set for mass scaling.")
        self.friction = model.geom_friction[self.foot_geoms, 0].copy()
        self.mass = model.body_mass[self.robot_bodies].copy()
        self.inertia = model.body_inertia[self.robot_bodies].copy()
        self.gain = model.actuator_gainprm[:, 0].copy()
        self.bias = model.actuator_biasprm[:, 1:3].copy()
        self.sensor_bias: NDArray[np.float32] | None = None

    def observation(self, policy_step: int, previous_action: NDArray[np.float32]) -> NDArray[np.float32]:
        observation = super().observation(policy_step, previous_action)
        if self.sensor_bias is not None:
            observation += self.sensor_bias
        return observation

    def prepare(self, episode: Episode, seed: int, index: int, variant: Variant) -> tuple[float, float, float] | None:
        rng = np.random.default_rng(seed)
        tilt = rng.uniform(-LEVELS["tilt_deg"], LEVELS["tilt_deg"], 2)
        velocity = rng.uniform(-LEVELS["reset_planar_mps_per_axis"], LEVELS["reset_planar_mps_per_axis"], 2)
        heading = float(rng.uniform(-pi, pi))
        gyro = rng.uniform(-LEVELS["gyro_radps"], LEVELS["gyro_radps"], 3)
        encoder = rng.uniform(-LEVELS["encoder_rad"], LEVELS["encoder_rad"], 29)
        encoder_velocity = rng.uniform(-LEVELS["encoder_radps"], LEVELS["encoder_radps"], 29)
        combined = variant == "combined"
        friction = LEVELS["foot_friction_scale"][index % 2] if combined or variant == "friction" else 1.0
        mass = LEVELS["mass_inertia_scale"][index // 2 % 2] if combined or variant == "mass" else 1.0
        gain = LEVELS["pd_gain_scale"][index // 4 % 2] if combined or variant == "actuator" else 1.0
        model = self.model
        inertials_changed = not np.array_equal(model.body_mass[self.robot_bodies], self.mass * mass)
        gains_changed = not np.array_equal(model.actuator_gainprm[:, 0], self.gain * gain)
        model.geom_friction[self.foot_geoms, 0] = self.friction * friction
        model.body_mass[self.robot_bodies] = self.mass * mass
        model.body_inertia[self.robot_bodies] = self.inertia * mass
        model.actuator_gainprm[:, 0] = self.gain * gain
        model.actuator_biasprm[:, 1:3] = self.bias * gain
        if inertials_changed or gains_changed:
            mujoco.mj_setConst(model, self.data)
        self.sensor_bias = None
        self.reset_episode(episode)
        if combined or variant == "state":
            orientation, roll, pitch = np.empty(4), np.empty(4), np.empty(4)
            mujoco.mju_axisAngle2Quat(roll, np.array((1., 0., 0.)), radians(tilt[0]))
            mujoco.mju_axisAngle2Quat(pitch, np.array((0., 1., 0.)), radians(tilt[1]))
            mujoco.mju_mulQuat(orientation, pitch, roll)
            mujoco.mju_mulQuat(self.data.qpos[3:7], self.data.qpos[3:7].copy(), orientation)
            self.data.qvel[:2] += velocity
            mujoco.mj_forward(model, self.data)
        if combined or variant == "sensor":
            self.sensor_bias = np.concatenate((gyro, np.zeros(8), encoder, encoder_velocity, np.zeros(29)),
                                              dtype=np.float32)
        if combined or variant == "push":
            return (PUSH_FORCE_N * cos(heading), PUSH_FORCE_N * sin(heading), 0.0)
        return None


def measure(run: RobustnessRun, episode: Episode, seed: int, index: int, variant: Variant) -> dict:
    push = run.prepare(episode, seed, index, variant)
    wrench = run.data.xfrc_applied[run.pelvis_id]
    switch = episode.switch_tick * DECIMATION if episode.switch_tick is not None else None
    active_start = switch - ACTIVE_SAMPLES * DECIMATION if switch is not None else 0
    tail_start = run.substep_limit - QUIET_SAMPLES * DECIMATION
    axis = AXES.get(episode.mode)
    target = next((speed for speed in episode.command if speed != 0), 0.0)
    rotation = np.empty(9)
    tail: list[MotionSample] = []
    stand_motion: list[MotionSample] = []
    samples, squared_error = 0, 0.0
    height = float(run.data.qpos[2])
    error = None
    audit = PhysicsAudit(run)
    try:
        while not run.finished() and height >= FALL_HEIGHT_M:
            if run.substep == switch:
                run.stop_walking()
            if push is not None and run.substep == PUSH_START_STEP:
                wrench[:3] = push
            if run.substep == PUSH_RELEASE_STEP:
                wrench[:3] = 0
            velocity = velocity_before_audit_sample(run)
            try:
                run.step()
            except ValueError as exc:
                error = str(exc)
                break
            audit.sample(velocity)
            height = min(height, float(run.data.qpos[2]))
            if velocity is None:
                continue
            if axis is not None and switch is not None and active_start < run.substep <= switch:
                squared_error += (signed_speed(run, axis, rotation) - target) ** 2
                samples += 1
            if run.substep > tail_start:
                tail.append(sample_motion(run, rotation))
            if push is not None and axis is None:
                stand_motion.append(sample_motion(run, rotation))
    finally:
        wrench[:] = 0
    physics = audit.report()
    safe = error is None and physics["finite"] and physics["force_violations"] == 0
    survived = safe and run.stop_reason == "duration_reached" and height >= FALL_HEIGHT_M
    quiet = survived and quiet_window(tail)
    rmse = sqrt(squared_error / samples) if samples else None
    tracked = axis is None or (samples == ACTIVE_SAMPLES and rmse is not None and rmse <= LIMITS[episode.mode])
    pre_push_quiet, recovery = None, None
    if push is not None and axis is None:
        pre_push_quiet = quiet_window([point for point in stand_motion
                                       if PUSH_START_STEP - QUIET_SAMPLES * DECIMATION < point.substep <= PUSH_START_STEP])
        recovery = recovery_delay(stand_motion)
    return {**asdict(episode), "seed": seed, "index": index, "push_world_n": push,
            "elapsed_s": run.substep * PHYSICS_DT, "survived": survived, "safe": safe, "error": error,
            "stop_reason": "invalid" if not safe else ("height_limit" if height < FALL_HEIGHT_M else run.stop_reason),
            "min_height_m": height, "peak_tilt_deg": run.peak_tilt_deg, "active_samples": samples,
            "active_squared_error": squared_error, "active_rmse": rmse, "quiet_completed": quiet,
            "final_peak_planar_mps": max((point.planar_speed_mps for point in tail), default=None),
            "final_peak_world_yaw_radps": max((point.yaw_speed_radps for point in tail), default=None),
            "pre_push_quiet": pre_push_quiet, "recovery_s": recovery,
            "passed": quiet and tracked, "physics": physics}


def summarize_variant(trials: list[dict], nominal: dict | None) -> dict:
    result = summarize(trials)
    result["invalid_trials"] = sum(not trial["safe"] for trial in trials)
    stand_push = [trial for trial in trials if trial["mode"] == "stand" and trial["push_world_n"] is not None]
    result["stand_push_passes"] = (sum(trial["passed"] and trial["pre_push_quiet"] and trial["recovery_s"] is not None
                                     for trial in stand_push) if stand_push else None)
    result["force_violations"] = sum(trial["physics"]["force_violations"] for trial in trials)
    result["delta_survivors"] = result["survivors"] - nominal["survivors"] if nominal else 0
    for mode in MODES:
        summary = result["modes"][mode]
        baseline = nominal["modes"][mode] if nominal else summary
        rmse, baseline_rmse = summary["pooled_rmse"], baseline["pooled_rmse"]
        summary["delta_passes"] = summary["passes"] - baseline["passes"]
        summary["delta_rmse"] = rmse - baseline_rmse if rmse is not None and baseline_rmse is not None else None
    return result


def evaluate_variant(actor_path: Path, checksum: str, variant: Variant) -> list[dict]:
    official = load_official_actor(DEFAULT_POLICY)
    run = RobustnessRun(DEFAULT_BUNDLE, load_compatible_actor(actor_path, checksum, official))
    run.configure()
    return [measure(run, case, seed, index, variant) for index, (case, seed) in enumerate(cases())]


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=1, choices=range(1, len(VARIANTS) + 1),
                        help="CPU workers for independent conditions (default: 1)")
    args = parser.parse_args()
    payload = bank_payload()
    digest = sha256(payload).hexdigest()
    if args.freeze:
        args.bank.parent.mkdir(parents=True, exist_ok=True)
        with args.bank.open("xb") as stream:
            stream.write(payload)
        print(digest)
        return 0
    if args.bank.read_bytes() != payload:
        parser.error("The frozen bank does not match the M7 protocol.")
    accepted = json.loads(ACCEPTANCE.read_text())
    manifest = (DEFAULT_BUNDLE / "manifest.json").read_bytes()
    if sha256(manifest).hexdigest() != accepted["scene_manifest"]["sha256"]:
        raise ValueError("Scene manifest does not match the accepted M6 scene.")
    actor = accepted["policy"]
    official = load_official_actor(DEFAULT_POLICY)
    run = CrossModeRun(DEFAULT_BUNDLE, official)
    parity = check_native_parity(run, DEFAULT_BUNDLE)
    evaluate = partial(evaluate_variant, Path(actor["path"]), actor["sha256"])
    if args.workers == 1:
        rows = list(map(evaluate, VARIANTS))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(evaluate, VARIANTS))
    results, trials = {}, {}
    for variant, variant_trials in zip(VARIANTS, rows, strict=True):
        trials[variant] = variant_trials
        results[variant] = summarize_variant(trials[variant], results.get("nominal"))
        print(variant, json.dumps(results[variant], allow_nan=False), flush=True)
    passed = (results["nominal"]["passed"] and results["push"]["stand_push_passes"] >= MIN_PUSH_PASSES
              and all(row["invalid_trials"] == 0 for row in results.values()))
    with args.output.open("x") as stream:
        json.dump({"protocol": PROTOCOL, "bank_sha256": digest, "policy": actor, "passed": passed,
                   "scene_manifest": accepted["scene_manifest"], "official_parity": parity,
                   "summary": results, "trials": trials}, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
