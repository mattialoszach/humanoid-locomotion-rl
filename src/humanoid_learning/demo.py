"""CPU-only G1 playback with clock-aligned commands and bounded disturbances."""

from collections.abc import Sequence
from math import cos, isfinite, radians, sin
from pathlib import Path
from time import perf_counter_ns
from typing import NamedTuple

import mujoco
import numpy as np
from numpy.typing import NDArray

from .demo_bundle import ACTOR_NAME, OFFICIAL_NAME, REFERENCE_DIR, verify_demo_bundle
from .native_policy import DECIMATION, MAX_STAND_SECONDS, PHYSICS_DT, REFERENCE_SECONDS, STAND_COMMAND, NativePolicyRun
from .official_policy import load_compatible_actor, load_official_actor
from .policy_parity import check_native_parity
from .standing_eval import FALL_HEIGHT_M, PUSH_DURATION_S, PUSH_FORCE_N

Twist = tuple[float, float, float]
COMMAND_BOUNDS = ((-0.25, 0.75), (-0.25, 0.25), (-0.50, 0.50))
PUSH_STEPS = round(PUSH_DURATION_S / PHYSICS_DT)
P95_LIMIT_MS = 20.0
FORCE_TOL_NM = 1e-6
KEY_COMMANDS: dict[int, Twist] = {
    ord("W"): (0.50, 0.0, 0.0), ord("S"): (-0.25, 0.0, 0.0),
    ord("A"): (0.0, 0.25, 0.0), ord("D"): (0.0, -0.25, 0.0),
    ord("Q"): (0.0, 0.0, 0.50), ord("E"): (0.0, 0.0, -0.50), ord("0"): STAND_COMMAND,
}


def command_twist(values: Sequence[float]) -> Twist:
    if (len(values) != 3 or sum(value != 0 for value in values) > 1
            or not all(lower <= value <= upper for value, (lower, upper) in zip(values, COMMAND_BOUNDS))):
        raise ValueError("Use one finite command axis at a time: forward [-0.25, 0.75], left ±0.25, yaw ±0.50.")
    forward, left, yaw = values
    return (float(forward), float(left), float(yaw))


class Telemetry(NamedTuple):
    time_s: float
    forward_command_mps: float
    left_command_mps: float
    yaw_command_radps: float
    forward_measured_mps: float
    left_measured_mps: float
    yaw_measured_radps: float
    pelvis_height_m: float
    peak_tilt_deg: float
    push_force_n: float


class DemoRun(NativePolicyRun):
    def begin(self, seconds: int) -> None:
        if not isinstance(seconds, int) or not REFERENCE_SECONDS <= seconds <= MAX_STAND_SECONDS:
            raise ValueError(f"Playback duration must be {REFERENCE_SECONDS}–{MAX_STAND_SECONDS} whole seconds.")
        if (not np.all(self.model.actuator_forcelimited) or np.any(self.model.actuator_ctrllimited)
                or not np.all(self.model.actuator_gear == (1, 0, 0, 0, 0, 0))):
            raise ValueError("Unexpected G1 playback actuator or force-limit contract.")
        self._reset(seconds, STAND_COMMAND)
        self.duration_s = seconds
        self.pending_twist: Twist | None = None
        self.pending_push: Twist | None = None
        self.push_force: Twist = STAND_COMMAND
        self.push_release_step = 0
        self.pushes_applied = 0
        self.last_push_n = 0.0
        self.inference_ns: list[int] = []
        self.min_height_m = float(self.data.qpos[2])
        self.peak_force_nm = 0.0
        self.force_lower = self.model.actuator_forcerange[:, 0] - FORCE_TOL_NM
        self.force_upper = self.model.actuator_forcerange[:, 1] + FORCE_TOL_NM

    def queue_command(self, twist: Sequence[float]) -> None:
        """Apply the latest queued twist at the next policy tick, without a reset."""
        if self.finished():
            raise ValueError("Reset the finished playback before commanding it.")
        self.pending_twist = command_twist(twist)

    def queue_push(self, heading_deg: float = 0.0) -> bool:
        """Queue a world-horizontal pelvis push, if another is not pending or active."""
        if not isfinite(heading_deg):
            raise ValueError("Push heading must be finite.")
        boundary = self.substep + (-self.substep % DECIMATION)
        if (self.finished() or self.pending_push is not None or self.substep < self.push_release_step
                or boundary + PUSH_STEPS > self.substep_limit):
            return False
        heading = radians(heading_deg % 360)
        self.pending_push = (PUSH_FORCE_N * cos(heading), PUSH_FORCE_N * sin(heading), 0.0)
        return True

    def infer_action(self, observation: NDArray[np.float32]) -> NDArray[np.float32]:
        start = perf_counter_ns()
        action = super().infer_action(observation)
        self.inference_ns.append(perf_counter_ns() - start)
        return action

    def step(self) -> None:
        if self.finished():
            return
        if not self.substep % DECIMATION:
            if self.pending_twist is not None:
                self.command, self.pending_twist = self.pending_twist, None
            if self.pending_push is not None:
                self.push_force, self.pending_push = self.pending_push, None
                self.push_release_step = self.substep + PUSH_STEPS
                self.pushes_applied += 1
        wrench = self.data.xfrc_applied[self.pelvis_id]
        active = self.substep < self.push_release_step
        self.last_push_n = PUSH_FORCE_N if active else 0.0
        wrench[:] = 0.0
        if active:
            wrench[:3] = self.push_force
        try:
            super().step()
            force = self.data.actuator_force
            if not np.isfinite(force).all() or np.any(force < self.force_lower) or np.any(force > self.force_upper):
                raise ValueError("Non-finite or out-of-bounds actuator force during playback.")
            self.peak_force_nm = max(self.peak_force_nm, float(np.abs(force).max()))
            self.min_height_m = min(self.min_height_m, float(self.data.qpos[2]))
            if self.min_height_m < FALL_HEIGHT_M and self.stop_reason != "tilt_limit":
                self.stop_reason = "height_limit"
        finally:
            wrench[:] = 0.0

    def telemetry(self) -> Telemetry:
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, self.data.qpos[3:7])
        velocity = rotation.reshape(3, 3).T @ self.data.qvel[:3]
        return Telemetry(self.substep * PHYSICS_DT, *self.command, float(velocity[0]), float(velocity[1]),
                         float(self.data.qvel[5]), float(self.data.qpos[2]), self.peak_tilt_deg, self.last_push_n)

    def report(self) -> dict[str, object]:
        times = np.asarray(self.inference_ns, dtype=np.float64) / 1e6
        p50, p95 = map(float, np.percentile(times, (50, 95))) if len(times) else (None, None)
        return {"requested_s": self.duration_s, "elapsed_s": self.substep * PHYSICS_DT,
                "stop_reason": self.stop_reason, "peak_tilt_deg": self.peak_tilt_deg,
                "min_pelvis_height_m": self.min_height_m, "peak_actuator_force_nm": self.peak_force_nm,
                "pushes_applied": self.pushes_applied, "inference_calls": len(times),
                "inference_ms": {"p50": p50, "p95": p95, "limit_p95": P95_LIMIT_MS},
                "passed": self.stop_reason == "duration_reached" and p95 is not None and p95 < P95_LIMIT_MS,
                "final": self.telemetry()._asdict()}

    def handle_key(self, key: int) -> None:
        if self.finished():
            return
        if key in KEY_COMMANDS:
            self.queue_command(KEY_COMMANDS[key])
        elif key == ord("P"):
            self.queue_push()


def open_demo(bundle: Path, expected_sha256: str, *, seconds: int = 20) -> tuple[DemoRun, dict[str, object]]:
    files = verify_demo_bundle(bundle, expected_sha256)
    reference = bundle / REFERENCE_DIR
    official = load_official_actor(bundle / OFFICIAL_NAME)
    parity = check_native_parity(NativePolicyRun(reference, official), reference)
    candidate = load_compatible_actor(bundle / ACTOR_NAME, files[ACTOR_NAME], official)
    run = DemoRun(reference, candidate)
    run.begin(seconds)
    return run, {"bundle_sha256": expected_sha256, "policy_sha256": files[ACTOR_NAME], "reference_parity": parity}
