"""Separate incoming gait and stop response on the existing native M6 suites."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from typing import TypedDict

import mujoco
import numpy as np
from onnxruntime import InferenceSession

from g1_m6_retention import Export, SCHEDULE, SHIFTED_SCHEDULE
from humanoid_learning.native_policy import COMMAND, DECIMATION, DEFAULT_BUNDLE, PHYSICS_DT, REFERENCE_SECONDS, NativePolicyRun
from humanoid_learning.official_policy import DEFAULT_POLICY, POLICY_SHA256, load_official_actor
from humanoid_learning.standing_eval import QUIET_SPEED_MPS, QUIET_YAW_RADPS, sample_motion
from humanoid_learning.stopping_eval import SETTLE_DEADLINE_S, measure_forward_stop, score_suite

OFF_GRID = tuple((speed, switch) for speed in (0.24, 0.315, 0.42, 0.57, 0.71)
                 for switch in (4.34, 4.72, 5.08))
SUITES = {"nominal": SCHEDULE, "shifted": SHIFTED_SCHEDULE, "off_grid": OFF_GRID}


class Handoff(TypedDict):
    state_sha256: str
    planar_speed_mps: float
    yaw_speed_radps: float


class CrossoverRun(NativePolicyRun):
    def __init__(self, before: InferenceSession, after: InferenceSession) -> None:
        self.before = before
        self.after = after
        self.rotation = np.empty(9)
        super().__init__(DEFAULT_BUNDLE, before)

    def reset(self, *, seconds: int = REFERENCE_SECONDS, forward_mps: float = COMMAND[0]) -> None:
        self.actor = self.before
        self.handoff: Handoff | None = None
        self.planar_violations_s: list[float] = []
        self.yaw_violations_s: list[float] = []
        super().reset(seconds=seconds, forward_mps=forward_mps)

    def stop_walking(self) -> None:
        super().stop_walking()
        state_kind = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(self.model, state_kind))
        mujoco.mj_getState(self.model, self.data, state, state_kind)
        digest = sha256(state.tobytes() + self.previous_action.tobytes() + self.target.tobytes())
        digest.update(self.substep.to_bytes(8, "little"))
        motion = sample_motion(self, self.rotation)
        self.switch_step = self.substep
        self.handoff = {"state_sha256": digest.hexdigest(), "planar_speed_mps": motion.planar_speed_mps,
                        "yaw_speed_radps": motion.yaw_speed_radps}
        self.actor = self.after

    def step(self) -> None:
        super().step()
        if self.handoff is None or self.substep % DECIMATION:
            return
        motion = sample_motion(self, self.rotation)
        elapsed = round((self.substep - self.switch_step) * PHYSICS_DT, 3)
        if motion.planar_speed_mps >= QUIET_SPEED_MPS:
            self.planar_violations_s.append(elapsed)
        if motion.yaw_speed_radps >= QUIET_YAW_RADPS:
            self.yaw_violations_s.append(elapsed)


def timing(violations: list[float]) -> dict[str, float | int | None]:
    return {"last_violation_s": violations[-1] if violations else None,
            "ticks_after_deadline": sum(elapsed > SETTLE_DEADLINE_S for elapsed in violations)}


def compare(actors: dict[str, Export], official: InferenceSession) -> dict:
    official_run = NativePolicyRun(DEFAULT_BUNDLE, official)
    references = {name: [measure_forward_stop(official_run, *case) for case in schedule]
                  for name, schedule in SUITES.items()}
    matrix = {}
    for moving, before in actors.items():
        handoffs = {}
        matrix[moving] = {}
        for stopping, after in actors.items():
            run = CrossoverRun(before.actor, after.actor)
            pair_scores = matrix[moving][stopping] = {}
            for suite, schedule in SUITES.items():
                scores, extras = [], []
                for case in schedule:
                    scores.append(measure_forward_stop(run, *case))
                    if run.handoff is None:
                        raise ValueError(f"No handoff in {moving}/{stopping} at {case}.")
                    if handoffs.setdefault(case, run.handoff) != run.handoff:
                        raise ValueError(f"Stop actor changed incoming state in {moving}/{stopping} at {case}.")
                    extras.append({"handoff": run.handoff, "planar": timing(run.planar_violations_s),
                                   "yaw": timing(run.yaw_violations_s)})
                scored, _ = score_suite(scores, references[suite], "diagnostic-only")
                pair_scores[suite] = {"passes": scored["passes"], "trials": [
                    {**trial, **extra} for trial, extra in zip(scored["trials"], extras, strict=True)
                ]}
            print(moving, "->", stopping, *(pair_scores[suite]["passes"] for suite in SUITES), flush=True)
    return matrix


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--actor", nargs=3, metavar=("LABEL", "ONNX", "SHA256"), action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len({entry[0] for entry in args.actor}) != len(args.actor) or len(args.actor) < 2:
        parser.error("Provide at least two actors with distinct labels.")
    if any(entry[2] == POLICY_SHA256 for entry in args.actor):
        parser.error("Unitree may only run as the independent scoring reference.")
    if args.output.exists():
        parser.error("Use a new output path.")
    official = load_official_actor(DEFAULT_POLICY)
    actors = {label: Export(Path(path), digest, official) for label, path, digest in args.actor}
    report = {
        "protocol": "m6-stop-crossover-v1", "acceptance": False,
        "note": "Off-diagonal runs use two actors for diagnosis only; no split policy is exported.",
        "reference_policy_sha256": POLICY_SHA256,
        "reference_manifest_sha256": sha256((DEFAULT_BUNDLE / "manifest.json").read_bytes()).hexdigest(),
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "actors": {label: {"path": path, "sha256": digest} for label, path, digest in args.actor},
        "matrix": compare(actors, official),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
