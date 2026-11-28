"""Separate the trained reverse approach from the trained braking response on development cases."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path

import mujoco
import numpy as np
from onnxruntime import InferenceSession

from g1_m6_axes import AxisCase, measure, signed_speed
from g1_m6_reverse_bank import DENSITY_PROTOCOL, schedule
from g1_m6_score_reverse import ReverseBankRun, to_cases
from humanoid_learning.native_policy import DEFAULT_BUNDLE
from humanoid_learning.official_policy import DEFAULT_POLICY, POLICY_SHA256, load_compatible_actor, load_official_actor

PROTOCOL = "m6-reverse-crossover-v1"
STATE = mujoco.mjtState.mjSTATE_INTEGRATION


@dataclass(frozen=True)
class Handoff:
    state_sha256: str
    body_forward_mps: float
    body_left_mps: float
    body_yaw_radps: float
    left_normal_n: float
    right_normal_n: float


class CrossoverRun(ReverseBankRun):
    def __init__(self, before: InferenceSession, after: InferenceSession, cases: tuple[AxisCase, ...]) -> None:
        super().__init__(before, cases)
        self.before, self.after = before, after
        self.terrain = self.model.geom("terrain").id
        self.ankles = tuple(self.model.body(f"robot/{side}_ankle_roll_link").id for side in ("left", "right"))
        self.scratch = mujoco.MjData(self.model)
        self.state = np.empty(mujoco.mj_stateSize(self.model, STATE))
        self.rotation = np.empty(9)
        self.force = np.empty(6)

    def reset_axis(self, case: AxisCase) -> None:
        self.actor = self.before
        self.handoff: Handoff | None = None
        super().reset_axis(case)

    def normal_forces(self) -> tuple[float, float]:
        mujoco.mj_copyData(self.scratch, self.model, self.data)
        mujoco.mj_forward(self.model, self.scratch)
        forces = dict.fromkeys(self.ankles, 0.0)
        for index in range(self.scratch.ncon):
            contact = self.scratch.contact[index]
            if contact.efc_address < 0 or self.terrain not in contact.geom:
                continue
            foot = int(contact.geom[0] if contact.geom[1] == self.terrain else contact.geom[1])
            body = int(self.model.geom_bodyid[foot])
            if body in forces:
                mujoco.mj_contactForce(self.model, self.scratch, index, self.force)
                forces[body] += float(self.force[0])
        return forces[self.ankles[0]], forces[self.ankles[1]]

    def stop_walking(self) -> None:
        super().stop_walking()
        mujoco.mj_getState(self.model, self.data, self.state, STATE)
        digest = sha256(self.state.tobytes() + self.previous_action.tobytes() + self.target.tobytes())
        digest.update(self.substep.to_bytes(8, "little"))
        self.handoff = Handoff(digest.hexdigest(), signed_speed(self, "reverse", self.rotation),
                               signed_speed(self, "lateral", self.rotation), signed_speed(self, "turn", self.rotation),
                               *self.normal_forces())
        self.actor = self.after


def compare(actors: dict[str, InferenceSession], cases: tuple[AxisCase, ...]) -> dict:
    matrix = {}
    for label, before in actors.items():
        handoffs: dict[AxisCase, Handoff] = {}
        for stop_label, after in actors.items():
            run = CrossoverRun(before, after, cases)
            trials = []
            for case in cases:
                trial = measure(run, case)
                handoff = run.handoff
                if handoff is None or handoffs.setdefault(case, handoff) != handoff:
                    raise ValueError(f"Missing or non-matched handoff for {label}, {stop_label}, {case}.")
                trials.append({**trial, "handoff": asdict(handoff)})
            result = {"passes": sum(trial["passed"] for trial in trials),
                      "late_planar_ticks": sum(trial["late_planar_ticks"] for trial in trials), "trials": trials}
            matrix[f"{label}->{stop_label}"] = result
            print(label, stop_label, result["passes"], result["late_planar_ticks"], flush=True)
    return matrix


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--actor", nargs=3, action="append", required=True, metavar=("LABEL", "ONNX", "SHA256"))
    args = parser.parse_args()
    if (len({label for label, _, _ in args.actor}) != len(args.actor) or len(args.actor) < 2
            or any(digest == POLICY_SHA256 for _, _, digest in args.actor)):
        parser.error("Provide distinct labels for at least two trained actors; Unitree is a benchmark only.")
    if args.output.exists():
        parser.error("Use a fresh output path.")
    payload = args.bank.read_bytes()
    bank = json.loads(payload)
    if bank != schedule(DENSITY_PROTOCOL):
        raise ValueError("Use the frozen density bank; only its development cases are used here.")
    official = load_official_actor(DEFAULT_POLICY)
    actors = {label: load_compatible_actor(Path(path), digest, official) for label, path, digest in args.actor}
    with (DEFAULT_BUNDLE / "manifest.json").open("rb") as stream:
        scene_digest = file_digest(stream, "sha256").hexdigest()
    matrix = compare(actors, to_cases(bank["development"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump({"protocol": PROTOCOL, "acceptance": False, "reverse_bank_sha256": sha256(payload).hexdigest(),
                   "scene_manifest_sha256": scene_digest, "actors": {label: digest for label, _, digest in args.actor},
                   "matrix": matrix}, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
