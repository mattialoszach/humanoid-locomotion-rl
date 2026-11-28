"""Record the forward-qualified actor's off-grid transition observations."""

from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from g1_m6_restart import SCHEDULE as FROZEN_RESTARTS, RestartCase, measure
from g1_m6_zero_twist import GUARD_SWITCH_S
from humanoid_learning.native_policy import DEFAULT_BUNDLE, POLICY_DT, NativePolicyRun
from humanoid_learning.official_policy import DEFAULT_POLICY, load_compatible_actor, load_official_actor

PROTOCOL = "m6-forward-transition-anchor-v1"
PARENT_SHA256 = "bbadbacd59d7f23ddd96c39f0098cf024a3293a1a05dc3b4143513697c9e680a"
APPROACH = (0.23, 0.31, 0.46, 0.56, 0.68, 0.76)
OFF_GRID_TICKS = (194, 204, 214, 224, 234, 244)
WINDOW_TICKS = 150


class Trace(NativePolicyRun):
    def observation(self, policy_step: int, previous_action: NDArray[np.float32]) -> NDArray[np.float32]:
        result = super().observation(policy_step, previous_action)
        self.observations.append(result.copy())
        return result


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def cases() -> tuple[RestartCase, ...]:
    frozen = {case.stop_tick for case in FROZEN_RESTARTS} | {round(s / POLICY_DT) for s in GUARD_SWITCH_S}
    if frozen.intersection(OFF_GRID_TICKS):
        raise ValueError("Transition anchors must not use frozen gate switch ticks.")
    return tuple(RestartCase(speed, tick, restart) for index, (speed, tick) in
                 enumerate(zip(APPROACH, OFF_GRID_TICKS, strict=True))
                 for restart in (speed, APPROACH[(index + 3) % len(APPROACH)]))


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    official = load_official_actor(DEFAULT_POLICY)
    run = Trace(DEFAULT_BUNDLE, load_compatible_actor(args.parent, PARENT_SHA256, official))
    stops, restarts = [], []
    for case in cases():
        run.observations = []
        if measure(run, case).stop_reason != "duration_reached":
            raise ValueError(f"Incomplete parent trace for {case}.")
        observations = np.concatenate(run.observations)
        stops.append(observations[case.stop_tick:case.stop_tick + WINDOW_TICKS])
        restarts.append(observations[case.restart_tick:case.restart_tick + WINDOW_TICKS])
    stopping, restarting = np.concatenate(stops), np.concatenate(restarts)
    if (stopping.shape != restarting.shape or stopping.shape != (len(cases()) * WINDOW_TICKS, 98)
            or np.any(stopping[:, 6:11] != 0) or np.any(restarting[:, 6] <= 0)):
        raise ValueError("Forward transition windows do not match the recorded commands.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, stopping=stopping, restarting=restarting)
    report = {"protocol": PROTOCOL, "parent_onnx_sha256": PARENT_SHA256, "bank_sha256": digest(args.output),
              "reference_manifest_sha256": digest(DEFAULT_BUNDLE / "manifest.json"),
              "window_ticks": WINDOW_TICKS, "cases": [asdict(case) for case in cases()]}
    with args.output.with_suffix(".json").open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print(report["bank_sha256"])


if __name__ == "__main__":
    main()
