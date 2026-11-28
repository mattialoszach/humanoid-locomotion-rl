"""Fit a continuous yaw feedback feature inside a single actor on CPU."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from g1_m6_distillation_data import Trace, rollout, schedule
from g1_m6_retention import Export
from humanoid_learning.official_policy import (
    DEFAULT_POLICY, OBSERVATION_SLICES, POLICY_SHA256, actor_action, load_compatible_actor, load_official_actor,
)

PROTOCOL = "m6-turn-feedback-v1"
YAW = OBSERVATION_SLICES["command"][1] - 1
GYRO_YAW = OBSERVATION_SLICES["base_ang_vel"][1] - 1
GAINS = (-0.40, -0.20, -0.10, 0.10, 0.20, 0.35, 0.50, 0.70, 1.0, 1.4, 1.9)


def export_feedback(parent: Export, gain: float) -> onnx.ModelProto:
    model = deepcopy(parent.model)
    first_layer, next_layer = model.graph.node[2:4]
    first_output = first_layer.output[0]
    weight = parent.tensors[parent.layers[0][0]]
    spread = parent.tensors[parent.normalizer[1]][0]
    coefficient = (gain * weight[:, YAW] / spread[YAW]).astype(np.float32).reshape(1, -1)
    initializers = {"feedback_col_axis": np.array([1], np.int64),
                    "feedback_yaw_start": np.array([YAW], np.int64), "feedback_yaw_end": np.array([YAW + 1], np.int64),
                    "feedback_gyro_start": np.array([GYRO_YAW], np.int64), "feedback_gyro_end": np.array([GYRO_YAW + 1], np.int64),
                    "feedback_coefficient": coefficient}
    model.graph.initializer.extend(numpy_helper.from_array(value, name) for name, value in initializers.items())
    added = [
        helper.make_node("Slice", ["obs", "feedback_yaw_start", "feedback_yaw_end", "feedback_col_axis"], ["feedback_yaw"]),
        helper.make_node("Slice", ["obs", "feedback_gyro_start", "feedback_gyro_end", "feedback_col_axis"], ["feedback_gyro"]),
        helper.make_node("Sub", ["feedback_yaw", "feedback_gyro"], ["feedback_error"]),
        helper.make_node("Mul", ["feedback_yaw", "feedback_yaw"], ["feedback_activity"]),
        helper.make_node("Mul", ["feedback_activity", "feedback_error"], ["feedback_feature"]),
        helper.make_node("Mul", ["feedback_feature", "feedback_coefficient"], ["feedback_residual"]),
        helper.make_node("Add", [first_output, "feedback_residual"], ["feedback_first_activation"]),
    ]
    next_layer.input[0] = "feedback_first_activation"
    tail = list(model.graph.node[3:])
    del model.graph.node[3:]
    model.graph.node.extend([*added, *tail])
    helper.set_model_props(model, {**{item.key: item.value for item in model.metadata_props},
                                  "turn_feedback_parent_sha256": parent.digest,
                                  "turn_feedback_method": PROTOCOL,
                                  "turn_feedback_gain": str(gain)})
    onnx.checker.check_model(model, full_check=True)
    return model


def fit_trial(spec: tuple[Path, Path, str, float]) -> tuple[str, dict]:
    output, source, checksum, gain = spec
    official = load_official_actor(DEFAULT_POLICY)
    parent = Export(source, checksum, official, allow_expanded=True)
    path = output / f"gain_{gain:+.3f}.onnx"
    model = export_feedback(parent, gain)
    payload = model.SerializeToString()
    path.write_bytes(payload)
    digest = sha256(payload).hexdigest()
    actor = load_compatible_actor(path, digest, official)
    run = Trace(actor)
    rows = []
    max_zero = 0.0
    for case in schedule("turn", 368421, 12, exact=True):
        rows.append(rollout(run, case))
        for raw in run.observations[::100]:
            observation = raw[None].copy()
            observation[0, YAW] = 0.0
            max_zero = max(max_zero, float(np.max(np.abs(actor_action(actor, observation) - actor_action(parent.actor, observation)))))
    summary = {}
    for sign in (-1, 1):
        trials = [row for row in rows if sign * row["case"]["episode"]["command"][2] > 0]
        summary[str(sign)] = {"passes": sum(row["passed"] for row in trials),
                              "quiet": sum(row["quiet_final"] for row in trials),
                              "worst_rmse_radps": max((row["rmse"] for row in trials if row["rmse"] is not None), default=None)}
    print(gain, summary, "zero_yaw_drift", max_zero, flush=True)
    return path.name, dict(onnx_sha256=digest, gain=gain, max_zero_yaw_action_drift=max_zero, development=summary, trials=rows)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--actor", nargs=2, required=True, metavar=("ONNX", "SHA256"))
    args = parser.parse_args()
    path, digest = args.actor
    if digest == POLICY_SHA256:
        raise ValueError("Unitree is a benchmark only, not a training actor.")
    args.output.mkdir(exist_ok=False)
    with ProcessPoolExecutor(4) as pool:
        candidates = dict(pool.map(fit_trial, [(args.output, Path(path), digest, gain) for gain in GAINS]))
    data = dict(protocol=PROTOCOL, parent=args.actor, development_seed=368421, candidates=candidates)
    (args.output / "training.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
