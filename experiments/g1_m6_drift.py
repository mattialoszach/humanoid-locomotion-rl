"""Isolate the first-update drift with checksummed ONNX normalizer and MLP swaps."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from math import atan2, degrees, hypot
from pathlib import Path

import mujoco
import numpy as np
from numpy.typing import NDArray
import onnx
from onnxruntime import InferenceSession

from humanoid_learning.native_policy import DEFAULT_BUNDLE, NativePolicyRun
from humanoid_learning.official_policy import DEFAULT_POLICY, actor_action, load_compatible_actor, load_official_actor
from humanoid_learning.policy_eval import measure_walk

COMMAND_MPS = 0.50


class WalkTrace(NativePolicyRun):
    def __init__(self, actor: InferenceSession) -> None:
        super().__init__(DEFAULT_BUNDLE, actor)
        self.observations: list[NDArray[np.float32]] = []
        self.forward_y = self.sideways_y = 0.0
        self.rotation = np.empty(9)

    def observation(self, policy_step: int, previous_action: NDArray[np.float32]) -> NDArray[np.float32]:
        obs = super().observation(policy_step, previous_action)
        self.observations.append(obs)
        return obs

    def step(self) -> None:
        before_xy = self.data.qpos[:2].copy()
        mujoco.mju_quat2Mat(self.rotation, self.data.qpos[3:7])
        heading = self.rotation[::3][:2]
        heading = heading / hypot(*heading)
        super().step()
        displacement = self.data.qpos[:2] - before_xy
        forward_y = float(displacement @ heading * heading[1])
        self.forward_y += forward_y
        self.sideways_y += float(displacement[1]) - forward_y


def trace(actor: InferenceSession) -> tuple[dict, list[NDArray[np.float32]]]:
    run = WalkTrace(actor)
    score = measure_walk(run, COMMAND_MPS)
    mujoco.mju_quat2Mat(run.rotation, run.data.qpos[3:7])
    return {**score, "forward_projection_y_m": run.forward_y, "sideways_projection_y_m": run.sideways_y,
            "final_pelvis_heading_deg": degrees(atan2(run.rotation[3], run.rotation[0]))}, run.observations


def skeleton(model: onnx.ModelProto) -> onnx.ModelProto:
    result = deepcopy(model)
    result.ClearField("metadata_props")
    result.graph.ClearField("initializer")
    return result


def swapped(parent: onnx.ModelProto, child: onnx.ModelProto, normalizer_only: bool) -> onnx.ModelProto:
    if skeleton(parent) != skeleton(child) or tuple(node.op_type for node in parent.graph.node) != (
        "Sub", "Div", "Gemm", "Elu", "Gemm", "Elu", "Gemm", "Elu", "Gemm",
    ):
        raise ValueError("Expected the same affine normalizer and four-layer MLP topology.")
    norm = {node.input[1] for node in parent.graph.node[:2]}
    donors = {tensor.name: tensor for tensor in child.graph.initializer}
    result = deepcopy(parent)
    if donors.keys() != {tensor.name for tensor in result.graph.initializer} or not norm.issubset(donors):
        raise ValueError("Parent and child initializer sets do not agree.")
    for tensor in result.graph.initializer:
        donor = donors[tensor.name]
        if tensor.data_type != donor.data_type or tensor.dims != donor.dims:
            raise ValueError(f"Initializer type or shape changed: {tensor.name}.")
        if (tensor.name in norm) == normalizer_only:
            tensor.CopyFrom(donor)
    onnx.checker.check_model(result, full_check=True)
    return result


def open_loop(actor: InferenceSession, observations: list[NDArray[np.float32]], base: NDArray[np.float32]) -> dict:
    changes = np.stack([actor_action(actor, obs) for obs in observations]) - base
    return {"matched_observations": len(observations), "rms_action_delta": float(np.sqrt(np.mean(changes**2))),
            "max_abs_action_delta": float(np.max(np.abs(changes))),
            "first_max_abs_action_delta": float(np.max(np.abs(changes[0])))}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--parent", nargs=2, metavar=("PATH", "SHA256"), required=True)
    parser.add_argument("--child", nargs=3, metavar=("LABEL", "PATH", "SHA256"), action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = load_official_actor(DEFAULT_POLICY)
    parent_path, parent_sha = Path(args.parent[0]), args.parent[1]
    parent_actor = load_compatible_actor(parent_path, parent_sha, reference)
    parent_model = onnx.load(parent_path, load_external_data=False)
    parent_score, observations = trace(parent_actor)
    parent_actions = np.stack([actor_action(parent_actor, obs) for obs in observations])
    parser_labels = [label for label, _, _ in args.child]
    if len(set(parser_labels)) != len(parser_labels) or any(not label.replace("-", "").isalnum() for label in parser_labels):
        parser.error("Use unique alphanumeric or hyphenated child labels.")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"command_forward_mps": COMMAND_MPS, "unitree": trace(reference)[0],
              "parent": {"path": str(parent_path), "sha256": parent_sha, "walk": parent_score}, "children": {}}
    for label, filename, digest in args.child:
        path = Path(filename)
        child = load_compatible_actor(path, digest, reference)
        model = onnx.load(path, load_external_data=False)
        results = {"trained": {"path": str(path), "sha256": digest, "walk": trace(child)[0],
                              "matched_actions": open_loop(child, observations, parent_actions)}}
        for key, norm_only in (("normalizer-only", True), ("weights-only", False)):
            ablated = swapped(parent_model, model, norm_only)
            onnx.helper.set_model_props(ablated, {
                **parent_actor.get_modelmeta().custom_metadata_map,
                "run_path": f"m6-drift/{label}-{key} (diagnostic only)",
                "parent_sha256": parent_sha, "donor_sha256": digest,
            })
            payload = ablated.SerializeToString()
            artifact = args.output / f"{label}-{key}.onnx"
            artifact.write_bytes(payload)
            checksum = sha256(payload).hexdigest()
            actor = load_compatible_actor(artifact, checksum, reference)
            results[key] = {"path": str(artifact), "sha256": checksum, "walk": trace(actor)[0],
                            "matched_actions": open_loop(actor, observations, parent_actions)}
        report["children"][label] = results
    (args.output / "diagnosis.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
