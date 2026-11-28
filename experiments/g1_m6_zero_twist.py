"""Build and score a trained-only forward/stop ONNX with explicit zero-twist dispatch."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import onnx
from onnx import TensorProto, compose, helper
from onnxruntime import InferenceSession

from humanoid_learning.native_policy import DEFAULT_BUNDLE, NativePolicyRun
from humanoid_learning.official_policy import (
    DEFAULT_POLICY, OBSERVATION_SLICES, POLICY_SHA256, UNITREE_REVISION,
    actor_action, load_compatible_actor, load_official_actor, probe_observations,
)
from humanoid_learning.policy_eval import (
    FORWARD_COMMANDS_MPS, comparison_failures, evaluate_policies, measure_walk,
)
from humanoid_learning.standing_eval import (
    MIN_PUSH_PASSES, PERTURBED_SECONDS, PUSH_HEADINGS_DEG, StandingTrial, evaluate_standing, measure_standing,
)
from humanoid_learning.stopping_eval import SWITCH_TIMES_S, evaluate_stopping, measure_forward_stop, score_suite

GUARD_WALKS_MPS = (0.375, 0.625)
GUARD_STOP_MPS = (0.375, 0.5, 0.625)
GUARD_SWITCH_S = (4.7, 4.9, 5.1)
COMMAND_START, COMMAND_STOP = OBSERVATION_SLICES["command"]


def branch(path: Path, digest: str, name: str) -> onnx.GraphProto:
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"Policy SHA-256 mismatch for {path}.")
    source = onnx.load_model_from_string(payload)
    if (source.ir_version, [(op.domain, op.version) for op in source.opset_import]) != (8, [("", 18)]):
        raise ValueError("Expected the archived IR 8 / opset 18 export.")
    if source.functions or any(tensor.external_data for tensor in source.graph.initializer):
        raise ValueError("Expected a self-contained actor export.")
    if any(attr.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
           for node in source.graph.node for attr in node.attribute):
        raise ValueError("Use a direct training export, not a composite actor.")
    graph = compose.add_prefix_graph(source.graph, f"{name}/", rename_inputs=False)
    graph.name = name
    del graph.input[:]
    return graph


def compose_actor(
    moving: tuple[Path, str], zero: tuple[Path, str], metadata: dict[str, str],
) -> bytes:
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Gather", ["obs", "command_indices"], ["twist"], axis=1),
             helper.make_node("Abs", ["twist"], ["abs_twist"]),
             helper.make_node("ReduceMax", ["abs_twist"], ["peak_component"], keepdims=0),
             helper.make_node("Equal", ["peak_component", "zero"], ["is_still_command"]),
             helper.make_node("If", ["is_still_command"], ["actions"],
                              then_branch=branch(*zero, "zero_twist"),
                              else_branch=branch(*moving, "nonzero_twist"))],
            "g1-m6-trained-forward-stop-v1",
            [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 98])],
            [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 29])],
            [helper.make_tensor("command_indices", TensorProto.INT64, [COMMAND_STOP - COMMAND_START],
                                list(range(COMMAND_START, COMMAND_STOP))),
             helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0])],
        ), ir_version=8, opset_imports=[helper.make_opsetid("", 18)],
    )
    helper.set_model_props(model, {
        **metadata, "run_path": "g1-m6-trained-forward-stop-v1 (inference only)",
        "nonzero_twist_source_sha256": moving[1], "zero_twist_source_sha256": zero[1],
        "dispatch": f"obs[0,{COMMAND_START}:{COMMAND_STOP}] exactly zero selects the trained zero source; "
                    "otherwise the trained moving source; forward-only evaluation",
    })
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


class BranchAudit(NativePolicyRun):
    def __init__(self, artifact: InferenceSession, moving: InferenceSession, zero: InferenceSession) -> None:
        super().__init__(DEFAULT_BUNDLE, artifact)
        self.moving, self.zero = moving, zero
        self.counts = {"nonzero": 0, "zero": 0}

    def probe(self, obs: NDArray[np.float32]) -> None:
        nonzero = bool(obs[0, COMMAND_START:COMMAND_STOP].any())
        np.testing.assert_array_equal(actor_action(self.actor, obs), actor_action(self.moving if nonzero else self.zero, obs))
        self.counts["nonzero" if nonzero else "zero"] += 1

    def observation(self, policy_step: int, previous_action: NDArray[np.float32]) -> NDArray[np.float32]:
        obs = super().observation(policy_step, previous_action)
        self.probe(obs)
        return obs


def guard(official: InferenceSession, candidate: NativePolicyRun, digest: str) -> dict:
    reference = NativePolicyRun(DEFAULT_BUNDLE, official)
    walks = []
    for speed in GUARD_WALKS_MPS:
        baseline, trial = measure_walk(reference, speed), measure_walk(candidate, speed)
        walks.append({"official": baseline, "candidate": trial, "failures": comparison_failures(baseline, trial)})
    pushes = [measure_standing(candidate, StandingTrial(PERTURBED_SECONDS, push_heading_deg=heading + 9))
              for heading in PUSH_HEADINGS_DEG]
    push_passes = sum(trial["passed"] for trial in pushes)
    passed = not any(walk["failures"] for walk in walks) and push_passes >= MIN_PUSH_PASSES and not any(
        trial["fall"] for trial in pushes
    )
    schedule = [(speed, switch) for speed in GUARD_STOP_MPS for switch in GUARD_SWITCH_S]
    nominal = [(speed, switch) for speed in FORWARD_COMMANDS_MPS for switch in SWITCH_TIMES_S]
    for speed, switch in nominal:
        measure_forward_stop(candidate, speed, switch)
    references = [measure_forward_stop(reference, speed, switch) for speed, switch in schedule]
    official_stops, _ = score_suite(references, references, POLICY_SHA256)
    trials = [measure_forward_stop(candidate, speed, switch) for speed, switch in schedule]
    scored_stops, stops_passed = score_suite(trials, references, digest)
    return {"protocol_id": "m6-forward-stop-guard-v1", "extra_walks": walks, "shifted_pushes": pushes,
            "shifted_push_passes": push_passes, "walking_standing_passed": passed,
            "shifted_stops_official": official_stops, "shifted_stops_candidate": scored_stops,
            "passed": passed and stops_passed}


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--moving", type=Path, required=True)
    parser.add_argument("--moving-sha256", required=True)
    parser.add_argument("--zero", type=Path, required=True)
    parser.add_argument("--zero-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if POLICY_SHA256 in (args.moving_sha256, args.zero_sha256):
        parser.error("The pinned Unitree actor is an evaluation reference, not a candidate branch.")
    reference = load_official_actor(DEFAULT_POLICY)
    moving_source = (args.moving, args.moving_sha256)
    zero_source = (args.zero, args.zero_sha256)
    moving = load_compatible_actor(*moving_source, reference)
    zero = load_compatible_actor(*zero_source, reference)
    payload = compose_actor(moving_source, zero_source, moving.get_modelmeta().custom_metadata_map)
    digest = sha256(payload).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    policy = args.output / "policy.onnx"
    policy.write_bytes(payload)
    actor = load_compatible_actor(policy, digest, reference)
    audit = BranchAudit(actor, moving, zero)
    for obs in probe_observations().values():
        audit.probe(obs)
    for index in range(COMMAND_START, COMMAND_STOP):
        for component in (-1e-8, 1e-8, -0.0):
            obs = probe_observations()["standing"]
            obs[0, index] = component
            audit.probe(obs)

    scores = {}
    for label, evaluate in (("m4", evaluate_policies), ("m5", evaluate_standing), ("m6", evaluate_stopping)):
        report, passed = evaluate(DEFAULT_BUNDLE, DEFAULT_POLICY, (policy, digest))
        path = args.output / f"{label}.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        scores[label] = {"passed": passed, "report_sha256": sha256(path.read_bytes()).hexdigest()}
    held_out = guard(reference, audit, digest)
    guard_path = args.output / "guard.json"
    guard_path.write_text(json.dumps(held_out, indent=2, allow_nan=False) + "\n")
    passed = all(score["passed"] for score in scores.values()) and held_out["passed"]
    manifest = {
        "protocol_id": "m6-trained-forward-stop-composite-v1", "unitree_revision": UNITREE_REVISION,
        "policy_sha256": digest,
        "moving": {"policy": str(args.moving), "sha256": args.moving_sha256},
        "zero": {"policy": str(args.zero), "sha256": args.zero_sha256},
        "evaluation_reference_sha256": POLICY_SHA256,
        "reference_manifest_sha256": sha256((DEFAULT_BUNDLE / "manifest.json").read_bytes()).hexdigest(),
        "bit_exact_branch_observations": audit.counts, "frozen_gates": scores,
        "guard_sha256": sha256(guard_path.read_bytes()).hexdigest(), "passed": passed,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"frozen_gates": {key: val["passed"] for key, val in scores.items()},
                      "guard_stops": held_out["shifted_stops_candidate"]["passes"],
                      "guard_pushes": held_out["shifted_push_passes"], "passed": passed, "policy_sha256": digest}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
