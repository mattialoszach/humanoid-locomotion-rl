"""Test CPU-only walking retention on our archived single-actor updates."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import onnx
from onnx import helper, numpy_helper
from onnxruntime import InferenceSession

from g1_m6_drift import skeleton
from g1_m6_zero_twist import GUARD_STOP_MPS, GUARD_SWITCH_S, GUARD_WALKS_MPS
from humanoid_learning.native_policy import DECIMATION, DEFAULT_BUNDLE, POLICY_DT, NativePolicyRun
from humanoid_learning.official_policy import (
    DEFAULT_POLICY, POLICY_SHA256, actor_action, load_compatible_actor, load_official_actor,
)
from humanoid_learning.policy_eval import FORWARD_COMMANDS_MPS, WalkScore, comparison_failures, measure_walk
from humanoid_learning.standing_eval import StandingTrial, measure_standing
from humanoid_learning.stopping_eval import SWITCH_TIMES_S, StopScore, measure_forward_stop, score_suite

SEED = 6280
MIXES = (0.0625, 0.125, 0.25, 0.5)
ANCHORS = (0.1, 1.0, 10.0, 100.0)
RIDGE = 1e-5
INPUTS = 98
TOPOLOGY = ("Sub", "Div", "Gemm", "Elu", "Gemm", "Elu", "Gemm", "Elu", "Gemm")
HIDDEN_WIDTHS = {"baseline": (512, 256, 128), "wide": (640, 320, 192), "extra": (896, 448, 256)}
SCHEDULE = tuple((speed, switch) for speed in FORWARD_COMMANDS_MPS for switch in SWITCH_TIMES_S)
SHIFTED_SCHEDULE = tuple((speed, switch) for speed in GUARD_STOP_MPS for switch in GUARD_SWITCH_S)


class Trace(NativePolicyRun):
    def __init__(self, actor: InferenceSession) -> None:
        self.observations: list[NDArray[np.float32]] = []
        super().__init__(DEFAULT_BUNDLE, actor)

    def observation(self, policy_step: int, previous_action: NDArray[np.float32]) -> NDArray[np.float32]:
        observation = super().observation(policy_step, previous_action)
        self.observations.append(observation)
        return observation


class Export:
    def __init__(self, path: Path, digest: str, reference: InferenceSession, *, allow_expanded: bool = False) -> None:
        self.actor = load_compatible_actor(path, digest, reference)
        self.model = onnx.load(path, load_external_data=False)
        self.digest = digest
        if tuple(node.op_type for node in self.model.graph.node) != TOPOLOGY:
            raise ValueError("Expected one affine normalizer followed by one ELU MLP.")
        self.tensors = {tensor.name: numpy_helper.to_array(tensor) for tensor in self.model.graph.initializer}
        self.normalizer = tuple(node.input[1] for node in self.model.graph.node[:2])
        self.layers = tuple(tuple(node.input[1:]) for node in self.model.graph.node if node.op_type == "Gemm")
        widths = HIDDEN_WIDTHS.values() if allow_expanded else (HIDDEN_WIDTHS["baseline"],)
        shapes = tuple(self.tensors[weight].shape for weight, _ in self.layers)
        expected_shapes = [tuple(zip((*width, 29), (INPUTS, *width), strict=True)) for width in widths]
        if (tuple(self.tensors[name].shape for name in self.normalizer) != ((1, INPUTS),) * 2
                or shapes not in expected_shapes
                or any(self.tensors[bias].shape != shape[:1] for (_, bias), shape in zip(self.layers, shapes, strict=True))):
            raise ValueError("Unexpected normalizer or actor dimensions.")
        if (not all(tensor.dtype == np.float32 and np.isfinite(tensor).all() for tensor in self.tensors.values())
                or not np.all(self.tensors[self.normalizer[1]] > 0)):
            raise ValueError("Invalid initializer values.")

    def features(self, observation: NDArray[np.float32]) -> NDArray[np.float32]:
        mean, denom = (self.tensors[name] for name in self.normalizer)
        hidden = (observation - mean) / denom
        for weight, bias in self.layers[:-1]:
            linear = hidden @ self.tensors[weight].T + self.tensors[bias]
            hidden = np.maximum(linear, 0) + np.expm1(np.minimum(linear, 0))
        return hidden

    def outputs(self, observation: NDArray[np.float32]) -> NDArray[np.float32]:
        weight, bias = self.layers[-1]
        return self.features(observation) @ self.tensors[weight].T + self.tensors[bias]

    def verify_outputs(self, observation: NDArray[np.float32]) -> None:
        sample = observation[::max(len(observation) // 64, 1)]
        expected = np.stack([actor_action(self.actor, entry.reshape(1, INPUTS)) for entry in sample])
        np.testing.assert_allclose(self.outputs(sample), expected, atol=1e-5, rtol=1e-5)

    def save(self, path: Path, child: "Export", tensors: dict[str, NDArray[np.float32]], method: str) -> str:
        model = deepcopy(self.model)
        for tensor in model.graph.initializer:
            if tensor.name in tensors:
                tensor.CopyFrom(numpy_helper.from_array(tensors[tensor.name].astype(np.float32), tensor.name))
        helper.set_model_props(model, {
            **{item.key: item.value for item in model.metadata_props},
            "run_path": "m6-retention-cpu-experiment",
            "retention_parent_sha256": self.digest,
            "retention_update_sha256": child.digest,
            "retention_method": method,
        })
        onnx.checker.check_model(model, full_check=True)
        payload = model.SerializeToString()
        path.write_bytes(payload)
        return sha256(payload).hexdigest()


def training_schedule(seed: int, count: int) -> list[tuple[float, int]]:
    rng = np.random.default_rng(seed)
    excluded = {round(switch / POLICY_DT) for switch in (*SWITCH_TIMES_S, *GUARD_SWITCH_S)}
    ticks = np.array([tick for tick in range(153, 346) if tick not in excluded])
    return [(float(speed), int(tick)) for speed, tick in zip(
        rng.uniform(0.22, 0.78, size=count), rng.choice(ticks, size=count, replace=False), strict=True,
    )]


def bank(actor: InferenceSession, schedule: list[tuple[float, int]]) -> tuple[NDArray[np.float32], ...]:
    walk, stop, stand = [], [], []
    run = Trace(actor)
    for speed, tick in schedule:
        run.observations.clear()
        run.reset(seconds=11, forward_mps=speed)
        total_steps = (tick + round(3.5 / POLICY_DT)) * DECIMATION
        while not run.finished() and run.substep < total_steps:
            if run.substep == tick * DECIMATION:
                run.stop_walking()
            run.step()
        if run.substep != total_steps or len(run.observations) != total_steps // DECIMATION:
            raise ValueError("Training bank trajectory failed to finish.")
        walk.extend(run.observations[:tick])
        stop.extend(run.observations[tick:])
    for heading in (4.5, 94.5, 184.5, 274.5):
        run.observations.clear()
        outcome = measure_standing(run, StandingTrial(9, push_heading_deg=heading))
        if outcome["fall"] is not None:
            raise ValueError("Standing training bank trajectory fell.")
        stand.extend(run.observations)
    return tuple(np.concatenate(part) for part in (walk, stop, stand))


def affine_features(policy: Export, observation: NDArray[np.float32]) -> NDArray[np.float64]:
    features = policy.features(observation).astype(np.float64)
    return np.column_stack((features, np.ones(len(features))))


def gram(features: NDArray[np.float64]) -> NDArray[np.float64]:
    return features.T @ features / len(features)


def rms(left: NDArray[np.float32], right: NDArray[np.float32]) -> float:
    return float(np.sqrt(np.mean((left - right) ** 2)))


def score(
    actor: InferenceSession, digest: str, reference_walks: list[WalkScore], reference_stops: list[StopScore],
) -> dict:
    run = NativePolicyRun(DEFAULT_BUNDLE, actor)
    walks = [measure_walk(run, speed) for speed in (*FORWARD_COMMANDS_MPS, *GUARD_WALKS_MPS)]
    failures = [comparison_failures(reference, candidate)
                for reference, candidate in zip(reference_walks, walks, strict=True)]
    stops, _ = score_suite([measure_forward_stop(run, *case) for case in SCHEDULE], reference_stops, digest)
    return {"walking_passed": not any(failures[:len(FORWARD_COMMANDS_MPS)]),
            "walking_guard_passed": not any(failures[len(FORWARD_COMMANDS_MPS):]),
            "walks": walks, "walk_failures": failures, "stops": stops}


def reference_scores(official: InferenceSession) -> tuple[list[WalkScore], list[StopScore]]:
    reference = NativePolicyRun(DEFAULT_BUNDLE, official)
    return ([measure_walk(reference, speed) for speed in (*FORWARD_COMMANDS_MPS, *GUARD_WALKS_MPS)],
            [measure_forward_stop(reference, *case) for case in SCHEDULE])


def score_runs(official: InferenceSession, runs: list[Path], output: Path, include_shifted: bool) -> None:
    walks, stops = reference_scores(official)
    shifted = []
    if include_shifted:
        reference = NativePolicyRun(DEFAULT_BUNDLE, official)
        shifted = [measure_forward_stop(reference, *case) for case in SHIFTED_SCHEDULE]
    for run in runs:
        paths = sorted(run.glob("model_*.onnx"))
        if not paths:
            raise ValueError(f"No checkpoint-specific ONNX exports in {run}.")
        scores = {}
        for path in paths:
            digest = sha256(path.read_bytes()).hexdigest()
            candidate = Export(path, digest, official)
            result = scores[path.name] = score(candidate.actor, digest, walks, stops)
            shifted_passes = "-"
            if include_shifted:
                native_run = NativePolicyRun(DEFAULT_BUNDLE, candidate.actor)
                result["shifted"], _ = score_suite(
                    [measure_forward_stop(native_run, *case) for case in SHIFTED_SCHEDULE], shifted, digest,
                )
                shifted_passes = result["shifted"]["passes"]
            print(run.parent.name, path.name, result["walking_passed"], result["walking_guard_passed"],
                  result["stops"]["passes"], shifted_passes, flush=True)
        (output / f"{run.parent.name}.json").write_text(json.dumps(scores, indent=2) + "\n")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--parent", nargs=2, metavar=("PATH", "SHA256"))
    modes.add_argument("--score-runs", nargs="+", metavar="RUN_DIR", type=Path)
    parser.add_argument("--shifted", action="store_true", help="Also score shifted stops with --score-runs.")
    parser.add_argument("--update", nargs=3, metavar=("LABEL", "PATH", "SHA256"), action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.shifted and not args.score_runs:
        parser.error("--shifted requires --score-runs.")
    labels = [update[0] for update in args.update]
    if len(set(labels)) != len(labels) or any(not label.replace("-", "").isalnum() for label in labels):
        parser.error("Use unique alphanumeric or hyphenated update labels.")
    args.output.mkdir(parents=True, exist_ok=False)
    official = load_official_actor(DEFAULT_POLICY)
    if args.score_runs:
        if args.update or len({run.parent.name for run in args.score_runs}) != len(args.score_runs):
            parser.error("Use separate run parents, without --update, for --score-runs.")
        score_runs(official, args.score_runs, args.output, args.shifted)
        return
    parent = Export(Path(args.parent[0]), args.parent[1], official)
    geometry = skeleton(parent.model)
    train, held_out = training_schedule(SEED, 32), training_schedule(SEED + 1, 12)
    parent_train = bank(parent.actor, train)
    bank_path = args.output / "m5-anchor.npz"
    np.savez_compressed(bank_path, walking=parent_train[0], standing=parent_train[2])
    print(f"Anchor bank SHA-256: {sha256(bank_path.read_bytes()).hexdigest()}", flush=True)
    if not args.update:
        return
    reference_walks, reference_stops = reference_scores(official)
    parent_validation = bank(parent.actor, held_out)
    report = {"parent_sha256": parent.digest, "reference_sha256": POLICY_SHA256,
              "training_schedule_speed_tick": train, "validation_schedule_speed_tick": held_out,
              "seed": SEED, "ridge": RIDGE,
              "parent": score(parent.actor, parent.digest, reference_walks, reference_stops), "updates": {}}
    report_path = args.output / "results.json"
    for label, path, digest in args.update:
        child = Export(Path(path), digest, official)
        if geometry != skeleton(child.model) or parent.tensors.keys() != child.tensors.keys():
            raise ValueError("Parent and update must have identical normalized MLP topology.")
        child_train, child_validation = bank(child.actor, train), bank(child.actor, held_out)
        walk, stop, stand = (np.concatenate(parts) for parts in zip(parent_train, child_train, strict=True))
        validation = tuple(np.concatenate(parts) for parts in zip(parent_validation, child_validation, strict=True))
        parent.verify_outputs(np.concatenate(parent_validation))
        child.verify_outputs(np.concatenate(child_validation))
        parent_action = tuple(parent.outputs(part) for part in validation)
        child_action = tuple(child.outputs(part) for part in validation)
        stop_features = affine_features(parent, stop)
        stop_gram = gram(stop_features)
        anchor_gram = gram(affine_features(parent, walk)) + gram(affine_features(parent, stand))
        target = child.outputs(stop) - parent.outputs(stop)
        fit = stop_features.T @ target / len(stop_features)
        update = {"sha256": digest, "bank_samples_walk_stop_stand": [len(walk), len(stop), len(stand)],
                  "validation_samples_walk_stop_stand": list(map(len, validation)), "trials": {}}
        report["updates"][label] = update
        candidates = {"unmodified": None}
        for fraction in MIXES:
            candidates[f"mix-{fraction}"] = {
                name: tensor + fraction * (child.tensors[name] - tensor)
                for name, tensor in parent.tensors.items() if name not in parent.normalizer
            }
        weight, bias = parent.layers[-1]
        for anchor in ANCHORS:
            delta = np.linalg.solve(stop_gram + anchor * anchor_gram + RIDGE * np.eye(len(stop_gram)), fit)
            candidates[f"anchor-{anchor}"] = {weight: parent.tensors[weight] + delta[:-1].T,
                                               bias: parent.tensors[bias] + delta[-1]}
        for name, tensors in candidates.items():
            if tensors is None:
                actor, candidate_hash = child.actor, digest
            else:
                destination = args.output / f"{label}-{name}.onnx"
                candidate_hash = parent.save(destination, child, tensors, name)
                actor = load_compatible_actor(destination, candidate_hash, official)
            actions = tuple(np.stack([actor_action(actor, row.reshape(1, INPUTS)) for row in part])
                            for part in validation)
            result = score(actor, candidate_hash, reference_walks, reference_stops)
            result.update({"action_rms_vs_parent_walk_stop_stand": [rms(*pair) for pair in zip(
                actions, parent_action, strict=True)],
                "action_rms_vs_update_walk_stop_stand": [rms(*pair) for pair in zip(actions, child_action, strict=True)]})
            update["trials"][name] = result
            print(label, name, result["walking_passed"], result["walking_guard_passed"],
                  result["stops"]["passes"], result["action_rms_vs_parent_walk_stop_stand"], flush=True)
            report_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
