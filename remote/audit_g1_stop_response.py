"""Audit trusted CPU pilot configs, checkpoints, immutable exports, and logs."""

from argparse import ArgumentParser
from hashlib import file_digest
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path

import numpy as np
import onnx
import torch
import yaml
from onnx import numpy_helper
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.nn import functional
from yaml.nodes import MappingNode, Node, ScalarNode

from check_g1_stop_exposure import SINGLE_ACTOR_OPS
from check_g1_stop_response import COHORT_PROBE_WORLDS, PROBE_TICKS
from check_g1_walk_retention import (
    CAPACITY_ARMS, COHORT_WORLDS, CPU_UPDATES, PENULTIMATE_ARM, RESPONSE_WORLDS, WIDE_RESPONSE_WORLDS,
)
from g1_stop_cohort import COHORT_COUNTS, COHORT_PROTOCOL
from g1_stop_response import CELLS, COST_NAME, COUNTS, PHASE_BINS, SPEED_BINS
from g1_walk_retention import (
    ANCHOR_DAMPING, ANCHOR_RMS_LIMIT, OUTPUT_PARAMETERS, PENULTIMATE_PARAMETERS, REGIMES, TRANSITION_REGIMES, read_bank,
)
from train_g1_curriculum import (
    RETAINED_PILOT_SAVE_INTERVAL, STEPS, STOP_COHORT_ARMS, STOP_PARENT, STOP_RESPONSE_ARMS, UNITREE_REV,
    ParentCheckpoint, load_parent_state,
)

SEEDS = (42, 43)


def save_iterations(parent: ParentCheckpoint) -> tuple[int, ...]:
    last = parent.iteration + CPU_UPDATES - 1
    return (*range(parent.iteration, last, RETAINED_PILOT_SAVE_INTERVAL), last)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def field(node: Node, key: str, *, pop: bool = False) -> Node:
    if isinstance(node, MappingNode):
        for index, (name, value) in enumerate(node.value):
            if isinstance(name, ScalarNode) and name.value == key:
                if pop:
                    node.value.pop(index)
                return value
    raise ValueError(f"Missing YAML field: {key}.")


def verify_config(control: Path, treatment: Path, seed: int, worlds: int, *, cohort: bool, capacity: bool) -> None:
    env, variant = (yaml.compose((path / "params/env.yaml").read_text()) for path in (control, treatment))
    if not capacity:
        added = field(field(variant, "rewards"), COST_NAME, pop=True)
        if yaml.serialize(added) != (
            "func: !!python/name:g1_stop_response.stop_planar_margin ''\nparams:\n  command_name: twist\nweight: -0.2\n"
        ):
            raise ValueError("Unexpected stop-margin term.")
    if yaml.serialize(env) != yaml.serialize(variant):
        raise ValueError("Runtime environments do not match after allowed differences.")
    scene = field(env, "scene")
    twist = field(field(env, "commands"), "twist")
    if any(node.value != expected for node, expected in (
        (field(env, "seed"), str(seed)), (field(scene, "num_envs"), str(worlds)),
        (field(field(scene, "terrain"), "num_envs"), str(worlds)),
        (field(twist, "moving_stop_probability"), "0.2"), (field(twist, "telemetry_protocol"), "stop-response-v1"),
    )):
        raise ValueError("CPU environment does not match the frozen pair.")
    if cohort and field(twist, "cohort_protocol").value != COHORT_PROTOCOL:
        raise ValueError("CPU environment lacks the frozen phase grid.")
    agent, variant = (yaml.compose((path / "params/agent.yaml").read_text()) for path in (control, treatment))
    for plan in (agent, variant):
        field(plan, "run_name", pop=True)
    if yaml.serialize(agent) != yaml.serialize(variant) or any(node.value != expected for node, expected in (
        (field(agent, "seed"), str(seed)), (field(agent, "max_iterations"), str(CPU_UPDATES)),
        (field(agent, "num_steps_per_env"), str(STEPS)),
        (field(agent, "save_interval"), str(RETAINED_PILOT_SAVE_INTERVAL)),
    )):
        raise ValueError("CPU agent does not match the frozen pair.")


def actor_tensors(path: Path) -> dict[str, np.ndarray]:
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model, full_check=True)
    graph = model.graph
    if (tuple(node.op_type for node in graph.node) != SINGLE_ACTOR_OPS
            or graph.input[0].type.tensor_type.shape.dim[-1].dim_value != 98
            or graph.output[0].type.tensor_type.shape.dim[-1].dim_value != 29
            or any(tensor.external_data for tensor in graph.initializer)):
        raise ValueError(f"Unexpected single-actor export at {path}.")
    tensors = {tensor.name: numpy_helper.to_array(tensor) for tensor in graph.initializer}
    if not all(np.isfinite(tensor).all() for tensor in tensors.values()):
        raise ValueError(f"Nonfinite ONNX weights at {path}.")
    return tensors


def cohort_counts(coverage: dict) -> np.ndarray:
    counts = np.array([coverage[name] for name in COHORT_COUNTS])
    overall = np.array([coverage[name] for name in COUNTS[:3]])
    if (counts.shape != (len(COHORT_COUNTS), CELLS) or counts.dtype.kind not in "iu"
            or (counts < 0).any() or (counts[:-1] < counts[1:]).any() or (counts[1:] > overall).any()):
        raise ValueError("Invalid scheduled stop counts.")
    return counts


def anchor_actions(tensors: dict[str, np.ndarray], bank: tuple[np.ndarray, ...]) -> tuple[torch.Tensor, ...]:
    weights = {name: torch.from_numpy(value.copy()) for name, value in tensors.items()}
    mean, std = (value for name, value in weights.items() if not name.startswith("mlp."))
    results = []
    for observations in bank:
        features = (torch.from_numpy(observations) - mean) / std
        for layer in (0, 2, 4, 6):
            features = functional.linear(features, weights[f"mlp.{layer}.weight"], weights[f"mlp.{layer}.bias"])
            if layer < 6:
                features = functional.elu(features)
        results.append(features)
    return tuple(results)


def audit(
    directory: Path, parent: dict, warm: dict, bank_digest: str, warm_digest: str | None, *, cohort: bool,
    trainable: frozenset[str] = OUTPUT_PARAMETERS, bank: tuple[np.ndarray, ...] = (),
    parent_spec: ParentCheckpoint = STOP_PARENT, transition_digest: str | None = None,
) -> dict:
    iterations = save_iterations(parent_spec)
    if {path.name for path in directory.glob("model_*.onnx")} != {f"model_{it}.onnx" for it in iterations}:
        raise ValueError(f"Unexpected checkpoint schedule at {directory}.")
    saves = {}
    previous_counts = np.zeros((len(COUNTS), CELLS), dtype=np.int64)
    previous_cohort = np.zeros((len(COHORT_COUNTS), CELLS), dtype=np.int64)
    baseline = anchor_actions(warm, bank) if bank else ()
    regimes = (*REGIMES, *TRANSITION_REGIMES) if transition_digest else REGIMES
    for iteration in iterations:
        checkpoint = directory / f"model_{iteration}.pt"
        export = checkpoint.with_suffix(".onnx")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        info = state["infos"]
        counter = parent_spec.counter + (iteration - parent_spec.iteration + 1) * STEPS
        if state["iter"] != iteration or info["env_state"]["common_step_counter"] != counter:
            raise ValueError(f"Unexpected step counter at {checkpoint}.")
        actor = state["actor_state_dict"]
        frozen = parent["actor_state_dict"]
        if actor.keys() != frozen.keys() or any(not torch.equal(actor[name], frozen[name]) for name in actor.keys() - trainable):
            raise ValueError(f"A frozen actor tensor changed at {checkpoint}.")
        tensors = actor_tensors(export)
        if (tensors.keys() != warm.keys()
                or any(not np.array_equal(tensors[name], warm[name]) for name in tensors.keys() - trainable)
                or any(not np.array_equal(tensors[name], actor[name].numpy()) for name in trainable)):
            raise ValueError(f"ONNX does not match its retained checkpoint at {export}.")
        retained, coverage = info["walk_retention"], info["stop_response"]
        rms = retained["action_rms"]
        if (retained["bank_sha256"] != bank_digest or retained["start_sha256"] != warm_digest
                or retained.get("transition_sha256") != transition_digest
                or retained["rms_limit"] != ANCHOR_RMS_LIMIT or retained["damping"] != ANCHOR_DAMPING
                or set(rms) != set(regimes) or not all(0 <= value <= ANCHOR_RMS_LIMIT + 1e-6 for value in rms.values())):
            raise ValueError(f"Invalid retention metadata at {checkpoint}.")
        if bank:
            actions = anchor_actions(tensors, bank)
            measured = {name: float((action - start).square().mean().sqrt()) for name, action, start in
                        zip(regimes, actions, baseline, strict=True)}
            if not all(0 <= value <= ANCHOR_RMS_LIMIT + 1e-6 and abs(value - rms[name]) <= 1e-6
                       for name, value in measured.items()):
                raise ValueError(f"Independent anchor action RMS mismatch at {checkpoint}: {measured} vs {rms}.")
            if iteration == iterations[-1] and any(np.array_equal(tensors[name], warm[name]) for name in trainable):
                raise ValueError(f"At least one permitted tensor did not move from the warm start at {checkpoint}.")
        counts = np.array([coverage[name] for name in COUNTS])
        if (counts.shape != previous_counts.shape or (counts < previous_counts).any()
                or (counts[0] < counts[1]).any() or (counts[1] < counts[2]).any() or (counts[3] < counts[4]).any()
                or counts[0].sum() != retained["exposures"]["moving_to_zero"]):
            raise ValueError(f"Invalid stop-coverage telemetry at {checkpoint}.")
        previous_counts = counts
        if cohort:
            scheduled = cohort_counts(coverage)
            if (scheduled < previous_cohort).any():
                raise ValueError(f"Scheduled stop counts decreased at {checkpoint}.")
            previous_cohort = scheduled
        saves[export.name] = {"checkpoint_sha256": digest(checkpoint), "onnx_sha256": digest(export),
                              "counter": counter, "retention": retained, "coverage": coverage}
        if bank:
            saves[export.name]["measured_action_rms"] = measured
    events = EventAccumulator(str(directory), size_guidance={"scalars": 0}).Reload()
    tags = events.Tags()["scalars"]
    if not any(tag.startswith("Loss/") for tag in tags) or not all(
        isfinite(event.value) for tag in tags for event in events.Scalars(tag)
    ):
        raise ValueError(f"Missing losses or nonfinite TensorBoard scalar at {directory}.")
    completed = previous_counts[1].reshape(SPEED_BINS, PHASE_BINS)
    return {"saves": saves, "finite_scalar_tags": len(tags),
            "runtime_yaml_sha256": {name: digest(directory / "params" / name) for name in ("env.yaml", "agent.yaml")},
            "completed_2s_per_speed_bin": completed.sum(axis=1).tolist(),
            "completed_2s_per_phase_bin": completed.sum(axis=0).tolist(),
            "completed_2s_cells": int(np.count_nonzero(completed))}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--bank-sha256", required=True)
    parser.add_argument("--bank", type=Path, help="Checksummed retention bank required for the capacity audit.")
    parser.add_argument("--warm", nargs=2, metavar=("ONNX", "SHA256"), required=True)
    protocol = parser.add_mutually_exclusive_group()
    protocol.add_argument("--wide", action="store_true")
    protocol.add_argument("--cohort", action="store_true")
    protocol.add_argument("--capacity", action="store_true")
    args = parser.parse_args()
    if args.capacity != (args.bank is not None):
        parser.error("--capacity and --bank must be used together")
    torch.set_num_threads(1)
    parent = load_parent_state(args.parent, STOP_PARENT)
    warm_path, warm_digest = Path(args.warm[0]), args.warm[1]
    if digest(warm_path) != warm_digest:
        raise ValueError("Warm-start checksum mismatch.")
    warm = actor_tensors(warm_path)
    cohort = args.cohort or args.capacity
    bank = read_bank(args.bank, args.bank_sha256) if args.capacity else ()
    worlds = COHORT_WORLDS if cohort else WIDE_RESPONSE_WORLDS if args.wide else RESPONSE_WORLDS
    arms = CAPACITY_ARMS if args.capacity else STOP_COHORT_ARMS if cohort else STOP_RESPONSE_ARMS
    iterations = save_iterations(STOP_PARENT)
    runs = {}
    for seed in SEEDS:
        names = [f"{arm}-seed{seed}" for arm in arms]
        directories = [args.root / name / "pilot" for name in names]
        verify_config(*directories, seed, worlds, cohort=cohort, capacity=args.capacity)
        for arm, name, directory in zip(arms, names, directories, strict=True):
            trainable = OUTPUT_PARAMETERS | PENULTIMATE_PARAMETERS if arm == PENULTIMATE_ARM else OUTPUT_PARAMETERS
            runs[name] = audit(directory, parent, warm, args.bank_sha256, warm_digest, cohort=cohort,
                               trainable=trainable, bank=bank)
            if args.capacity:
                runs[name]["trainable"] = sorted(trainable)
        first = f"model_{iterations[0]}.onnx"
        if not args.capacity and len({runs[name]["saves"][first]["onnx_sha256"] for name in names}) != 1:
            raise ValueError(f"The matched first exports must be identical (seed {seed}).")
    report = {"unitree_revision": UNITREE_REV, "worlds": worlds, "parent_sha256": STOP_PARENT.sha256, "warm_sha256": warm_digest,
              "versions": {name: version(name) for name in ("mjlab", "mujoco", "mujoco-warp", "rsl-rl-lib", "torch")},
              "validation_sha256": digest(args.root / "validation.json"), "runs": runs}
    if args.wide or cohort:
        probes = {}
        probe_worlds = COHORT_PROBE_WORLDS if cohort else worlds
        for seed in SEEDS:
            path = args.root / f"probe-seed{seed}.json"
            probe = json.loads(path.read_bytes())
            if (probe["seed"], probe["worlds"], probe["ticks"], probe["device"], probe["parent_sha256"], probe["warm_sha256"]) != (
                seed, probe_worlds, PROBE_TICKS, "cpu", STOP_PARENT.sha256, warm_digest,
            ):
                raise ValueError(f"Coverage probe does not match the paired run: {path}.")
            if cohort:
                attempts = cohort_counts(probe["stop_response"])[0]
                if (probe["cohort_protocol"] != COHORT_PROTOCOL or probe["packages"] != report["versions"]
                        or (attempts == 0).any() or attempts.sum() != probe["checked_cohort_switches"]):
                    raise ValueError(f"Incomplete phase-grid probe: {path}.")
            probes[str(seed)] = {"sha256": digest(path), "coverage": probe["stop_response"]}
        report["probes"] = probes
    if cohort:
        report["cohort_protocol"] = COHORT_PROTOCOL
    with (args.root / "training-audit.json").open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Verified {len(runs) * len(iterations)} checkpoint/export pairs and exact paired runtime YAML differences.")


if __name__ == "__main__":
    main()
