"""Verify the matched reverse practice CPU runs using the original retention audit."""

from argparse import ArgumentParser
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch
import yaml
from yaml.nodes import MappingNode

from audit_g1_stop_response import actor_tensors, audit, digest, field
from check_g1_reverse_practice import (
    ARMS, BANK_SHA256, BRAKING_ARMS, BRAKING_BANK_SHA256, PARENT, PARENT_ONNX_SHA256, REVERSE_BANK_SHA256, SEEDS,
)
from check_g1_walk_retention import COHORT_WORLDS, CPU_UPDATES
from g1_reverse_practice import BRAKING_COST, BRAKING_WEIGHT, PRACTICE_COUNTS
from g1_stop_cohort import COHORT_PROTOCOL
from g1_stop_response import COST_NAME, PHASE_BINS
from g1_walk_retention import OUTPUT_PARAMETERS, PENULTIMATE_PARAMETERS, read_bank, read_transition_bank
from train_g1_curriculum import RETAINED_PILOT_SAVE_INTERVAL, STEPS, UNITREE_REV, load_parent_state


def verify_config(control: Path, reverse: Path, seed: int, *, braking: bool) -> None:
    env, treatment = (yaml.compose((run / "params/env.yaml").read_text()) for run in (control, reverse))
    for variant, direction in ((env, "-1" if braking else "1"), (treatment, "-1")):
        twist = field(field(variant, "commands"), "twist")
        if field(twist, "practice_direction", pop=True).value != direction or field(twist, "cohort_protocol").value != COHORT_PROTOCOL:
            raise ValueError("CPU direction or phase-grid sampling contract changed.")
    scene, rewards = field(env, "scene"), field(env, "rewards")
    if braking:
        term = field(field(treatment, "rewards"), BRAKING_COST, pop=True)
        if (field(term, "func").tag != "tag:yaml.org,2002:python/name:g1_reverse_practice.reverse_braking_cost"
                or float(field(term, "weight").value) != BRAKING_WEIGHT
                or field(field(term, "params"), "command_name").value != "twist"):
            raise ValueError("Unexpected configured reverse braking term.")
    if (yaml.serialize(env) != yaml.serialize(treatment) or not isinstance(rewards, MappingNode)
            or any(name.value in (COST_NAME, BRAKING_COST) for name, _ in rewards.value)):
        raise ValueError("Runtime environments differ beyond the one declared treatment.")
    agent, variant = (yaml.compose((run / "params/agent.yaml").read_text()) for run in (control, reverse))
    for plan in (agent, variant):
        field(plan, "run_name", pop=True)
    if yaml.serialize(agent) != yaml.serialize(variant) or any(node.value != expected for node, expected in (
        (field(env, "seed"), str(seed)), (field(agent, "seed"), str(seed)),
        (field(scene, "num_envs"), str(COHORT_WORLDS)),
        (field(field(scene, "terrain"), "num_envs"), str(COHORT_WORLDS)),
        (field(agent, "max_iterations"), str(CPU_UPDATES)), (field(agent, "num_steps_per_env"), str(STEPS)),
        (field(agent, "save_interval"), str(RETAINED_PILOT_SAVE_INTERVAL)),
        (field(agent, "load_run"), f"^{PARENT.run}$"),
        (field(agent, "load_checkpoint"), rf"^model_{PARENT.iteration}\.pt$"),
    )):
        raise ValueError("CPU agent, parent or world count changed.")


def verify_coverage(run: dict, *, reverse: bool) -> None:
    previous = np.zeros((len(PRACTICE_COUNTS), PHASE_BINS), dtype=np.int64)
    for save in run["saves"].values():
        cover = save["coverage"]
        counts = np.array([cover[name] for name in PRACTICE_COUNTS])
        forward = np.array([cover[f"cohort_{name}"][:PHASE_BINS] for name in ("starts", "completed_2s", "completed_4s")])
        if (counts.shape != previous.shape or counts.dtype.kind not in "iu" or (counts < previous).any()
                or (counts[0] > cover["cohort_attempts"][:PHASE_BINS]).any() or (counts[:2] < counts[1:3]).any()
                or (np.any(forward) if reverse else not np.array_equal(forward, counts[:3]))):
            raise ValueError("Impossible or misclassified direction-specific practice counts.")
        previous = counts
    run["final_practice_coverage"] = dict(zip(PRACTICE_COUNTS, previous.tolist(), strict=True))


def verify_braking_signal(control: Path, treatment: Path, first_save: str) -> dict[str, int]:
    first_control, first_treatment = (actor_tensors(directory / first_save) for directory in (control, treatment))
    if not all(np.array_equal(weight, first_treatment[name]) for name, weight in first_control.items()):
        raise ValueError("Matched actors differ before the first eligible reverse stop.")
    control_events, treatment_events = (EventAccumulator(str(directory), size_guidance={"scalars": 0}).Reload()
                                        for directory in (control, treatment))
    tag = f"Episode_Reward/{BRAKING_COST}"
    if tag in control_events.Tags()["scalars"] or tag not in treatment_events.Tags()["scalars"]:
        raise ValueError("Unexpected distribution of reward logs across the matched arms.")
    count = sum(event.value < 0 for event in treatment_events.Scalars(tag))
    if count == 0:
        raise ValueError("No reverse braking signal reached a logged episode.")
    return {"negative_reward_logs": count}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("parent_onnx", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("--transition-bank", nargs=2, metavar=("PATH", "SHA256"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    braking = args.transition_bank is not None
    bank_digest = BRAKING_BANK_SHA256 if braking else REVERSE_BANK_SHA256
    if digest(args.parent_onnx) != PARENT_ONNX_SHA256 or digest(args.root / "reverse-bank.json") != bank_digest:
        raise ValueError("Parent export or frozen reverse bank does not match.")
    parent, warm = load_parent_state(args.parent, PARENT), actor_tensors(args.parent_onnx)
    trainable = OUTPUT_PARAMETERS | PENULTIMATE_PARAMETERS
    if not all(np.array_equal(weight, parent["actor_state_dict"][name].numpy())
               for name, weight in warm.items() if name.startswith("mlp.")):
        raise ValueError("The parent checkpoint and export weights do not match.")
    bank = read_bank(args.bank, BANK_SHA256)
    transition_digest = None
    arms = BRAKING_ARMS if braking else ARMS
    if braking:
        transition_path, transition_digest = args.transition_bank
        bank += read_transition_bank(Path(transition_path), transition_digest)
    runs = {}
    signal = {}
    for seed in SEEDS:
        names = [f"{arm}-seed{seed}" for arm in arms]
        directories = [args.root / name / "pilot" for name in names]
        verify_config(*directories, seed, braking=braking)
        for arm, name, directory in zip(arms, names, directories, strict=True):
            runs[name] = audit(directory, parent, warm, BANK_SHA256, None, cohort=True, trainable=trainable,
                               bank=bank, parent_spec=PARENT, transition_digest=transition_digest)
            verify_coverage(runs[name], reverse=braking or arm == "reverse")
        if braking:
            first = next(iter(runs[names[1]]["saves"]))
            if any(any(runs[name]["saves"][first]["coverage"]["practice_starts"]) for name in names):
                raise ValueError("Cannot use the first export as a pre-exposure control.")
            signal[str(seed)] = verify_braking_signal(*directories, first)
    report = {"protocol": "m6-reverse-braking-v1" if braking else "m6-reverse-practice-v1",
              "unitree_revision": UNITREE_REV, "worlds": COHORT_WORLDS,
              "parent_sha256": PARENT.sha256, "parent_onnx_sha256": PARENT_ONNX_SHA256, "bank_sha256": BANK_SHA256,
              "reverse_bank_sha256": bank_digest,
              "versions": {name: version(name) for name in ("mjlab", "mujoco", "mujoco-warp", "rsl-rl-lib", "torch")},
              "runs": runs}
    if braking:
        report["transition_sha256"] = transition_digest
        report["reward_signal"] = signal
    with (args.root / "training-audit.json").open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Verified {sum(len(run['saves']) for run in runs.values())} reverse-practice exports and paired runtime YAMLs.")


if __name__ == "__main__":
    main()
