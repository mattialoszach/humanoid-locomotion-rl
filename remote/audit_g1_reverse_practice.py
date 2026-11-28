"""Verify the matched reverse practice CPU runs using the original retention audit."""

from argparse import ArgumentParser
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from yaml.nodes import MappingNode

from audit_g1_stop_response import actor_tensors, audit, digest, field
from check_g1_reverse_practice import ARMS, BANK_SHA256, PARENT, PARENT_ONNX_SHA256, REVERSE_BANK_SHA256, SEEDS
from check_g1_walk_retention import COHORT_WORLDS, CPU_UPDATES
from g1_reverse_practice import PRACTICE_COUNTS
from g1_stop_cohort import COHORT_PROTOCOL
from g1_stop_response import COST_NAME, PHASE_BINS
from g1_walk_retention import OUTPUT_PARAMETERS, PENULTIMATE_PARAMETERS, read_bank
from train_g1_curriculum import RETAINED_PILOT_SAVE_INTERVAL, STEPS, UNITREE_REV, load_parent_state


def verify_config(control: Path, reverse: Path, seed: int) -> None:
    env, treatment = (yaml.compose((run / "params/env.yaml").read_text()) for run in (control, reverse))
    for variant, direction in ((env, "1"), (treatment, "-1")):
        twist = field(field(variant, "commands"), "twist")
        if field(twist, "practice_direction", pop=True).value != direction or field(twist, "cohort_protocol").value != COHORT_PROTOCOL:
            raise ValueError("CPU direction or phase-grid sampling contract changed.")
    scene, rewards = field(env, "scene"), field(env, "rewards")
    if (yaml.serialize(env) != yaml.serialize(treatment) or not isinstance(rewards, MappingNode)
            or any(name.value == COST_NAME for name, _ in rewards.value)):
        raise ValueError("Runtime environments differ beyond practice direction or enable the stop penalty.")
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


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("parent_onnx", type=Path)
    parser.add_argument("bank", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if digest(args.parent_onnx) != PARENT_ONNX_SHA256 or digest(args.root / "reverse-bank.json") != REVERSE_BANK_SHA256:
        raise ValueError("Parent export or frozen reverse bank does not match.")
    parent, warm = load_parent_state(args.parent, PARENT), actor_tensors(args.parent_onnx)
    trainable = OUTPUT_PARAMETERS | PENULTIMATE_PARAMETERS
    if not all(np.array_equal(weight, parent["actor_state_dict"][name].numpy())
               for name, weight in warm.items() if name.startswith("mlp.")):
        raise ValueError("The parent checkpoint and export weights do not match.")
    bank = read_bank(args.bank, BANK_SHA256)
    runs = {}
    for seed in SEEDS:
        names = [f"{arm}-seed{seed}" for arm in ARMS]
        directories = [args.root / name / "pilot" for name in names]
        verify_config(*directories, seed)
        for arm, name, directory in zip(ARMS, names, directories, strict=True):
            runs[name] = audit(directory, parent, warm, BANK_SHA256, None, cohort=True, trainable=trainable,
                               bank=bank, parent_spec=PARENT)
            verify_coverage(runs[name], reverse=arm == "reverse")
    report = {"protocol": "m6-reverse-practice-v1", "unitree_revision": UNITREE_REV, "worlds": COHORT_WORLDS,
              "parent_sha256": PARENT.sha256, "parent_onnx_sha256": PARENT_ONNX_SHA256, "bank_sha256": BANK_SHA256,
              "reverse_bank_sha256": REVERSE_BANK_SHA256,
              "versions": {name: version(name) for name in ("mjlab", "mujoco", "mujoco-warp", "rsl-rl-lib", "torch")},
              "runs": runs}
    with (args.root / "training-audit.json").open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Verified {sum(len(run['saves']) for run in runs.values())} reverse-practice exports and paired runtime YAMLs.")


if __name__ == "__main__":
    main()
