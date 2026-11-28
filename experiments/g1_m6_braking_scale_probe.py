"""Test whether larger braking-only weight deltas improve native stopping."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from g1_m6_axes import AxisRun, suite
from g1_m6_restart import SCHEDULE, measure as measure_restart
from g1_m6_retention import SHIFTED_SCHEDULE, Export, reference_scores, score
from g1_m6_reverse_bank import BRAKING_PROTOCOL, schedule
from g1_m6_score_reverse import full_gates, measure_bank, to_cases
from g1_m6_score_stop_response import write_json
from humanoid_learning.native_policy import DEFAULT_BUNDLE, NativePolicyRun
from humanoid_learning.official_policy import DEFAULT_POLICY, actor_action, load_official_actor
from humanoid_learning.stopping_eval import measure_forward_stop, score_suite

PROTOCOL = "m6-cpu-braking-scale-probe-v1"
SEEDS = (42, 43)
SAVES = ("model_6312.onnx", "model_6323.onnx")
SCALES = (1, 2, 4, 8, 16)
WEIGHTS = tuple(f"mlp.{index}.{kind}" for index in (4, 6) for kind in ("weight", "bias"))


def raw_actions(export: Export, observations: NDArray[np.float32]) -> NDArray[np.float32]:
    return np.stack([actor_action(export.actor, observation[None, :]) for observation in observations])


def run_pair(root: Path, output: Path, path: Path, audit: dict, seed: int) -> dict:
    official = load_official_actor(DEFAULT_POLICY)
    parent = Export(path, audit["parent_onnx_sha256"], official)
    bank = schedule(BRAKING_PROTOCOL)
    development, holdout = to_cases(bank["development"]), to_cases(bank["holdout"])
    parent_score = measure_bank(parent.actor, development)
    baseline = parent_score["passes"], -parent_score["late_planar_ticks"]
    with np.load(root / "forward-transitions.npz", allow_pickle=False) as archive:
        anchors = {name: archive[name] for name in archive.files}
    parent_actions = {name: raw_actions(parent, observations) for name, observations in anchors.items()}
    results = {}
    for save in SAVES:
        arms = []
        for arm in ("control", "braking"):
            name = f"{arm}-seed{seed}"
            arm_hash = audit["runs"][name]["saves"][save]["onnx_sha256"]
            arms.append(Export(root / name / "pilot" / save, arm_hash, official))
        control, treatment = arms
        for scale in SCALES:
            update = {name: parent.tensors[name] + scale * (treatment.tensors[name] - control.tensors[name])
                      for name in WEIGHTS}
            candidate = output / f"seed{seed}-{Path(save).stem}-scale{scale}.onnx"
            digest = parent.save(candidate, treatment, update, PROTOCOL)
            actor = Export(candidate, digest, official)
            dev = measure_bank(actor.actor, development)
            drift = {name: float(np.sqrt(np.mean((raw_actions(actor, observations) - parent_actions[name]) ** 2)))
                     for name, observations in anchors.items()}
            results[candidate.name] = {"scale": scale, "save": save, "control_sha256": control.digest,
                                       "braking_sha256": treatment.digest, "policy_sha256": digest,
                                       "development": dev, "handoff_action_rms": drift}
            print(candidate.name, dev["passes"], dev["late_planar_ticks"], flush=True)
    selected = max(results, key=lambda name: (results[name]["development"]["passes"],
                                              -results[name]["development"]["late_planar_ticks"], -results[name]["scale"]))
    info = results[selected]
    promoted = (info["development"]["passes"], -info["development"]["late_planar_ticks"]) > baseline
    if promoted:
        candidate = output / selected
        digest = info["policy_sha256"]
        actor = Export(candidate, digest, official).actor
        info["holdout"] = measure_bank(actor, holdout)
        info["reverse"] = suite(AxisRun(DEFAULT_BUNDLE, actor), "reverse", digest)
        walks, stops = reference_scores(official)
        info["prior"] = score(actor, digest, walks, stops)
        reference, run = NativePolicyRun(DEFAULT_BUNDLE, official), NativePolicyRun(DEFAULT_BUNDLE, actor)
        shifted, _ = score_suite([measure_forward_stop(run, *case) for case in SHIFTED_SCHEDULE],
                                 [measure_forward_stop(reference, *case) for case in SHIFTED_SCHEDULE], digest)
        info["shifted"] = shifted
        info["full_gates"] = full_gates(candidate, digest, actor, official,
                                       [measure_restart(reference, case) for case in SCHEDULE])
    report = {"baseline": parent_score, "selected": selected, "promoted_to_frozen": promoted, "exports": results}
    write_json(output / f"seed{seed}.json", report)
    return {"selected": selected, "promoted_to_frozen": promoted, "result": info}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parent-onnx", type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads((args.root / "training-audit.json").read_bytes())
    if audit["protocol"] != BRAKING_PROTOCOL or any(audit[key] != sha256((args.root / filename).read_bytes()).hexdigest()
                                                    for key, filename in (("reverse_bank_sha256", "reverse-bank.json"),
                                                                          ("transition_sha256", "forward-transitions.npz"))):
        raise ValueError("The probe requires the audited, frozen braking comparison.")
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(len(SEEDS)) as pool:
        jobs = {seed: pool.submit(run_pair, args.root, args.output, args.parent_onnx, audit, seed) for seed in SEEDS}
        results = {seed: job.result() for seed, job in jobs.items()}
    write_json(args.output / "decision.json", {"protocol": PROTOCOL, "parent_onnx_sha256": audit["parent_onnx_sha256"],
               "reverse_bank_sha256": audit["reverse_bank_sha256"], "runs": results})


if __name__ == "__main__":
    main()
