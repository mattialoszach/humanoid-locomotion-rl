"""Score the reverse-practice pair without weakening any previous native gate."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from onnxruntime import InferenceSession

from g1_m6_axes import TRIAL_SECONDS, AxisCase, AxisRun, measure, suite
from g1_m6_restart import SCHEDULE as RESTART_SCHEDULE, measure as measure_restart, report as restart_report
from g1_m6_retention import SHIFTED_SCHEDULE, reference_scores, score
from g1_m6_reverse_bank import BRAKING_PROTOCOL, DENSITY_PROTOCOL, LOW_ENTRY_PROTOCOL, PROTOCOL, schedule
from g1_m6_score_stop_response import write_json
from g1_m6_zero_twist import guard
from humanoid_learning.native_policy import DEFAULT_BUNDLE, NativePolicyRun
from humanoid_learning.official_policy import DEFAULT_POLICY, POLICY_SHA256, load_compatible_actor, load_official_actor
from humanoid_learning.policy_parity import check_native_parity
from humanoid_learning.standing_eval import evaluate_standing
from humanoid_learning.stopping_eval import measure_forward_stop, score_suite


class ReverseBankRun(AxisRun):
    def __init__(self, actor: InferenceSession, cases: tuple[AxisCase, ...]) -> None:
        self.cases = frozenset(cases)
        super().__init__(DEFAULT_BUNDLE, actor)

    def reset_axis(self, case: AxisCase) -> None:
        if case not in self.cases:
            raise ValueError("Run only the frozen reverse bank cases.")
        self._reset(TRIAL_SECONDS, case.command)


def measure_bank(actor: InferenceSession, cases: tuple[AxisCase, ...]) -> dict:
    run = ReverseBankRun(actor, cases)
    trials = [measure(run, case) for case in cases]
    return {"passes": sum(trial["passed"] for trial in trials),
            "late_planar_ticks": sum(trial["late_planar_ticks"] for trial in trials), "trials": trials}


def to_cases(bank: list[dict]) -> tuple[AxisCase, ...]:
    return tuple(AxisCase("reverse", row["value"], row["switch_tick"]) for row in bank)


def rank(name: str, result: dict) -> tuple[int, int, int]:
    iteration = int(Path(name).stem.removeprefix("model_"))
    return result["development"]["passes"], -result["development"]["late_planar_ticks"], -iteration


def full_gates(
    path: Path, digest: str, actor: InferenceSession, official: InferenceSession, restart_reference: list,
) -> dict:
    run = NativePolicyRun(DEFAULT_BUNDLE, actor)
    standing, passed = evaluate_standing(DEFAULT_BUNDLE, DEFAULT_POLICY, (path, digest))
    extra = guard(official, run, digest)
    restarted = restart_report([measure_restart(run, case) for case in RESTART_SCHEDULE], restart_reference, digest)
    return {"standing": standing, "extra": extra, "restart": restarted, "passed": passed and extra["passed"] and restarted["passed"]}


def score_run(directory: Path, output: Path, name: str, saves: dict, development: tuple, holdout: tuple) -> dict:
    official = load_official_actor(DEFAULT_POLICY)
    reference = NativePolicyRun(DEFAULT_BUNDLE, official)
    walks, stops = reference_scores(official)
    shifted_reference = [measure_forward_stop(reference, *case) for case in SHIFTED_SCHEDULE]
    results = {}
    qualified = set()
    for name_onnx, record in saves.items():
        digest = record["onnx_sha256"]
        actor = load_compatible_actor(directory / name_onnx, digest, official)
        result = score(actor, digest, walks, stops)
        run = NativePolicyRun(DEFAULT_BUNDLE, actor)
        result["shifted"], _ = score_suite([measure_forward_stop(run, *case) for case in SHIFTED_SCHEDULE], shifted_reference, digest)
        result["reverse"] = suite(AxisRun(DEFAULT_BUNDLE, actor), "reverse", digest)
        result["development"] = measure_bank(actor, development)
        result["practice_eligible"] = all(count > 0 for count in record["coverage"]["practice_completed_2s"])
        if (result["walking_passed"] and result["walking_guard_passed"]
                and result["stops"]["passed"] and result["shifted"]["passed"] and result["reverse"]["passed"]):
            qualified.add(name_onnx)
        results[name_onnx] = result
        print(name, name_onnx, result["reverse"]["passes"], result["stops"]["passes"], result["shifted"]["passes"],
              result["development"]["passes"], result["practice_eligible"], flush=True)
    selected = max((save for save, result in results.items() if result["practice_eligible"]),
                   key=lambda save: rank(save, results[save]), default=None)
    restart_reference = [measure_restart(reference, case) for case in RESTART_SCHEDULE]
    passed = []
    for save in sorted(qualified | ({selected} if selected else set())):
        path = directory / save
        digest = saves[save]["onnx_sha256"]
        actor = load_compatible_actor(path, digest, official)
        gates = full_gates(path, digest, actor, official, restart_reference)
        write_json(output / f"{name}-{path.stem}-guards.json", gates)
        result = results[save]
        result["extended_gates_passed"] = gates["passed"]
        result["restart_passes"] = gates["restart"]["passes"]
        result["holdout"] = measure_bank(actor, holdout)
        if save in qualified and gates["passed"]:
            passed.append(save)
    write_json(output / f"{name}.json", results)
    return {"selected": selected, "passed": passed,
            "final": next(reversed(results)), "selection": results[selected] if selected else None}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parent-onnx", type=Path, required=True)
    args = parser.parse_args()
    bank_bytes = (args.root / "reverse-bank.json").read_bytes()
    bank = json.loads(bank_bytes)
    audit = json.loads((args.root / "training-audit.json").read_bytes())
    protocol = audit["protocol"]
    arms = {PROTOCOL: ("control", "reverse"), BRAKING_PROTOCOL: ("control", "braking"),
            DENSITY_PROTOCOL: ("density-control", "dense"), LOW_ENTRY_PROTOCOL: ("dense", "low-entry")}
    if (protocol not in arms or bank != schedule(protocol)
            or audit["reverse_bank_sha256"] != sha256(bank_bytes).hexdigest()
            or set(audit["runs"]) != {f"{arm}-seed{seed}" for arm in arms[protocol] for seed in (42, 43)}):
        raise ValueError("Unexpected frozen reverse bank or audit.")
    development, holdout = to_cases(bank["development"]), to_cases(bank["holdout"])
    official = load_official_actor(DEFAULT_POLICY)
    official_run = AxisRun(DEFAULT_BUNDLE, official)
    parity = check_native_parity(official_run, DEFAULT_BUNDLE)
    digest = audit["parent_onnx_sha256"]
    parent = load_compatible_actor(args.parent_onnx, digest, official)
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(4) as pool:
        jobs = {name: pool.submit(score_run, args.root / name / "pilot", args.output, name, run["saves"], development, holdout)
                for name, run in audit["runs"].items()}
        official_report = {"reverse": suite(official_run, "reverse", POLICY_SHA256), "holdout": measure_bank(official, holdout)}
        parent_report = {"reverse": suite(AxisRun(DEFAULT_BUNDLE, parent), "reverse", digest),
                         "development": measure_bank(parent, development), "holdout": measure_bank(parent, holdout)}
        results = {name: job.result() for name, job in jobs.items()}
    passing = [f"{name}/{save}" for name, run in results.items() for save in run["passed"]]
    write_json(args.output / "decision.json", {"protocol": protocol, "reverse_bank_sha256": audit["reverse_bank_sha256"],
               "passing": passing, "official_parity": parity, "parent": parent_report, "official": official_report, "runs": results})
    print(f"Exports passing reverse and all prior gates: {passing}", flush=True)


if __name__ == "__main__":
    main()
