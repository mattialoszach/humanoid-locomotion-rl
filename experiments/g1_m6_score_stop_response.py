"""Score the two-seed CPU stop-response pair and apply the recorded GPU decision rule."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from g1_m6_retention import Export, reference_scores, score
from g1_m6_stop_crossover import CrossoverRun, OFF_GRID, SHIFTED_SCHEDULE, SUITES, timing
from g1_m6_stop_validation import (
    ARMS, CAPACITY_ARMS, COHORT_ARMS, EXCLUDED_TICKS, SEEDS, cohort_coverage, decision, validation_bank, wide_coverage,
)
from g1_m6_zero_twist import guard
from humanoid_learning.native_policy import DEFAULT_BUNDLE, POLICY_DT, NativePolicyRun
from humanoid_learning.official_policy import DEFAULT_POLICY, load_official_actor
from humanoid_learning.standing_eval import evaluate_standing
from humanoid_learning.stopping_eval import measure_forward_stop, score_suite

SAVES = tuple(range(6280, 6316, 4)) + (6315,)


def write_json(path: Path, report: dict) -> None:
    with path.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


def stop_report(run: CrossoverRun, schedule: tuple, references: list, digest: str) -> dict:
    trials, traces = [], []
    for case in schedule:
        trials.append(measure_forward_stop(run, *case))
        traces.append({"planar": timing(run.planar_violations_s), "yaw": timing(run.yaw_violations_s)})
    report, _ = score_suite(trials, references, digest)
    report.pop("passed")
    report["trials"] = [{**trial, **trace} for trial, trace in zip(report["trials"], traces, strict=True)]
    report["late_planar_ticks"] = sum(trace["planar"]["ticks_after_deadline"] for trace in traces)
    return report


def rank(entry: tuple[int, dict]) -> tuple[int, int, int]:
    iteration, result = entry
    return result["development"]["passes"], -result["development"]["late_planar_ticks"], -iteration


def score_run(root: Path, output: Path, name: str, validation: tuple, verified: dict, *, cohort: bool) -> dict:
    official = load_official_actor(DEFAULT_POLICY)
    reference = NativePolicyRun(DEFAULT_BUNDLE, official)
    walks, nominal = reference_scores(official)
    shifted = [measure_forward_stop(reference, *case) for case in SHIFTED_SCHEDULE]
    dev = [measure_forward_stop(reference, *case) for case in OFF_GRID]
    holdout = [measure_forward_stop(reference, *case) for case in validation]
    directory = root / name / "pilot"
    scores = {}
    for iteration in SAVES:
        path = directory / f"model_{iteration}.onnx"
        digest = verified[path.name]["onnx_sha256"]
        actor = Export(path, digest, official).actor
        result = score(actor, digest, walks, nominal)
        run = CrossoverRun(actor, actor)
        result["shifted"] = stop_report(run, SHIFTED_SCHEDULE, shifted, digest)
        result["development"] = stop_report(run, OFF_GRID, dev, digest)
        scores[iteration] = result
        print(name, path.name, result["stops"]["passes"], result["shifted"]["passes"],
              result["development"]["passes"], result["development"]["late_planar_ticks"], flush=True)

    eligible = {iteration for iteration in scores if not cohort
                or cohort_coverage(verified[f"model_{iteration}.onnx"]["coverage"])}
    selected = max(eligible, key=lambda iteration: rank((iteration, scores[iteration])), default=None)
    forward_candidates = {iteration for iteration, result in scores.items()
                          if result["stops"]["passes"] == result["shifted"]["passes"] == 9
                          and result["walking_passed"] and result["walking_guard_passed"]}
    for iteration in sorted(forward_candidates | ({selected} if selected is not None else set())):
        result = scores[iteration]
        path = directory / f"model_{iteration}.onnx"
        digest = result["stops"]["policy_sha256"]
        actor = Export(path, digest, official).actor
        standing, standing_passed = evaluate_standing(DEFAULT_BUNDLE, DEFAULT_POLICY, (path, digest))
        extra = guard(official, NativePolicyRun(DEFAULT_BUNDLE, actor), digest)
        scored_shifted = result["shifted"]
        if extra["shifted_stops_candidate"]["passes"] != scored_shifted["passes"]:
            raise ValueError("Shifted scores changed when evaluating the guards.")
        result["all_walk_stand_push_gates"] = (result["walking_passed"] and standing_passed
                                             and extra["walking_standing_passed"])
        result["forward_gate_passed"] = iteration in forward_candidates and result["all_walk_stand_push_gates"]
        write_json(output / f"{name}-model_{iteration}-guards.json", {"standing": standing, "guard": extra})
        if iteration == selected:
            result["validation"] = stop_report(CrossoverRun(actor, actor), validation, holdout, digest)

    write_json(output / f"{name}.json", {f"model_{it}.onnx": result for it, result in scores.items()})
    pick = scores[selected] if selected is not None else None
    report = {"selected_iteration": selected, "development_passes": pick["development"]["passes"] if pick else None,
              "nominal_passes": pick["stops"]["passes"] if pick else None,
              "shifted_passes": pick["shifted"]["passes"] if pick else None,
              "all_walk_stand_push_gates": pick["all_walk_stand_push_gates"] if pick else False,
              "validation": pick["validation"] if pick else None,
              "passing_forward_iterations": [it for it, result in scores.items() if result.get("forward_gate_passed")]}
    if cohort:
        report["coverage_eligible_iterations"] = sorted(eligible)
    return report


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--warm", nargs=2, metavar=("ONNX", "SHA256"), required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    protocol = parser.add_mutually_exclusive_group()
    protocol.add_argument("--wide", action="store_true")
    protocol.add_argument("--cohort", action="store_true")
    protocol.add_argument("--capacity", action="store_true")
    args = parser.parse_args()
    frozen = args.root / "validation.json"
    bank = json.loads(frozen.read_bytes())
    excluded = {round(switch / POLICY_DT) for suite in SUITES.values() for _, switch in suite}
    if bank != validation_bank(wide=args.wide, cohort=args.cohort, capacity=args.capacity) or excluded != set(EXCLUDED_TICKS):
        raise ValueError("Invalid frozen stop-response validation schedule.")
    validation = tuple((case["forward_mps"], case["switch_tick"] * POLICY_DT) for case in bank["cases"])
    audit = json.loads((args.root / "training-audit.json").read_bytes())
    warm_path, warm_digest = args.warm
    cohort = args.cohort or args.capacity
    arms = CAPACITY_ARMS if args.capacity else COHORT_ARMS if cohort else ARMS
    worlds = 90 if cohort else 192 if args.wide else 32
    if (audit["validation_sha256"] != sha256(frozen.read_bytes()).hexdigest()
            or audit["warm_sha256"] != warm_digest
            or audit.get("worlds", 32) != worlds
            or audit.get("cohort_protocol") != ("phase-grid-v1" if cohort else None)
            or set(audit["runs"]) != {f"{arm}-seed{seed}" for seed in SEEDS for arm in arms}):
        raise ValueError("The audited runs, validation schedule or warm start do not match.")
    args.output.mkdir(parents=True, exist_ok=False)
    official = load_official_actor(DEFAULT_POLICY)
    run = NativePolicyRun(DEFAULT_BUNDLE, official)
    reference = [measure_forward_stop(run, *case) for case in validation]
    warm = Export(Path(warm_path), warm_digest, official).actor
    warm_scores = stop_report(CrossoverRun(warm, warm), validation, reference, warm_digest)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {name: pool.submit(score_run, args.root, args.output, name, validation, record["saves"], cohort=cohort)
                for name, record in audit["runs"].items()}
        results = {name: job.result() for name, job in jobs.items()}
    report = {"protocol": "m6-stop-response-cpu-v1", "validation_sha256": sha256(frozen.read_bytes()).hexdigest(),
              "warm": warm_scores, "selected": results}
    coverage_passed = True
    if args.wide or cohort:
        final = f"model_{SAVES[-1]}.onnx"
        coverage = {name: record["saves"][final]["coverage"] for name, record in audit["runs"].items()}
        probes = {str(seed): audit["probes"][str(seed)]["coverage"] for seed in SEEDS}
        coverage_passed = (all(cohort_coverage(value, final=True) for value in coverage.values()) if cohort
                           else all(map(wide_coverage, (*probes.values(), *coverage.values()))))
        report.update(protocol=("m6-stop-capacity-cpu-v1" if args.capacity else "m6-stop-cohort-cpu-v1" if cohort
                                else "m6-stop-response-cpu-wide-v1"),
                      probe_coverage=probes, final_coverage=coverage,
                      coverage_passed=coverage_passed)
    gate = decision(results, warm_scores["passes"], coverage_passed=coverage_passed, arms=arms)
    write_json(args.output / "decision.json", {**report, **gate})
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
