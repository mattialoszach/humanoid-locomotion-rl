"""Score M6 transfer exports against unchanged native gates in promotion order."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from g1_m6_axes import AxisRun, suite
from g1_m6_restart import SCHEDULE as RESTART_SCHEDULE, measure as measure_restart
from g1_m6_retention import SHIFTED_SCHEDULE, reference_scores, score
from g1_m6_reverse_bank import DENSITY_PROTOCOL, schedule
from g1_m6_score_reverse import full_gates, measure_bank, to_cases
from humanoid_learning.native_policy import DEFAULT_BUNDLE, NativePolicyRun
from humanoid_learning.official_policy import DEFAULT_POLICY, load_compatible_actor, load_official_actor
from humanoid_learning.stopping_eval import measure_forward_stop, score_suite

PROTOCOL = "m6-transfer-native-gates-v1"


def evaluate(spec: tuple[Path, str]) -> tuple[str, dict]:
    path, digest = spec
    official = load_official_actor(DEFAULT_POLICY)
    actor = load_compatible_actor(path, digest, official)
    reference = NativePolicyRun(DEFAULT_BUNDLE, official)
    run = NativePolicyRun(DEFAULT_BUNDLE, actor)
    axis_run = AxisRun(DEFAULT_BUNDLE, actor)
    walks, stops = reference_scores(official)
    previous = score(actor, digest, walks, stops)
    shifted, _ = score_suite([measure_forward_stop(run, *case) for case in SHIFTED_SCHEDULE],
                             [measure_forward_stop(reference, *case) for case in SHIFTED_SCHEDULE], digest)
    reverse = suite(axis_run, "reverse", digest)
    development = measure_bank(actor, to_cases(schedule(DENSITY_PROTOCOL)["development"]))
    result = dict(sha256=digest, prior=previous, shifted=shifted, reverse=reverse, development=development)
    if (previous["walking_passed"] and previous["walking_guard_passed"] and previous["stops"]["passed"]
            and shifted["passed"] and reverse["passed"]):
        restart_reference = [measure_restart(reference, case) for case in RESTART_SCHEDULE]
        result["guards"] = full_gates(path, digest, actor, official, restart_reference)
        if result["guards"]["passed"]:
            result["lateral"] = suite(axis_run, "lateral", digest)
            if result["lateral"]["passed"]:
                result["turn"] = suite(axis_run, "turn", digest)
    result["ready_for_cross_mode"] = result.get("turn", {}).get("passed", False)
    print(path, "walk", previous["walking_passed"], previous["walking_guard_passed"],
          "forward stops", previous["stops"]["passes"], shifted["passes"],
          "reverse", reverse["passes"], "development", development["passes"],
          {key: result[key]["passed"] for key in ("guards", "lateral", "turn") if key in result}, flush=True)
    return path.as_posix(), result


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", type=Path, action="append", default=[])
    parser.add_argument("--candidate", nargs=2, action="append", default=[], metavar=("ONNX", "SHA256"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    candidates = [(Path(path), digest) for path, digest in args.candidate]
    for path in args.manifest:
        entries = json.loads(path.read_bytes())["candidates"]
        candidates.extend((path.parent / name, entry["onnx_sha256"]) for name, entry in entries.items())
    if not candidates or args.workers <= 0:
        raise ValueError("Provide at least one candidate and a positive worker count.")
    with ProcessPoolExecutor(args.workers) as pool:
        results = dict(pool.map(evaluate, dict.fromkeys(candidates)))
    with args.output.open("x") as stream:
        json.dump(dict(protocol=PROTOCOL, candidates=results), stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
