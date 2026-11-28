"""Freeze the off-grid validation schedule before fitting M6 stop response."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from typing import TypedDict

import numpy as np

VALIDATION_SEED = 632027
WIDE_VALIDATION_SEED = 632192
COHORT_VALIDATION_SEED = 632090
COHORT_VALIDATION_PROTOCOL = "m6-stop-cohort-validation-v1"
CAPACITY_VALIDATION_SEED = 632091
CAPACITY_VALIDATION_PROTOCOL = "m6-stop-capacity-validation-v1"
SPEED_BANDS = ((0.20, 0.40), (0.40, 0.60), (0.60, 0.80))
EXCLUDED_TICKS = (217, 230, 235, 236, 240, 245, 250, 254, 255)
SEEDS = (42, 43)
ARMS = ("stop-response-control", "stop-response-penalty")
COHORT_ARMS = ("stop-cohort-control", "stop-cohort-penalty")
CAPACITY_ARMS = ("stop-cohort-control", "stop-cohort-penultimate")


class ValidationCase(TypedDict):
    forward_mps: float
    switch_tick: int
    phase_bin: int
    speed_band: int


class ValidationBank(TypedDict):
    protocol: str
    seed: int
    cases: list[ValidationCase]


def validation_bank(*, wide: bool = False, cohort: bool = False, capacity: bool = False) -> ValidationBank:
    if sum((wide, cohort, capacity)) > 1:
        raise ValueError("Choose one validation protocol.")
    seed = (CAPACITY_VALIDATION_SEED if capacity else COHORT_VALIDATION_SEED if cohort
            else WIDE_VALIDATION_SEED if wide else VALIDATION_SEED)
    excluded = set(EXCLUDED_TICKS)
    if wide or cohort or capacity:
        excluded.update(case["switch_tick"] for case in validation_bank()["cases"])
    if cohort or capacity:
        excluded.update(case["switch_tick"] for case in validation_bank(wide=True)["cases"])
    if capacity:
        excluded.update(case["switch_tick"] for case in validation_bank(cohort=True)["cases"])
    rng = np.random.default_rng(seed)
    cases: list[ValidationCase] = []
    for phase in range(3):
        eligible = [tick for tick in range(160, 341) if tick not in excluded and tick % 30 // 10 == phase]
        ticks = rng.choice(eligible, 9, replace=False).reshape(3, 3)
        for band, (lo, hi) in enumerate(SPEED_BANDS):
            cases.extend({"forward_mps": float(speed), "switch_tick": int(tick), "phase_bin": phase, "speed_band": band}
                         for speed, tick in zip(rng.uniform(lo, hi, 3), ticks[band], strict=True))
    protocol = (CAPACITY_VALIDATION_PROTOCOL if capacity else COHORT_VALIDATION_PROTOCOL if cohort
                else "m6-stop-response-validation-wide-v1" if wide
                else "m6-stop-response-validation-v1")
    return {"protocol": protocol, "seed": seed, "cases": cases}


def wide_coverage(report: dict) -> bool:
    two, four = report["completed_2s"], report["completed_4s"]
    return (len(two) == len(four) == 9 and all(count > 0 for count in two)
            and all(count > 0 for count in four[:3]))


def cohort_coverage(report: dict, *, final: bool = False) -> bool:
    completed = report["cohort_completed_2s"]
    return (wide_coverage({"completed_2s": completed, "completed_4s": report["cohort_completed_4s"]}) if final
            else len(completed) == 9 and all(count > 0 for count in completed))


def decision(results: dict, warm_passes: int, *, coverage_passed: bool = True, arms: tuple[str, str] = ARMS) -> dict:
    advances: list[int | None] = []
    qualifying = []
    for seed in SEEDS:
        control, treatment = (results[f"{arm}-seed{seed}"] for arm in arms)
        if control["validation"] is None or treatment["validation"] is None:
            advances.append(None)
            qualifying.append(False)
            continue
        gains = treatment["validation"]["passes"] - max(control["validation"]["passes"], warm_passes)
        advances.append(gains)
        qualifying.append(treatment["all_walk_stand_push_gates"]
                          and min(treatment["nominal_passes"], treatment["shifted_passes"]) >= 8)
    passed = [f"{name}/model_{iteration}" for name, result in results.items()
              for iteration in result["passing_forward_iterations"]]
    return {"cpu_forward_passes": passed, "validation_gain_vs_both_by_seed": dict(zip(SEEDS, advances, strict=True)),
            "cpu_evidence_supports_gpu": bool(not passed and coverage_passed and all(qualifying)
                                             and all(gain is not None and gain >= 0 for gain in advances)
                                             and any(gain is not None and gain >= 3 for gain in advances))}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    protocol = parser.add_mutually_exclusive_group()
    protocol.add_argument("--wide", action="store_true")
    protocol.add_argument("--cohort", action="store_true")
    protocol.add_argument("--capacity", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    bank = validation_bank(wide=args.wide, cohort=args.cohort, capacity=args.capacity)
    payload = (json.dumps(bank, indent=2, allow_nan=False) + "\n").encode()
    with args.output.open("xb") as stream:
        stream.write(payload)
    print(f"Validation schedule SHA-256: {sha256(payload).hexdigest()}")


if __name__ == "__main__":
    main()
