"""Freeze off-grid reverse development and holdout cases before fitting."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from typing import TypedDict

import numpy as np

from g1_m6_axes import SWITCH_TICKS

PROTOCOL = "m6-reverse-practice-v1"
SEED = 628830
BRAKING_PROTOCOL = "m6-reverse-braking-v1"
BRAKING_SEED = 629431
DENSITY_PROTOCOL = "m6-reverse-density-v1"
DENSITY_SEED = 632331
LOW_ENTRY_PROTOCOL = "m6-reverse-low-entry-v1"
LOW_ENTRY_SEED = 632337
SEEDS = {PROTOCOL: SEED, BRAKING_PROTOCOL: BRAKING_SEED, DENSITY_PROTOCOL: DENSITY_SEED,
         LOW_ENTRY_PROTOCOL: LOW_ENTRY_SEED}
SPEED_BANDS = ((0.21, 0.245), (0.245, 0.275), (0.275, 0.32))


class Case(TypedDict):
    value: float
    switch_tick: int
    phase_bin: int
    speed_band: int


class ReverseBank(TypedDict):
    protocol: str
    seed: int
    development: list[Case]
    holdout: list[Case]


def schedule(protocol: str = PROTOCOL) -> ReverseBank:
    if protocol not in SEEDS:
        raise ValueError("Unrecognized reverse bank protocol.")
    seed = SEEDS[protocol]
    used = set(SWITCH_TICKS)
    if protocol == BRAKING_PROTOCOL:
        previous = schedule()
        used.update(row["switch_tick"] for row in (*previous["development"], *previous["holdout"]))
    rng = np.random.default_rng(seed)
    development: list[Case] = []
    holdout: list[Case] = []
    window = range(500, 580) if protocol in (DENSITY_PROTOCOL, LOW_ENTRY_PROTOCOL) else range(505, 571)
    for phase in range(3):
        pool = [tick for tick in window if tick not in used and (tick % 30) // 10 == phase]
        ticks = rng.choice(pool, size=9, replace=False).reshape(3, 3)
        for band, (lower, upper) in enumerate(SPEED_BANDS):
            for index, (speed, tick) in enumerate(zip(rng.uniform(lower, upper, 3), ticks[band], strict=True)):
                destination = holdout if index else development
                destination.append({"value": -float(speed), "switch_tick": int(tick), "phase_bin": phase, "speed_band": band})
    return {"protocol": protocol, "seed": seed, "development": development, "holdout": holdout}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--braking", action="store_const", dest="protocol", const=BRAKING_PROTOCOL)
    variant.add_argument("--density", action="store_const", dest="protocol", const=DENSITY_PROTOCOL)
    variant.add_argument("--low-entry", action="store_const", dest="protocol", const=LOW_ENTRY_PROTOCOL)
    parser.set_defaults(protocol=PROTOCOL)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(schedule(args.protocol), indent=2, allow_nan=False) + "\n").encode()
    with args.output.open("xb") as stream:
        stream.write(payload)
    print(f"Frozen reverse bank SHA-256: {sha256(payload).hexdigest()}")


if __name__ == "__main__":
    main()
