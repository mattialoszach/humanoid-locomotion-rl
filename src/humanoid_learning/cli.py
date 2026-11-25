"""Command-line interface for the native MuJoCo preview."""

import argparse
import json
from pathlib import Path

from .baseline import run_baseline
from .model import (
    DEFAULT_ASSET_DIR,
    PREVIEW_XML,
    TRAINING_XML,
    compare_training_xml,
    describe_model,
    joint_description,
    load_model,
    motor_map,
)
from .simulation import Simulation

DEFAULT_STEPS = 500


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main(argv: list[str] | None = None) -> int:
    """Inspect the installed preview assets or run a headless/interactive simulation."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="print compiled G1 model properties as JSON")
    inspect_scope = inspect.add_mutually_exclusive_group()
    inspect_scope.add_argument("--joint", help="show only the named hinge and motor")
    inspect_scope.add_argument(
        "--compare-training-xml", action="store_true", help="compare the raw g1.xml structure"
    )

    simulate = commands.add_parser("simulate", help="step the preview scene without a balancing controller")
    run_mode = simulate.add_mutually_exclusive_group()
    run_mode.add_argument(
        "--steps", type=_positive_int, default=DEFAULT_STEPS, help=f"headless physics steps (default: {DEFAULT_STEPS})"
    )
    run_mode.add_argument(
        "--viewer", action="store_true", help="open the interactive native viewer (use mjpython on macOS)"
    )
    simulate.add_argument("--joint", help="filter telemetry and select a motor for --torque")
    simulate.add_argument("--torque", type=float, help="constant joint motor torque in N·m")
    simulate.add_argument(
        "--push", nargs=3, type=float, metavar=("FX", "FY", "FZ"), help="world-frame pelvis force in newtons"
    )
    simulate.add_argument(
        "--push-steps", type=_positive_int, help="duration of the initial push in steps (default: 1)"
    )
    baseline = commands.add_parser("baseline", help="compare passive and bounded PD preview rollouts")
    for command in (inspect, simulate, baseline):
        command.add_argument(
            "--assets", type=Path, default=DEFAULT_ASSET_DIR, help="directory containing scene_g1.xml and meshes"
        )
    args = parser.parse_args(argv)

    try:
        if args.command == "baseline":
            print(json.dumps(run_baseline(args.assets / PREVIEW_XML), indent=2, allow_nan=False))
            return 0
        model = load_model(args.assets / PREVIEW_XML)
        if args.command == "inspect":
            motors = motor_map(model)
            if args.joint is not None:
                if args.joint not in motors:
                    raise ValueError(f"Unknown actuated joint: {args.joint!r}.")
                report = joint_description(model, args.joint, motors[args.joint])
            else:
                report = describe_model(model, motors)
                if args.compare_training_xml:
                    training = load_model(args.assets / TRAINING_XML)
                    report["training_xml_comparison"] = compare_training_xml(model, training)
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0

        if args.torque is not None and args.joint is None:
            raise ValueError("--torque requires --joint.")
        if args.push_steps is not None and args.push is None:
            raise ValueError("--push-steps requires --push.")
        simulation = Simulation(model)
        if args.joint is not None and args.joint not in simulation.motors:
            raise ValueError(f"Unknown actuated joint: {args.joint!r}.")

        def reset() -> None:
            simulation.reset()
            if args.joint is not None and args.torque is not None:
                simulation.set_joint_torque(args.joint, args.torque)
            if args.push is not None:
                simulation.push_pelvis(args.push, args.push_steps or 1)

        reset()
        if args.viewer:
            from .viewer import launch_viewer

            launch_viewer(simulation, reset)
        else:
            for _ in range(args.steps):
                simulation.step()
            print(json.dumps(simulation.snapshot(args.joint), indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(1, f"humanoid: {error}\n")
    return 0
