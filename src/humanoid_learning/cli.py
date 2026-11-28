"""Native MuJoCo preview and reference-gated G1 policy playback."""

import argparse
import json
from functools import partial
from pathlib import Path

from .baseline import run_baseline
from .control import NominalJointPD
from .demo_cli import add_demo_commands, pack_demo, run_demo
from .model import (
    DEFAULT_ASSET_DIR,
    PREVIEW_XML,
    TRAINING_XML,
    compare_training_xml,
    describe_model,
    joint_description,
    load_model,
    load_pinned_preview,
    motor_map,
)
from .native_policy import (
    COMMAND,
    DEFAULT_BUNDLE,
    FORWARD_MPS_RANGE,
    MAX_WALK_SECONDS,
    REFERENCE_SECONDS,
    NativePolicyRun,
    explore_walk,
)
from .official_policy import DEFAULT_POLICY, check_official_policy, load_actor, load_official_actor
from .policy_parity import check_native_parity
from .simulation import Simulation

DEFAULT_STEPS = 500


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main(argv: list[str] | None = None) -> int:
    """Run preview diagnostics or validate, view, and compare policies."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="print compiled G1 model properties as JSON")
    inspect_scope = inspect.add_mutually_exclusive_group()
    inspect_scope.add_argument("--joint", help="show only the named hinge and motor")
    inspect_scope.add_argument(
        "--compare-training-xml", action="store_true", help="compare the raw g1.xml structure"
    )

    simulate = commands.add_parser("simulate", help="step the native preview scene")
    run_mode = simulate.add_mutually_exclusive_group()
    run_mode.add_argument(
        "--steps", type=_positive_int, default=DEFAULT_STEPS, help=f"headless physics steps (default: {DEFAULT_STEPS})"
    )
    run_mode.add_argument(
        "--viewer", action="store_true", help="open the interactive native viewer (use mjpython on macOS)"
    )
    simulate.add_argument("--joint", help="filter telemetry and select a motor for --torque")
    actuation = simulate.add_mutually_exclusive_group()
    actuation.add_argument("--torque", type=float, help="constant joint motor torque in N·m")
    actuation.add_argument("--pd", action="store_true", help="start at home and apply bounded joint PD")
    simulate.add_argument(
        "--push", nargs=3, type=float, metavar=("FX", "FY", "FZ"), help="world-frame pelvis force in newtons"
    )
    simulate.add_argument(
        "--push-steps", type=_positive_int, help="duration of the initial push in steps (default: 1)"
    )
    baseline = commands.add_parser("baseline", help="compare passive and bounded PD preview rollouts")
    policy = commands.add_parser("policy-check", help="probe the pinned official ONNX actor on CPU without physics")
    policy.add_argument("--policy", type=Path, default=DEFAULT_POLICY, help="path to the pinned policy.onnx")
    playback = commands.add_parser("policy-run", help="play the official or a verified candidate policy in native MuJoCo")
    playback.add_argument("--policy", type=Path, default=DEFAULT_POLICY, help="path to the pinned policy.onnx")
    playback.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="nominal flat-task reference bundle")
    playback.add_argument("--viewer", action="store_true", help="open the native viewer after parity passes")
    playback.add_argument(
        "--seconds", type=int, choices=range(REFERENCE_SECONDS, MAX_WALK_SECONDS + 1), default=REFERENCE_SECONDS,
        metavar="SECONDS", help="walk for 2–20 simulated seconds; beyond 2 seconds is exploratory (default: 2)",
    )
    min_speed, max_speed = FORWARD_MPS_RANGE
    playback.add_argument(
        "--forward-mps", type=float, default=COMMAND[0], metavar="MPS",
        help=f"fixed forward command between {min_speed} and {max_speed} m/s (default: {COMMAND[0]})",
    )
    evaluation = commands.add_parser("policy-eval", help="measure or compare matched nominal forward walks")
    standing = commands.add_parser("policy-stand-eval", help="score zero-command standing and push recovery")
    stopping = commands.add_parser("policy-stop-eval", help="score forward walk-to-stop transitions")
    for command in (evaluation, standing, stopping):
        command.add_argument("--policy", type=Path, default=DEFAULT_POLICY, help="path to the pinned Unitree actor")
        command.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="nominal flat-task reference bundle")
    policy_commands = {
        "policy-run": playback, "policy-eval": evaluation, "policy-stand-eval": standing, "policy-stop-eval": stopping,
    }
    for command in policy_commands.values():
        command.add_argument("--candidate", type=Path, help="compatible ONNX export for the resolved flat task")
        command.add_argument("--candidate-sha256", help="candidate ONNX checksum from the training bundle")
    for command in (inspect, simulate, baseline):
        command.add_argument(
            "--assets", type=Path, default=DEFAULT_ASSET_DIR, help="directory containing scene_g1.xml and meshes"
        )
    demo = add_demo_commands(commands.add_parser)
    args = parser.parse_args(argv)
    if args.command in policy_commands and (args.candidate is None) != (args.candidate_sha256 is None):
        policy_commands[args.command].error("--candidate and --candidate-sha256 must be supplied together")
    if args.command == "policy-run" and not min_speed <= args.forward_mps <= max_speed:
        playback.error(f"--forward-mps must be between {min_speed} and {max_speed} m/s")

    try:
        if args.command == "policy-pack":
            return pack_demo(args)
        if args.command == "policy-demo":
            return run_demo(args, demo)
        if args.command == "policy-check":
            print(json.dumps(check_official_policy(args.policy), indent=2, allow_nan=False))
            return 0
        if args.command == "policy-eval":
            from .policy_eval import evaluate_policies

            candidate = (args.candidate, args.candidate_sha256) if args.candidate is not None else None
            report, passed = evaluate_policies(args.bundle, args.policy, candidate)
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0 if passed else 1
        if args.command == "policy-stand-eval":
            from .standing_eval import evaluate_standing

            candidate = (args.candidate, args.candidate_sha256) if args.candidate is not None else None
            report, passed = evaluate_standing(args.bundle, args.policy, candidate)
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0 if passed else 1
        if args.command == "policy-stop-eval":
            from .stopping_eval import evaluate_stopping

            candidate = (args.candidate, args.candidate_sha256) if args.candidate is not None else None
            report, passed = evaluate_stopping(args.bundle, args.policy, candidate)
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0 if passed else 1
        if args.command == "policy-run":
            run = NativePolicyRun(args.bundle, load_official_actor(args.policy))
            report = check_native_parity(run, args.bundle)
            if args.candidate is not None:
                run.actor = load_actor(args.candidate, expected_sha256=args.candidate_sha256)
                report["candidate_policy_sha256"] = args.candidate_sha256
            custom_walk = args.candidate is not None or args.forward_mps != COMMAND[0]
            if custom_walk:
                report["playback_forward_mps"] = args.forward_mps
            if not args.viewer and (custom_walk or args.seconds > REFERENCE_SECONDS):
                report["exploratory_rollout"] = explore_walk(run, args.seconds, forward_mps=args.forward_mps)
            print(json.dumps(report, indent=2, allow_nan=False), flush=True)
            if args.viewer:
                from .viewer import launch_viewer

                reset = partial(run.reset, seconds=args.seconds, forward_mps=args.forward_mps)
                reset()
                launch_viewer(run, reset, run.step, finished=run.finished)
            return 0
        scene_path = args.assets / PREVIEW_XML
        if args.command == "baseline":
            print(json.dumps(run_baseline(scene_path), indent=2, allow_nan=False))
            return 0
        use_pd = args.command == "simulate" and args.pd
        model = load_pinned_preview(scene_path) if use_pd else load_model(scene_path)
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
        controller = NominalJointPD(simulation) if use_pd else None
        if args.joint is not None and args.joint not in simulation.motors:
            raise ValueError(f"Unknown actuated joint: {args.joint!r}.")

        def reset() -> None:
            if controller is None:
                simulation.reset()
            else:
                controller.reset_home()
            if args.joint is not None and args.torque is not None:
                simulation.set_joint_torque(args.joint, args.torque)
            if args.push is not None:
                simulation.push_pelvis(args.push, args.push_steps or 1)

        def step() -> None:
            if controller is not None:
                controller.apply()
            simulation.step()

        reset()
        if args.viewer:
            from .viewer import launch_viewer

            launch_viewer(simulation, reset, step)
        else:
            for _ in range(args.steps):
                step()
            print(json.dumps(simulation.snapshot(args.joint), indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(1, f"humanoid: {error}\n")
    return 0
