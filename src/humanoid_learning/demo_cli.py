"""CLI for local bundle packaging and CPU playback."""

from argparse import ArgumentParser, Namespace
from collections.abc import Callable
from contextlib import ExitStack
from csv import writer
from functools import partial
import json
from math import isclose, isfinite
from pathlib import Path
from sys import stderr

from .demo import PUSH_STEPS, DemoRun, Telemetry, Twist, command_twist, open_demo
from .demo_bundle import DEFAULT_ACCEPTANCE, build_demo_bundle
from .native_policy import (
    DECIMATION, DEFAULT_BUNDLE, MAX_STAND_SECONDS, PHYSICS_DT, POLICY_DT, REFERENCE_SECONDS, STAND_COMMAND,
)
from .official_policy import DEFAULT_POLICY


def add_demo_commands(add_parser: Callable[..., ArgumentParser]) -> ArgumentParser:
    pack = add_parser("policy-pack", help="assemble a local verified bundle from the accepted M6 actor")
    pack.add_argument("destination", type=Path)
    pack.add_argument("--acceptance", type=Path, default=DEFAULT_ACCEPTANCE, help="acceptance manifest for the source actor")
    pack.add_argument("--reference", type=Path, default=DEFAULT_BUNDLE, help="pinned nominal reference directory")
    pack.add_argument("--policy", type=Path, default=DEFAULT_POLICY, help="pinned Unitree benchmark ONNX")
    demo = add_parser("policy-demo", help="run a verified playback bundle on CPU without RunPod")
    demo.add_argument("bundle", type=Path)
    demo.add_argument("--bundle-sha256", required=True, help="expected SHA-256 of the bundle.json manifest")
    demo.add_argument("--seconds", type=int, default=20, choices=range(REFERENCE_SECONDS, MAX_STAND_SECONDS + 1),
                      metavar="SECONDS", help="2–60 simulated seconds (default: 20)")
    surface = demo.add_mutually_exclusive_group()
    surface.add_argument("--viewer", action="store_true", help="open the native keyboard viewer (mjpython on macOS)")
    surface.add_argument("--video", type=Path, metavar="MP4", help="record headless playback at 25 fps (requires ffmpeg)")
    demo.add_argument("--csv", type=Path, help="write headless per-tick telemetry to a new CSV file")
    demo.add_argument("--command-at", action="append", type=float, nargs=4, default=[],
                      metavar=("SECONDS", "FORWARD", "LEFT", "YAW"), help="queue a twist at a 20 ms tick; repeatable")
    demo.add_argument("--push-at", action="append", type=float, nargs=2, default=[],
                      metavar=("SECONDS", "HEADING_DEG"), help="30 N world-horizontal pelvis push for 0.10 s; repeatable")
    return demo


def event_step(seconds: float, duration_seconds: int) -> int:
    if not 0 <= seconds < duration_seconds:
        raise ValueError("Event time must be finite and in [0, duration).")
    tick = round(seconds / POLICY_DT)
    if tick * DECIMATION >= round(duration_seconds / PHYSICS_DT) or not isclose(
        seconds, tick * POLICY_DT, abs_tol=1e-9, rel_tol=0
    ):
        raise ValueError("Event time must land on a 20 ms policy tick before the end.")
    return tick * DECIMATION


def parse_schedule(args: Namespace) -> tuple[dict[int, Twist], dict[int, float]]:
    commands = {event_step(seconds, args.seconds): command_twist(twist) for seconds, *twist in args.command_at}
    pushes = {event_step(seconds, args.seconds): heading for seconds, heading in args.push_at}
    if len(commands) != len(args.command_at) or len(pushes) != len(args.push_at):
        raise ValueError("Only one command and one push may be scheduled per policy tick.")
    available = 0
    limit = round(args.seconds / PHYSICS_DT)
    for step, heading in sorted(pushes.items()):
        if not isfinite(heading) or step < available or step + PUSH_STEPS > limit:
            raise ValueError("Push headings must be finite; pushes cannot overlap or extend past the duration.")
        available = step + PUSH_STEPS
    return commands, pushes


def terminal_telemetry(run: DemoRun) -> Callable[[bool], None]:
    previous: tuple[object, ...] | None = None

    def emit(paused: bool) -> None:
        nonlocal previous
        state = (int(run.data.time + 1e-9), paused, run.stop_reason, run.command, run.pending_twist,
                 run.pending_push, run.last_push_n)
        if state == previous:
            return
        previous = state
        sample = run.telemetry()
        status = run.stop_reason or ("paused" if paused else "running")
        queued = ", command queued" if run.pending_twist is not None else ""
        queued += ", push queued" if run.pending_push is not None else ""
        print(f"{sample.time_s:5.2f}/{run.duration_s}s {status}{queued} | "
              f"cmd ({run.command[0]:+.2f}, {run.command[1]:+.2f}, {run.command[2]:+.2f}) | "
              f"measured ({sample.forward_measured_mps:+.2f}, {sample.left_measured_mps:+.2f}, "
              f"{sample.yaw_measured_radps:+.2f}) | height {sample.pelvis_height_m:.2f} m | "
              f"push {sample.push_force_n:.0f} N", file=stderr, flush=True)

    return emit


def launch_demo_viewer(run: DemoRun) -> None:
    from glfw import KEY_DOWN, KEY_ENTER, KEY_LEFT, KEY_RIGHT, KEY_UP

    from .viewer import launch_viewer

    commands: dict[int, Twist] = {
        KEY_UP: (0.50, 0.0, 0.0), KEY_DOWN: (-0.25, 0.0, 0.0),
        KEY_LEFT: (0.0, 0.25, 0.0), KEY_RIGHT: (0.0, -0.25, 0.0),
        ord("-"): (0.0, 0.0, 0.50), ord("="): (0.0, 0.0, -0.50), KEY_ENTER: STAND_COMMAND,
    }

    def handle_key(key: int) -> None:
        if run.finished():
            return
        if key in commands:
            run.queue_command(commands[key])
        elif key == ord("9"):
            run.queue_push()

    print("Click the 3D view: Space run/pause | 6 reset | Enter stand | "
          "arrow keys move | -/= turn left/right | 9 +X push", file=stderr, flush=True)
    launch_viewer(run, partial(run.begin, run.duration_s), run.step, finished=run.finished,
                  on_key=handle_key, on_frame=terminal_telemetry(run))


def run_demo(args: Namespace, parser: ArgumentParser) -> int:
    if args.viewer and (args.csv or args.command_at or args.push_at):
        parser.error("--csv, --command-at and --push-at are for headless playback; use the viewer keys interactively.")
    commands, pushes = parse_schedule(args)
    run, provenance = open_demo(args.bundle, args.bundle_sha256, seconds=args.seconds)
    if args.viewer:
        launch_demo_viewer(run)
        print(json.dumps({**provenance, "playback": run.report()}, indent=2, allow_nan=False))
        return 0
    if args.csv is not None and args.video is not None and args.csv.resolve() == args.video.resolve():
        raise ValueError("CSV and video destinations must be distinct.")
    with ExitStack() as stack:
        csv_output = writer(stack.enter_context(args.csv.open("x", newline=""))) if args.csv is not None else None
        if csv_output is not None:
            csv_output.writerow(Telemetry._fields)
        capture = None
        if args.video is not None:
            from .demo_video import record_video

            capture = stack.enter_context(record_video(run, args.video))
        while not run.finished():
            step = run.substep
            if step in commands:
                run.queue_command(commands[step])
            if step in pushes and not run.queue_push(pushes[step]):
                raise ValueError("Scheduled push was not available at its policy tick.")
            if capture is not None:
                capture()
            run.step()
            if csv_output is not None and (not run.substep % DECIMATION or run.finished()):
                csv_output.writerow(run.telemetry())
    report = run.report()
    print(json.dumps({**provenance, "commands": [{"time_s": step * PHYSICS_DT, "twist": commands[step]}
                                                 for step in sorted(commands)],
                      "pushes": [{"time_s": step * PHYSICS_DT, "world_heading_deg": pushes[step]}
                                 for step in sorted(pushes)],
                      "playback": report}, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


def pack_demo(args: Namespace) -> int:
    print(build_demo_bundle(args.destination, acceptance=args.acceptance, reference=args.reference, official=args.policy))
    return 0
