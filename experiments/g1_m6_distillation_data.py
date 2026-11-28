"""Collect independent native command/recovery traces for CPU actor transfer."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from g1_m6_axes import signed_speed
from g1_m6_cross_mode import CrossModeRun, Episode, Mode
from g1_m6_zero_twist import GUARD_SWITCH_S
from humanoid_learning.native_policy import DECIMATION, DEFAULT_BUNDLE, POLICY_DT
from humanoid_learning.official_policy import DEFAULT_POLICY, POLICY_SHA256, load_official_actor
from humanoid_learning.standing_eval import FALL_HEIGHT_M, QUIET_SAMPLES, MotionSample, quiet_onset_steps, quiet_window, sample_motion
from humanoid_learning.stopping_eval import SWITCH_TIMES_S

if TYPE_CHECKING:
    from onnxruntime import InferenceSession

PROTOCOL = "m6-unified-distillation-data-v1"
MODES: tuple[Mode, ...] = ("forward", "reverse", "lateral", "turn", "stand")
DURATION_S = 20


@dataclass(frozen=True)
class Case:
    episode: Episode
    restart_tick: int | None = None
    restart_mps: float | None = None


@dataclass(frozen=True)
class Collection:
    mode: Mode
    behavior: tuple[Path, str]
    teacher: tuple[Path, str]
    seed: int
    count: int
    successful_only: bool
    long_forward: bool
    intermediate_forward: bool
    handoff: tuple[Path, str, int] | None
    brake: tuple[Path, str] | None
    segment: str
    sign: int | None
    exact: bool


def schedule(mode: Mode, seed: int, count: int, *, long_forward: bool = False, intermediate_forward: bool = False,
             exact: bool = False) -> tuple[Case, ...]:
    if count <= 0 or count > 60 or count % 6:
        raise ValueError("Use a positive multiple of six cases per mode, at most 60.")
    rng = np.random.default_rng(np.random.SeedSequence([seed, MODES.index(mode)]))
    values = np.empty(count)
    if mode == "forward":
        anchors = (0.375, 0.625, 0.345, 0.59, 0.405, 0.66) if intermediate_forward else (0.25, 0.50, 0.75, 0.30, 0.45, 0.70)
        values[:] = np.resize(anchors, count)
        if intermediate_forward:
            varied = np.arange(count) % len(anchors) >= 2
            values[varied] += rng.uniform(-0.018, 0.018, size=varied.sum())
        else:
            values[6::2] += rng.uniform(-0.035, 0.035, size=len(values[6::2]))
        if long_forward:
            values[:] = rng.uniform(0.46, 0.54, size=count)
            values[::2] = 0.50
    elif mode == "reverse":
        values[:] = -0.25 if exact else -rng.uniform(0.21, 0.32, size=count)
    elif mode == "lateral":
        values[:] = 0.25 if exact else rng.uniform(0.22, 0.28, size=count)
        values[::2] *= -1
        values[:2] = (-0.25, 0.25)
    elif mode == "turn":
        values[:] = 0.50 if exact else rng.uniform(0.44, 0.56, size=count)
        values[::2] *= -1
        values[:2] = (-0.5, 0.5)
    elif mode == "stand":
        values[:] = 0
    else:
        raise ValueError(f"Unsupported mode {mode}.")
    if mode == "forward" and not long_forward:
        excluded = {round(switch / POLICY_DT) for switch in (*SWITCH_TIMES_S, *GUARD_SWITCH_S)}
        ticks = list(rng.choice([tick for tick in range(185, 290) if tick not in excluded], count, replace=False))
    else:
        ticks = list(rng.choice(np.arange(750, 815), count, replace=False))
    headings = rng.uniform(-np.pi, np.pi, size=count)
    cases = []
    for index, (heading, tick, value) in enumerate(zip(headings, ticks, values, strict=True)):
        command = {"forward": (value, 0, 0), "reverse": (value, 0, 0), "lateral": (0, value, 0),
                   "turn": (0, 0, value), "stand": (0, 0, 0)}[mode]
        episode = Episode(mode, float(heading), int(tick) if mode != "stand" else None, tuple(map(float, command)))
        restart = int(tick + rng.integers(220, 268)) if mode == "forward" and not long_forward and index % 3 != 0 else None
        cases.append(Case(episode, restart, float(values[(index + 7) % count]) if restart else None))
    return tuple(cases)


class Trace(CrossModeRun):
    def __init__(self, actor: InferenceSession) -> None:
        self.observations: list[NDArray[np.float32]] = []
        self.actions: list[NDArray[np.float32]] = []
        super().__init__(DEFAULT_BUNDLE, actor)

    def observation(self, policy_step: int, previous_action: NDArray[np.float32]) -> NDArray[np.float32]:
        observation = super().observation(policy_step, previous_action)
        self.observations.append(observation[0].copy())
        return observation

    def step(self) -> None:
        super().step()
        if self.substep % DECIMATION == 1:
            self.actions.append(self.previous_action.copy())


def rollout(run: Trace, case: Case, handoff: tuple[InferenceSession, int] | None = None,
            brake: InferenceSession | None = None) -> dict:
    run.observations.clear()
    run.actions.clear()
    run.reset_episode(case.episode)
    rotation = np.empty(9)
    post: list[MotionSample] = []
    squared_error: list[float] = []
    switch, restart = case.episode.switch_tick, case.restart_tick
    mode = case.episode.mode
    height = float(run.data.qpos[2])
    source = run.actor
    switch_step = switch * DECIMATION if switch is not None else None
    while not run.finished() and height >= FALL_HEIGHT_M:
        if switch_step is not None and run.substep == switch_step:
            run.stop_walking()
            if brake is not None:
                run.actor = brake
        if switch is not None and handoff is not None and run.substep == (switch + handoff[1]) * DECIMATION:
            run.actor = handoff[0]
        if restart is not None and run.substep == restart * DECIMATION:
            if case.restart_mps is None:
                raise ValueError("Missing speed for a restart.")
            run.restart_walking(case.restart_mps)
        run.step()
        height = min(height, float(run.data.qpos[2]))
        if run.substep % DECIMATION:
            continue
        tick = run.substep // DECIMATION
        if switch is None or (tick > switch and (restart is None or tick <= restart)):
            post.append(sample_motion(run, rotation))
        elif mode != "stand" and max(150, (switch or 0) - 500) < tick <= (switch or 0):
            reference = next(value for value in case.episode.command if value != 0)
            squared_error.append((signed_speed(run, mode, rotation) - reference) ** 2)
    run.actor = source
    completed = run.stop_reason == "duration_reached" and height >= FALL_HEIGHT_M
    if len(run.observations) != len(run.actions):
        raise ValueError("Observation and action traces have different lengths.")
    onset = quiet_onset_steps(post, after_step=(switch or 0) * DECIMATION)
    delay = onset * POLICY_DT / DECIMATION if onset is not None else None
    error = float(np.sqrt(np.mean(squared_error))) if squared_error else None
    quiet = quiet_window(post[-QUIET_SAMPLES:])
    passed = completed and quiet and delay is not None and delay <= (2.0 if switch is not None else 4.0)
    if mode != "stand":
        passed = passed and error is not None and error <= (0.20 if mode == "turn" else 0.15)
    return {"case": asdict(case), "completed": completed, "passed": passed, "quiet_onset_s": delay, "rmse": error,
            "quiet_final": quiet, "ticks": len(run.observations)}


def groups(case: Case, count: int) -> dict[str, slice]:
    mode = case.episode.mode
    switch = case.episode.switch_tick
    restart = case.restart_tick
    if switch is None:
        return {"stand_entry": slice(0, 200), "stand_quiet": slice(200, count, 4)}
    spans = {f"{mode}_entry": slice(0, 100), f"{mode}_moving": slice(100, switch, 3),
             f"{mode}_stopping": slice(switch, min(switch + 115, count)),
             f"{mode}_settling": slice(switch + 115, min(switch + 200, count), 2)}
    if restart is not None:
        spans["forward_restart"] = slice(restart, min(restart + 175, count))
    return spans


def collect(task: Collection) -> tuple[dict, dict]:
    from g1_m6_retention import Export

    path, digest = task.behavior
    teacher_path, teacher_digest = task.teacher
    official = load_official_actor(DEFAULT_POLICY)
    behavior = Export(path, digest, official, allow_expanded=True)
    teacher = behavior if digest == teacher_digest else Export(teacher_path, teacher_digest, official, allow_expanded=True)
    handoff = None
    if task.handoff is not None:
        handoff_path, handoff_digest, handoff_tick = task.handoff
        handoff = Export(handoff_path, handoff_digest, official, allow_expanded=True).actor, handoff_tick
    brake = Export(*task.brake, official, allow_expanded=True).actor if task.brake else None
    run = Trace(behavior.actor)
    rows: defaultdict[str, list[NDArray[np.float32]]] = defaultdict(list)
    records = []
    for case in schedule(task.mode, task.seed, task.count, long_forward=task.long_forward,
                         intermediate_forward=task.intermediate_forward, exact=task.exact):
        if task.sign is not None and sum(case.episode.command) * task.sign <= 0:
            continue
        record = rollout(run, case, handoff, brake)
        records.append(record)
        if task.successful_only and not record["passed"]:
            continue
        inputs = np.stack(run.observations)
        if behavior is not teacher and not rows:
            teacher.verify_outputs(inputs)
        actions = np.stack(run.actions) if behavior is teacher else teacher.outputs(inputs)
        for group, span in groups(case, len(inputs)).items():
            stopped = group.endswith(("_stopping", "_settling"))
            if (task.segment == "stop" and not stopped) or (task.segment == "move" and stopped):
                continue
            if len(inputs[span]):
                rows[group].append(np.column_stack((inputs[span], actions[span])))
    print(path.name, task.mode, sum(row["passed"] for row in records), "/", len(records), flush=True)
    return dict(mode=task.mode, cases=records), {key: np.concatenate(value) for key, value in rows.items()}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--actor", nargs=2, required=True, metavar=("ONNX", "SHA256"))
    parser.add_argument("--teacher", nargs=2, metavar=("ONNX", "SHA256"))
    parser.add_argument("--modes", nargs="+", choices=MODES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cases", type=int, default=24)
    parser.add_argument("--successful-only", action="store_true")
    forward = parser.add_mutually_exclusive_group()
    forward.add_argument("--long-forward", action="store_true")
    forward.add_argument("--intermediate-forward", action="store_true")
    parser.add_argument("--handoff", nargs=3, metavar=("ONNX", "SHA256", "TICKS_AFTER_STOP"))
    parser.add_argument("--brake", nargs=2, metavar=("ONNX", "SHA256"))
    parser.add_argument("--segment", choices=("all", "move", "stop"), default="all")
    parser.add_argument("--sign", type=int, choices=(-1, 1))
    parser.add_argument("--exact", action="store_true")
    args = parser.parse_args()
    path, digest = args.actor
    teacher, teacher_hash = args.teacher or args.actor
    handoff = (Path(args.handoff[0]), args.handoff[1], int(args.handoff[2])) if args.handoff else None
    brake = (Path(args.brake[0]), args.brake[1]) if args.brake else None
    if POLICY_SHA256 in (digest, teacher_hash, handoff[1] if handoff else None, brake[1] if brake else None):
        raise ValueError("Unitree is a benchmark only, not a training actor.")
    if handoff and (args.teacher or not args.successful_only or not 0 <= handoff[2] <= 100
                    or any(mode in ("forward", "stand") for mode in args.modes)):
        raise ValueError("An offline handoff requires successful-only non-forward traces, actual actions and 0–100 ticks.")
    if brake and (args.teacher or not args.successful_only or any(mode in ("forward", "stand") for mode in args.modes)):
        raise ValueError("An offline brake teacher requires successful-only non-forward traces and actual actions.")
    if (args.sign is not None or args.exact) and any(mode not in ("reverse", "lateral", "turn") for mode in args.modes):
        raise ValueError("A sign filter or exact target is only defined for the non-forward training modes.")
    if (args.long_forward or args.intermediate_forward) and "forward" not in args.modes:
        raise ValueError("Forward training options require the forward mode.")
    tasks = [Collection(mode, (Path(path), digest), (Path(teacher), teacher_hash), args.seed, args.cases,
                        args.successful_only, args.long_forward, args.intermediate_forward, handoff, brake, args.segment,
                        args.sign, args.exact)
             for mode in dict.fromkeys(args.modes)]
    with ProcessPoolExecutor(len(tasks)) as pool:
        results = list(pool.map(collect, tasks))
    domains = {group: array for _, rows in results for group, array in rows.items()}
    if not domains or not all(np.isfinite(rows).all() for rows in domains.values()):
        raise ValueError("Empty or nonfinite training bank.")
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **domains)
    metadata = dict(protocol=PROTOCOL, seed=args.seed, behavior=args.actor, teacher=[teacher, teacher_hash],
                    successful_only=args.successful_only, long_forward=args.long_forward,
                    intermediate_forward=args.intermediate_forward, offline_handoff=args.handoff,
                    offline_brake=args.brake, segment=args.segment, sign=args.sign, exact=args.exact,
                    bank_sha256=sha256(args.output.read_bytes()).hexdigest(),
                    rows={key: len(values) for key, values in domains.items()}, modes=[item for item, _ in results])
    with args.output.with_suffix(".json").open("x") as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
