"""Resume a bounded G1 experiment using the pinned Unitree trainer."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from typing import TYPE_CHECKING, Literal, get_args

if __package__:
    from .profile_g1 import SEED, STEPS, TASK, UNITREE_REV, clean_checkout
else:
    from profile_g1 import SEED, STEPS, TASK, UNITREE_REV, clean_checkout

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnvCfg
    from scripts.train import TrainConfig

Arm = Literal[
    "control", "delayed", "delayed-extension", "forward-focus", "forward-resume", "standing-control", "standing-exposure",
    "fast-forward-control", "fast-forward-tracking", "stop-control", "stop-settling", "exposure-control", "exposure-stops",
    "stop-response-control", "stop-response-penalty", "stop-cohort-control", "stop-cohort-penalty",
]
STANDING_ARMS = ("standing-control", "standing-exposure")
FAST_FORWARD_ARMS = ("fast-forward-control", "fast-forward-tracking")
STOP_EXPOSURE_ARMS = ("exposure-control", "exposure-stops")
STOP_RESPONSE_ARMS = ("stop-response-control", "stop-response-penalty")
STOP_COHORT_ARMS = ("stop-cohort-control", "stop-cohort-penalty")
STOP_TELEMETRY_ARMS = (*STOP_RESPONSE_ARMS, *STOP_COHORT_ARMS)
RETAINED_ARMS = (*STOP_EXPOSURE_ARMS, *STOP_TELEMETRY_ARMS)
STOP_ARMS = ("stop-control", "stop-settling", *RETAINED_ARMS)
SHORT_PILOT_ARMS = (*FAST_FORWARD_ARMS, *STOP_ARMS)
PARENT_RUN = "2026-11-26_13-51-44_g1-512-seed42-resume-CdRNg3"
PARENT_ITERATION = 4900
PARENT_COUNTER = 117_648
PARENT_SHA256 = "71049fcc7aaab1c3aaa33c257c892e1514b992e29fe982a5d23068bf5d04e16e"
UPDATES = 300
FORWARD_UPDATES = 1_200
FORWARD_RESUME_UPDATES = 300
FORWARD_RESUME_SAVE_INTERVAL = 25
FORWARD_RANGE_MPS = (0.20, 0.80)
STANDING_UPDATES = 200
SHORT_PILOT_UPDATES = 75
SHORT_PILOT_SAVE_INTERVAL = 10
RETAINED_PILOT_SAVE_INTERVAL = 4
STANDING_CONTROL_FRACTION = 0.05
STANDING_EXPOSURE_FRACTION = 0.20
WORLDS = 512
EXPANSION_COUNTER = 120_000
FINAL_COUNTER = PARENT_COUNTER + UPDATES * STEPS


@dataclass(frozen=True)
class ParentCheckpoint:
    run: str
    iteration: int
    counter: int
    sha256: str


PAIRED_PARENT = ParentCheckpoint(PARENT_RUN, PARENT_ITERATION, PARENT_COUNTER, PARENT_SHA256)
DELAYED_PARENT = ParentCheckpoint(
    run="2026-11-26_17-12-42_g1-curriculum-u2v56qi7vqtj6n-delayed",
    iteration=5199,
    counter=FINAL_COUNTER,
    sha256="b05042dfe38f22939b01e21be98fb8ea81270a5e60bbfaff1fe6cb762f1e4624",
)
FORWARD_PARENT = ParentCheckpoint(
    run="2026-11-26_17-30-42_g1-curriculum-u2v56qi7vqtj6n-hold-5502",
    iteration=5200,
    counter=124_896,
    sha256="ef235bb42bf46c8fffbeeb64558eabe6452713ac096d984436bdbdcd2e3ce222",
)
FORWARD_RESUME_PARENT = ParentCheckpoint(
    run="2026-11-26_17-46-03_g1-m4-forward-focus",
    iteration=6200,
    counter=148_920,
    sha256="7f187d8af71b5556437c734bba5a031edb19f08d61c63fd8b1299f6ad5bc239e",
)
STANDING_PARENT = ParentCheckpoint(
    run="2026-11-27_09-48-48_g1-m4-adaptive-resume-6205",
    iteration=6250,
    counter=150_144,
    sha256="723601ee44d3707ebe890778d6db1c82ad13481c3384a663c86f4186364f29e3",
)
FAST_FORWARD_PARENT = ParentCheckpoint(
    run="2026-11-27_14-28-05_g1-m5-standing-exposure",
    iteration=6275,
    counter=150_768,
    sha256="84fa239b45e1e3a74c4f68a5050b5e47606aeb54726824ac2908959ef26b907e",
)
STOP_PARENT = ParentCheckpoint(
    run="2026-11-27_14-58-21_g1-m5-fast-forward-control",
    iteration=6280,
    counter=150_912,
    sha256="043e45d273986ad48f8fe19ecf67f91548f2f37f36692acfe7b13d2034318068",
)


def checkpoint_for(arm: Arm) -> ParentCheckpoint:
    if arm in STOP_ARMS:
        return STOP_PARENT
    if arm in FAST_FORWARD_ARMS:
        return FAST_FORWARD_PARENT
    if arm in STANDING_ARMS:
        return STANDING_PARENT
    if arm == "forward-resume":
        return FORWARD_RESUME_PARENT
    if arm == "forward-focus":
        return FORWARD_PARENT
    if arm == "delayed-extension":
        return DELAYED_PARENT
    return PAIRED_PARENT


def configure(cfg: TrainConfig, arm: Arm, run_name: str) -> None:
    parent = checkpoint_for(arm)
    stages = cfg.env.curriculum["command_vel"].params["velocity_stages"]
    if stages != [
        {"step": 0, "lin_vel_x": (-0.5, 1.0), "lin_vel_y": (-0.5, 0.5), "ang_vel_z": (-1.0, 1.0)},
        {"step": EXPANSION_COUNTER, "lin_vel_x": (-1.0, 2.0), "lin_vel_y": (-1.0, 1.0)},
    ] or cfg.agent.num_steps_per_env != STEPS or cfg.agent.save_interval != 100:
        raise ValueError("Unexpected upstream G1 curriculum or rollout settings.")

    twist = cfg.env.commands["twist"]
    ranges = twist.ranges
    if arm in ("forward-focus", "forward-resume", *STANDING_ARMS, *SHORT_PILOT_ARMS):
        del cfg.env.curriculum["command_vel"]
        twist.heading_command = False
        ranges.heading = None
        ranges.lin_vel_x = FORWARD_RANGE_MPS
        ranges.lin_vel_y = (0.0, 0.0)
        ranges.ang_vel_z = (0.0, 0.0)
    else:
        # The startup reset runs at counter zero, before the strict stage-one test.
        ranges.lin_vel_x = stages[0]["lin_vel_x"]
        ranges.lin_vel_y = stages[0]["lin_vel_y"]
        if arm != "control":
            stages[1]["step"] = parent.counter + UPDATES * STEPS

    cfg.env.scene.num_envs = WORLDS
    cfg.env.seed = cfg.agent.seed = SEED
    if arm in (*STANDING_ARMS, *SHORT_PILOT_ARMS):
        if twist.rel_standing_envs != STANDING_CONTROL_FRACTION:
            raise ValueError("Unexpected upstream standing sampling fraction.")
        if arm == "standing-exposure" or arm in SHORT_PILOT_ARMS:
            twist.rel_standing_envs = STANDING_EXPOSURE_FRACTION
        if arm in STOP_EXPOSURE_ARMS:
            from g1_stop_exposure import BASE_STOP_PROBABILITY, MOVING_STOP_PROBABILITY, StopExposureCommandCfg

            probability = MOVING_STOP_PROBABILITY if arm == "exposure-stops" else BASE_STOP_PROBABILITY
            cfg.env.commands["twist"] = StopExposureCommandCfg.from_uniform(twist, probability)
        if arm in STOP_TELEMETRY_ARMS:
            from mjlab.managers import RewardTermCfg

            from g1_stop_exposure import BASE_STOP_PROBABILITY
            from g1_stop_response import COST_NAME, COST_WEIGHT, StopResponseCommandCfg, stop_planar_margin

            if arm in STOP_COHORT_ARMS:
                from g1_stop_cohort import StopCohortCommandCfg

                cfg.env.commands["twist"] = StopCohortCommandCfg.from_uniform(twist, BASE_STOP_PROBABILITY)
            else:
                cfg.env.commands["twist"] = StopResponseCommandCfg.from_uniform(twist, BASE_STOP_PROBABILITY)
            if arm in ("stop-response-penalty", "stop-cohort-penalty"):
                if COST_NAME in cfg.env.rewards or not cfg.env.scale_rewards_by_dt:
                    raise ValueError("Unexpected stop-margin term or reward scale.")
                cfg.env.rewards[COST_NAME] = RewardTermCfg(
                    func=stop_planar_margin, weight=COST_WEIGHT, params={"command_name": "twist"},
                )
        if arm in SHORT_PILOT_ARMS:
            cfg.agent.max_iterations = SHORT_PILOT_UPDATES
            cfg.agent.save_interval = SHORT_PILOT_SAVE_INTERVAL
        else:
            cfg.agent.max_iterations = STANDING_UPDATES
            cfg.agent.save_interval = FORWARD_RESUME_SAVE_INTERVAL
        if arm in ("fast-forward-tracking", "stop-settling"):
            from g1_tracking_reward import track_fast_forward_velocity, track_linear_velocity, track_zero_twist_velocity

            term = cfg.env.rewards["track_linear_velocity"]
            if term.func is not track_linear_velocity or term.weight != 1.0 or term.params != {
                "command_name": "twist", "std": 0.5,
            }:
                raise ValueError("Unexpected upstream linear tracking reward.")
            term.func = track_fast_forward_velocity if arm == "fast-forward-tracking" else track_zero_twist_velocity
    elif arm == "forward-resume":
        cfg.agent.max_iterations = FORWARD_RESUME_UPDATES
        cfg.agent.save_interval = FORWARD_RESUME_SAVE_INTERVAL
    elif arm == "forward-focus":
        cfg.agent.max_iterations = FORWARD_UPDATES
    else:
        cfg.agent.max_iterations = UPDATES
    cfg.agent.logger = "tensorboard"
    cfg.agent.run_name = run_name
    cfg.agent.resume = True
    cfg.agent.load_run = rf"^{re.escape(parent.run)}$"
    cfg.agent.load_checkpoint = rf"^model_{parent.iteration}\.pt$"


def resolved_env_snapshot(env: ManagerBasedRlEnvCfg) -> dict:
    """Snapshot the environment as serialized after pinned MJLab's scene setup."""
    snapshot = asdict(env)
    scene = snapshot["scene"]
    if scene["terrain"] is not None:
        scene["terrain"].update(num_envs=scene["num_envs"], env_spacing=scene["env_spacing"])
    return snapshot


def register_resume_task(
    cfg: TrainConfig, retention_bank: tuple[Path, str] | None = None, retention_start: tuple[Path, str] | None = None,
    *, penultimate: bool = False, transition_bank: tuple[Path, str] | None = None,
) -> str:
    """Use the Unitree trainer with an adaptive-rate restore after checkpoint load."""
    from mjlab.tasks.registry import load_env_cfg, register_mjlab_task
    from src.tasks.velocity.rl import VelocityOnPolicyRunner

    observations = None
    bank_digest = None
    if transition_bank is not None and (retention_bank is None or not penultimate):
        raise ValueError("Transition retention extends the penultimate-layer walk/stand anchor.")
    if retention_bank is not None:
        from g1_walk_retention import REGIMES, TRANSITION_REGIMES, read_bank, read_transition_bank

        observations = read_bank(*retention_bank)
        bank_digest = retention_bank[1]
        regimes = REGIMES
        if transition_bank is not None:
            observations += read_transition_bank(*transition_bank)
            regimes += TRANSITION_REGIMES

    class ResumeRunner(VelocityOnPolicyRunner):
        def load(
            self,
            path: str,
            load_cfg: dict | None = None,
            strict: bool = True,
            map_location: str | None = None,
        ) -> dict:
            infos = super().load(
                path, load_cfg=load_cfg, strict=strict, map_location=self.device if map_location is None else map_location,
            )
            optimizer_loaded = load_cfg is None or load_cfg.get("optimizer")
            if optimizer_loaded and self.alg.schedule == "adaptive" and self.alg.desired_kl is not None:
                (group,) = self.alg.optimizer.param_groups
                self.alg.learning_rate = float(group["lr"])
                print(f"[INFO] Restored adaptive learning rate {self.alg.learning_rate:.9g} from checkpoint.")
            if observations is not None:
                from g1_walk_retention import PenultimateWalkRetention, WalkRetention, warm_start

                if retention_start is not None:
                    warm_start(self.alg, *retention_start)
                retention = PenultimateWalkRetention if penultimate else WalkRetention
                self.walk_retention = retention(self.alg, observations, regimes)
            return infos

        def save(self, path: str, infos: dict | None = None) -> None:
            if observations is not None:
                from g1_stop_exposure import METRICS
                from g1_walk_retention import ANCHOR_DAMPING, ANCHOR_RMS_LIMIT

                command = self.env.unwrapped.command_manager.get_term("twist")
                infos = {**(infos or {}), "walk_retention": {
                    "bank_sha256": bank_digest, "rms_limit": ANCHOR_RMS_LIMIT, "damping": ANCHOR_DAMPING,
                    "start_sha256": retention_start[1] if retention_start else None,
                    "action_rms": self.walk_retention.report(),
                    "exposures": dict(zip(METRICS, command.exposure_totals.tolist(), strict=True)),
                }}
                if transition_bank is not None:
                    infos["walk_retention"]["transition_sha256"] = transition_bank[1]
                if arm_has_response:
                    infos["stop_response"] = command.response_report()
            super().save(path, infos)
            if observations is not None:
                checkpoint = Path(path)
                copyfile(checkpoint.with_name("policy.onnx"), checkpoint.with_suffix(".onnx"))

    arm_has_response = hasattr(cfg.env.commands["twist"], "telemetry_protocol")
    task_id = f"{TASK}-Resume"
    register_mjlab_task(
        task_id=task_id,
        env_cfg=cfg.env,
        play_env_cfg=load_env_cfg(TASK, play=True),
        rl_cfg=cfg.agent,
        runner_cls=ResumeRunner,
    )
    return task_id


def require_unitree_checkout() -> None:
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain", "-z", "-uall"], text=True)
    if revision != UNITREE_REV or not clean_checkout(status):
        raise ValueError("Run from the clean, pinned Unitree checkout.")
    sys.path.insert(0, str(Path.cwd()))


def load_parent_state(path: Path, parent: ParentCheckpoint) -> dict:
    import torch

    with path.open("rb") as stream:
        if sha256(stream.read()).hexdigest() != parent.sha256:
            raise ValueError("Parent checkpoint checksum mismatch.")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    if state["iter"] != parent.iteration or state["infos"]["env_state"]["common_step_counter"] != parent.counter:
        raise ValueError("Parent iteration or curriculum counter mismatch.")
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=get_args(Arm))
    parser.add_argument("run_name")
    parser.add_argument("--resolve-only", type=Path, metavar="CONFIG_DIR")
    parser.add_argument("--retention-bank", nargs=2, metavar=("PATH", "SHA256"))
    parser.add_argument("--retention-start", nargs=2, metavar=("ONNX", "SHA256"))
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_name):
        parser.error("run name must contain only letters, digits, underscores or hyphens")
    if args.retention_bank and args.arm not in RETAINED_ARMS:
        parser.error("walking retention is limited to the paired stop experiments")
    if args.arm in STOP_TELEMETRY_ARMS and not (args.retention_bank and args.retention_start):
        parser.error("stop response requires both walking retention and a warm start")
    if args.retention_start and not args.retention_bank:
        parser.error("a retention warm start requires the M5 observation bank")
    retention = (Path(args.retention_bank[0]), args.retention_bank[1]) if args.retention_bank else None
    warm = (Path(args.retention_start[0]), args.retention_start[1]) if args.retention_start else None
    if warm is not None and sha256(warm[0].read_bytes()).hexdigest() != warm[1]:
        raise ValueError("Retained warm-start checksum mismatch.")

    require_unitree_checkout()

    import mjlab.tasks
    import src.tasks
    from mjlab.utils.os import dump_yaml
    from scripts.train import TrainConfig, launch_training

    cfg = TrainConfig.from_task(TASK)
    configure(cfg, args.arm, args.run_name)
    if retention is not None:
        cfg.agent.save_interval = RETAINED_PILOT_SAVE_INTERVAL
    if args.resolve_only is not None:
        args.resolve_only.mkdir(parents=True, exist_ok=False)
        dump_yaml(args.resolve_only / "env.yaml", resolved_env_snapshot(cfg.env))
        dump_yaml(args.resolve_only / "agent.yaml", asdict(cfg.agent))
        if retention is not None:
            from g1_walk_retention import ANCHOR_DAMPING, ANCHOR_RMS_LIMIT, read_bank

            read_bank(*retention)
            dump_yaml(args.resolve_only / "retention.yaml", {
                "bank_sha256": retention[1], "rms_limit": ANCHOR_RMS_LIMIT, "damping": ANCHOR_DAMPING,
                "start_sha256": warm[1] if warm else None,
            })
        return

    import torch

    if sys.platform != "linux" or sys.version_info[:2] != (3, 11):
        raise RuntimeError("Training requires the locked Linux Python 3.11 runtime.")
    if torch.__version__ != "2.9.0+cu128" or torch.cuda.device_count() != 1:
        raise RuntimeError("Training requires the pinned Torch build and exactly one visible GPU.")
    log_root = Path("logs/rsl_rl") / cfg.agent.experiment_name
    if any(log_root.glob(f"*_{args.run_name}")):
        raise ValueError(f"Run name already exists: {args.run_name}")
    parent = checkpoint_for(args.arm)
    path = log_root / parent.run / f"model_{parent.iteration}.pt"
    load_parent_state(path, parent)
    launch_training(register_resume_task(cfg, retention, warm), cfg)


if __name__ == "__main__":
    main()
