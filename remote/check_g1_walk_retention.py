"""Run one short CPU-only stock PPO arm through real forward-stop resamples."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile
import os

from train_g1_curriculum import (
    RETAINED_ARMS, RETAINED_PILOT_SAVE_INTERVAL, SEED, STOP_COHORT_ARMS, STOP_PARENT, STOP_RESPONSE_ARMS,
    STOP_TELEMETRY_ARMS, TASK,
    configure, load_parent_state, register_resume_task, require_unitree_checkout,
)

CPU_WORLDS = 8
CPU_UPDATES = 36
RESPONSE_WORLDS = 32
WIDE_RESPONSE_WORLDS = 192
COHORT_WORLDS = 90
PENULTIMATE_ARM = "stop-cohort-penultimate"
CAPACITY_ARMS = ("stop-cohort-control", PENULTIMATE_ARM)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=(*RETAINED_ARMS, PENULTIMATE_ARM))
    parser.add_argument("parent", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("bank_sha256")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--warm-start", nargs=2, metavar=("PATH", "SHA256"))
    parser.add_argument("--smoke", action="store_true", help="Run one CPU update in the stop-response arms.")
    parser.add_argument("--wide", action="store_true", help="Use 192 worlds for stop-response coverage.")
    args = parser.parse_args()
    penultimate = args.arm == PENULTIMATE_ARM
    arm = CAPACITY_ARMS[0] if penultimate else args.arm
    response = arm in STOP_TELEMETRY_ARMS
    if response and (args.seed not in (42, 43) or not args.warm_start):
        parser.error("stop response requires seed 42 or 43 and the warm start")
    if (args.smoke and not response) or (args.wide and (args.smoke or args.arm not in STOP_RESPONSE_ARMS)):
        parser.error("--wide is for full stop-response fits; --smoke requires a stop telemetry arm")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    require_unitree_checkout()

    import mjlab.tasks
    import src.tasks
    import torch
    from scripts.train import TrainConfig, run_train

    from g1_walk_retention import OUTPUT_PARAMETERS, PENULTIMATE_PARAMETERS

    if torch.cuda.is_available():
        raise RuntimeError("This retained PPO pilot must run on CPU.")
    torch.set_num_threads(1)
    parent = load_parent_state(args.parent, STOP_PARENT)
    cfg = TrainConfig.from_task(TASK)
    configure(cfg, arm, f"cpu-retention-{args.arm}")
    cfg.agent.seed = cfg.env.seed = args.seed
    cfg.env.scene.num_envs = (1 if args.smoke else COHORT_WORLDS if arm in STOP_COHORT_ARMS
                              else WIDE_RESPONSE_WORLDS if args.wide else RESPONSE_WORLDS if response else CPU_WORLDS)
    cfg.agent.max_iterations = 1 if args.smoke else CPU_UPDATES
    cfg.agent.save_interval = RETAINED_PILOT_SAVE_INTERVAL if response else 8
    parent_dir = args.output / STOP_PARENT.run
    parent_dir.mkdir(parents=True, exist_ok=False)
    copyfile(args.parent, parent_dir / f"model_{STOP_PARENT.iteration}.pt")
    run = args.output / "pilot"
    warm = (Path(args.warm_start[0]), args.warm_start[1]) if args.warm_start else None
    run_train(register_resume_task(cfg, (args.bank, args.bank_sha256), warm, penultimate=penultimate), cfg, run)
    finished = torch.load(run / f"model_{STOP_PARENT.iteration + cfg.agent.max_iterations - 1}.pt", weights_only=True)
    actor, parent_actor = (state["actor_state_dict"] for state in (finished, parent))
    changed = {name for name in actor if not torch.equal(actor[name], parent_actor[name])}
    expected = OUTPUT_PARAMETERS | PENULTIMATE_PARAMETERS if penultimate else OUTPUT_PARAMETERS
    if changed != expected:
        raise ValueError(f"Unexpected changed actor parameters: {changed}.")
    infos = finished["infos"]
    if infos["env_state"]["common_step_counter"] != STOP_PARENT.counter + cfg.agent.max_iterations * cfg.agent.num_steps_per_env:
        raise ValueError("PPO pilot did not advance the expected number of steps.")
    exposures = infos["walk_retention"]["exposures"]
    if not args.smoke and not 0 < exposures["moving_to_zero"] <= exposures["eligible_walk_resamples"]:
        raise ValueError("PPO pilot did not visit any moving-to-zero transition.")
    if response and sum(infos["stop_response"]["starts"]) != exposures["moving_to_zero"]:
        raise ValueError("Stop-response coverage does not match actual stops.")
    print(f"Verified final actor and actual training exposure: {infos['walk_retention']}")


if __name__ == "__main__":
    main()
