"""Resume the forward-qualified native checkpoint in a bounded CPU-only pair."""

from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
from shutil import copyfile

from check_g1_walk_retention import COHORT_WORLDS, CPU_UPDATES
from train_g1_curriculum import (
    RETAINED_PILOT_SAVE_INTERVAL, TASK, ParentCheckpoint, configure, load_parent_state, register_resume_task,
    require_unitree_checkout,
)

PARENT = ParentCheckpoint(
    "m6-forward-qualified", 6288, 151_128, "9127e0980adfda7905f7e78ec4d47e8da5b76eb6cd91d00f265b39c22de35ea7",
)
PARENT_ONNX_SHA256 = "bbadbacd59d7f23ddd96c39f0098cf024a3293a1a05dc3b4143513697c9e680a"
BANK_SHA256 = "ced78b99dfb8188080c304a2b825f3849c394efc12b46ab573aa49385fc2b69b"
REVERSE_BANK_SHA256 = "ae78e3fe2ea33af27fd6418845096d31caf6d4e716067662a7bbcd464c7c7181"
BRAKING_BANK_SHA256 = "223dfa2a09630d7c06323fc32053960164f33438a660e25114719e6c02fd009e"
DENSITY_BANK_SHA256 = "e8929a04ad3f5b25c6c65e8b4427e150408e34525d286bfb76dc9ab5cdb25bef"
LOW_ENTRY_BANK_SHA256 = "612a461bdc2d74d99da16983b8d6e6e8e451485410e9357f8b22b0af55d1163b"
DENSITY_TRANSITION_SHA256 = "fc5cfd7934f5fb552ebd08e2746e0d9e147d7184555a662cc256f2627bf02a21"
SEEDS = (42, 43)
ARMS = ("control", "reverse")
BRAKING_ARMS = ("control", "braking")
DENSITY_ARMS = ("density-control", "dense")
LOW_ENTRY_ARMS = ("dense", "low-entry")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=tuple(dict.fromkeys((*ARMS, *BRAKING_ARMS, *DENSITY_ARMS, *LOW_ENTRY_ARMS))))
    parser.add_argument("parent", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reverse-bank", type=Path, required=True)
    parser.add_argument("--transition-bank", nargs=2, metavar=("PATH", "SHA256"))
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--low-entry", action="store_true")
    args = parser.parse_args()
    density_pair = args.arm in DENSITY_ARMS or args.low_entry
    transition_pair = args.transition_bank is not None
    allowed = (LOW_ENTRY_ARMS if args.low_entry else BRAKING_ARMS + DENSITY_ARMS) if transition_pair else ARMS
    if args.arm not in allowed or (args.low_entry and not transition_pair):
        parser.error("Braking and density arms require a transition bank; reverse does not use one.")
    if density_pair and args.transition_bank[1] != DENSITY_TRANSITION_SHA256:
        raise ValueError("The density pair must retain the prior forward-transition bank.")
    bank_digest = (LOW_ENTRY_BANK_SHA256 if args.low_entry else DENSITY_BANK_SHA256 if density_pair
                   else BRAKING_BANK_SHA256 if transition_pair else REVERSE_BANK_SHA256)
    if sha256(args.reverse_bank.read_bytes()).hexdigest() != bank_digest:
        raise ValueError("Freeze and verify the reverse evaluation bank before fitting.")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    require_unitree_checkout()

    import mjlab.tasks
    import src.tasks
    import torch
    from mjlab.managers import RewardTermCfg
    from scripts.train import TrainConfig, run_train

    from g1_reverse_practice import (
        BRAKING_COST, BRAKING_WEIGHT, DENSE_LANES, LOW_ENTRY_SPEED_MPS, ReversePracticeCfg, reverse_braking_cost,
    )
    from g1_stop_exposure import MIN_FORWARD_SPEED_MPS
    from g1_walk_retention import OUTPUT_PARAMETERS, PENULTIMATE_PARAMETERS

    if torch.cuda.is_available():
        raise RuntimeError("This comparison must run on CPU.")
    torch.set_num_threads(1)
    parent = load_parent_state(args.parent, PARENT)
    cfg = TrainConfig.from_task(TASK)
    configure(cfg, "stop-cohort-control", f"cpu-practice-{args.arm}")
    direction = -1 if transition_pair or args.arm == "reverse" else 1
    extra_lanes = DENSE_LANES if args.arm in LOW_ENTRY_ARMS else 0
    speed_floor = LOW_ENTRY_SPEED_MPS if args.arm == "low-entry" else MIN_FORWARD_SPEED_MPS
    cfg.env.commands["twist"] = ReversePracticeCfg.from_cohort(
        cfg.env.commands["twist"], direction, extra_lanes=extra_lanes, speed_floor_mps=speed_floor,
    )
    if args.arm == "braking" or density_pair:
        if BRAKING_COST in cfg.env.rewards or not cfg.env.scale_rewards_by_dt:
            raise ValueError("Unexpected reverse cost or timestep scaling.")
        cfg.env.rewards[BRAKING_COST] = RewardTermCfg(
            func=reverse_braking_cost, weight=BRAKING_WEIGHT, params={"command_name": "twist"},
        )
    cfg.env.seed = cfg.agent.seed = args.seed
    cfg.env.scene.num_envs = 6 if args.smoke and not density_pair else COHORT_WORLDS
    cfg.agent.max_iterations = 1 if args.smoke else CPU_UPDATES
    cfg.agent.save_interval = RETAINED_PILOT_SAVE_INTERVAL
    cfg.agent.load_run = f"^{PARENT.run}$"
    cfg.agent.load_checkpoint = rf"^model_{PARENT.iteration}\.pt$"
    parent_dir = args.output / PARENT.run
    parent_dir.mkdir(parents=True, exist_ok=False)
    copyfile(args.parent, parent_dir / f"model_{PARENT.iteration}.pt")
    run = args.output / "pilot"
    transitions = (Path(args.transition_bank[0]), args.transition_bank[1]) if transition_pair else None
    task = register_resume_task(cfg, (args.bank, BANK_SHA256), penultimate=True, transition_bank=transitions)
    run_train(task, cfg, run)
    final = torch.load(run / f"model_{PARENT.iteration + cfg.agent.max_iterations - 1}.pt", weights_only=True)
    actor, original = (state["actor_state_dict"] for state in (final, parent))
    changed = {name for name in actor if not torch.equal(actor[name], original[name])}
    if changed != OUTPUT_PARAMETERS | PENULTIMATE_PARAMETERS:
        raise ValueError(f"Unexpected changed actor parameters: {changed}.")
    info = final["infos"]
    if info["env_state"]["common_step_counter"] != PARENT.counter + cfg.agent.max_iterations * cfg.agent.num_steps_per_env:
        raise ValueError("Resume did not advance the expected number of steps.")
    print(f"Verified final actor, retention, and scheduled practice: {info['walk_retention']} {info['stop_response']}")


if __name__ == "__main__":
    main()
