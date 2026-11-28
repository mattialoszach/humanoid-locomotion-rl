"""Run one short CPU-only stock PPO arm through real forward-stop resamples."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile
import os

from train_g1_curriculum import (
    SEED, STOP_EXPOSURE_ARMS, STOP_PARENT, TASK, configure, load_parent_state,
    register_resume_task, require_unitree_checkout,
)

CPU_WORLDS = 8
CPU_UPDATES = 36


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=STOP_EXPOSURE_ARMS)
    parser.add_argument("parent", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("bank_sha256")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--warm-start", nargs=2, metavar=("PATH", "SHA256"))
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    require_unitree_checkout()

    import mjlab.tasks
    import src.tasks
    import torch
    from scripts.train import TrainConfig, run_train

    if torch.cuda.is_available():
        raise RuntimeError("This retained PPO pilot must run on CPU.")
    torch.set_num_threads(1)
    parent = load_parent_state(args.parent, STOP_PARENT)
    cfg = TrainConfig.from_task(TASK)
    configure(cfg, args.arm, f"cpu-retention-{args.arm}")
    cfg.agent.seed = cfg.env.seed = args.seed
    cfg.env.scene.num_envs = CPU_WORLDS
    cfg.agent.max_iterations = CPU_UPDATES
    cfg.agent.save_interval = 8
    parent_dir = args.output / STOP_PARENT.run
    parent_dir.mkdir(parents=True, exist_ok=False)
    copyfile(args.parent, parent_dir / f"model_{STOP_PARENT.iteration}.pt")
    run = args.output / "pilot"
    warm = (Path(args.warm_start[0]), args.warm_start[1]) if args.warm_start else None
    run_train(register_resume_task(cfg, (args.bank, args.bank_sha256), warm), cfg, run)
    finished = torch.load(run / f"model_{STOP_PARENT.iteration + CPU_UPDATES - 1}.pt", weights_only=True)
    actor, parent_actor = (state["actor_state_dict"] for state in (finished, parent))
    changed = {name for name in actor if not torch.equal(actor[name], parent_actor[name])}
    if changed != {"mlp.6.weight", "mlp.6.bias"}:
        raise ValueError(f"Unexpected changed actor parameters: {changed}.")
    infos = finished["infos"]
    if infos["env_state"]["common_step_counter"] != STOP_PARENT.counter + CPU_UPDATES * cfg.agent.num_steps_per_env:
        raise ValueError("PPO pilot did not advance the expected number of steps.")
    exposures = infos["walk_retention"]["exposures"]
    if not 0 < exposures["moving_to_zero"] <= exposures["eligible_walk_resamples"]:
        raise ValueError("PPO pilot did not visit any moving-to-zero transition.")
    print(f"Verified final actor and actual training exposure: {infos['walk_retention']}")


if __name__ == "__main__":
    main()
