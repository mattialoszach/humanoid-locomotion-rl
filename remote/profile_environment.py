"""Measure the pinned task without policy inference or learning (Linux CUDA only)."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import mjlab.tasks
import src.tasks
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends

from profile_g1 import DECIMATION, SEED, STEPS, TASK, WINDOWS


def profile(worlds: int, output: Path) -> None:
    device = "cuda:0"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing to profile on CPU")
    configure_torch_backends()
    cfg = load_env_cfg(TASK)
    cfg.seed = SEED
    cfg.scene.num_envs = worlds
    if load_rl_cfg(TASK).num_steps_per_env != STEPS:
        raise RuntimeError("Pinned rollout length changed")
    dump_yaml(output / "environment.yaml", asdict(cfg))
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        if (
            cfg.decimation != DECIMATION
            or not math.isclose(env.physics_dt, 0.005)
            or not math.isclose(env.step_dt, 0.02)
            or env.action_manager.total_action_dim != 29
        ):
            raise RuntimeError("Pinned G1 clocks or action width changed")
        generator = torch.Generator(device=device).manual_seed(SEED)
        actions = torch.randn((WINDOWS, STEPS, worlds, 29), generator=generator, device=device)
        elapsed = []
        env.reset(seed=SEED)
        with torch.inference_mode():
            for batch in actions:
                torch.cuda.synchronize(device)
                start = perf_counter()
                for action in batch:
                    observations, rewards, _, _, _ = env.step(action)
                torch.cuda.synchronize(device)
                elapsed.append(perf_counter() - start)
                if not all(torch.isfinite(value).all().item() for value in observations.values()):
                    raise RuntimeError("Non-finite observations at an environment window boundary")
                if not torch.isfinite(rewards).all().item():
                    raise RuntimeError("Non-finite rewards at an environment window boundary")
        (output / "environment.json").write_text(json.dumps({
            "cuda_graphs": env.sim.use_cuda_graph,
            "window_seconds": elapsed,
        }, indent=2) + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worlds", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    profile(args.worlds, args.output)
