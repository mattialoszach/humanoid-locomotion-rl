"""Run from the pinned Unitree checkout in the isolated RunPod environment."""

import math
from importlib.metadata import version
from itertools import accumulate

import mjlab.tasks
import src.tasks
import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg


@wp.kernel
def square(values: wp.array(dtype=wp.float32)):
    index = wp.tid()
    values[index] = values[index] * values[index]


def main() -> None:
    assert torch.__version__ == "2.9.0+cu128", torch.__version__
    assert torch.version.cuda == "12.8", torch.version.cuda
    assert torch.cuda.is_available(), "PyTorch cannot access CUDA"
    print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())
    assert torch.equal(torch.arange(4, device="cuda:0").square().cpu(), torch.tensor([0, 1, 4, 9]))

    assert version("warp-lang") == "1.12.0+cu12"
    wp.init()
    values = wp.full(4, 3.0, dtype=wp.float32, device="cuda:0")
    wp.launch(square, dim=4, inputs=[values], device="cuda:0")
    wp.synchronize_device("cuda:0")
    assert values.numpy().tolist() == [9.0] * 4

    cfg = load_env_cfg("Unitree-G1-Flat")
    cfg.seed = 42
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        assert math.isclose(env.sim.mj_model.opt.timestep, 0.005)
        assert cfg.decimation == 4 and math.isclose(env.step_dt, 0.02)
        actor_terms = env.observation_manager.active_terms["actor"]
        critic_terms = env.observation_manager.active_terms["critic"]
        assert critic_terms == actor_terms + [
            "base_lin_vel", "foot_height", "foot_air_time", "foot_contact", "foot_contact_forces"
        ]
        critic_widths = env.observation_manager.group_obs_term_dim["critic"]
        critic_edges = list(accumulate(width[0] for width in critic_widths))
        assert critic_edges[len(actor_terms) - 1:] == [98, 101, 103, 105, 107, 113]
        assert env.action_manager.total_action_dim == 29

        observations, _ = env.reset(seed=42)
        next_observations, reward, _, _, _ = env.step(torch.zeros((1, 29), device="cuda:0"))
        for group in (observations, next_observations):
            assert group["actor"].shape == (1, 98)
            assert group["critic"].shape == (1, 113)
            assert all(value.is_cuda and torch.isfinite(value).all().item() for value in group.values())
        assert reward.is_cuda and torch.isfinite(reward).all().item()
        print(f"CUDA reset and zero-action step passed; reward={reward.item():.8g}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
