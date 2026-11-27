"""Command-gated linear tracking for the pinned G1 flat task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from src.tasks.velocity.mdp.rewards import track_linear_velocity

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def track_fast_forward_velocity(
    env: ManagerBasedRlEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Add up to one more copy of the squared forward error in the upstream exponent."""
    baseline = track_linear_velocity(env, std, command_name, asset_cfg)
    command = env.command_manager.get_command(command_name)
    if command is None:
        raise ValueError(f"Missing command {command_name!r}.")
    forward = command[:, 0]
    extra_weight = ((forward - 0.50) / 0.25).clamp(0.0, 1.0)
    error = forward - env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 0]
    return baseline * torch.exp(-extra_weight * error.square() / std**2)


def track_zero_twist_velocity(
    env: ManagerBasedRlEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Add a second copy of the planar error to the exponent only at exact zero twist."""
    baseline = track_linear_velocity(env, std, command_name, asset_cfg)
    command = env.command_manager.get_command(command_name)
    if command is None:
        raise ValueError(f"Missing command {command_name!r}.")
    planar = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, :2]
    zero_twist = (command == 0.0).all(dim=1)
    bonus_error = torch.where(zero_twist, planar.square().sum(dim=1), 0.0)
    return baseline * torch.exp(-bonus_error / std**2)
