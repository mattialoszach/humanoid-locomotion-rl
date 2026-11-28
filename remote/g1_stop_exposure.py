"""Training-only command sampling for a single G1 actor."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import torch
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

MIN_FORWARD_SPEED_MPS = 0.15
BASE_STOP_PROBABILITY = 0.20
MOVING_STOP_PROBABILITY = 0.50
METRICS = ("eligible_walk_resamples", "moving_to_zero", "standing_resets")


class StopExposureCommand(UniformVelocityCommand):
    cfg: StopExposureCommandCfg

    def __init__(self, cfg: StopExposureCommandCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        if env.cfg.seed is None:
            raise ValueError("Stop exposure requires a resolved environment seed.")
        self.stop_rng = torch.Generator(device=self.device).manual_seed(env.cfg.seed + 1)
        self.promotion_probability = (cfg.moving_stop_probability - cfg.rel_standing_envs) / (1 - cfg.rel_standing_envs)
        self.metrics.update({name: torch.zeros(self.num_envs, device=self.device) for name in METRICS})
        self.exposure_totals = torch.zeros(len(METRICS), dtype=torch.int64, device=self.device)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        at_reset = self.command_counter[env_ids] == 0
        previous_forward = self.vel_command_b[env_ids, 0]
        eligible = (~at_reset & (previous_forward > 0)
                    & (self.robot.data.root_link_lin_vel_b[env_ids, 0] >= MIN_FORWARD_SPEED_MPS))
        super()._resample_command(env_ids)
        standing = self.is_standing_env[env_ids]
        if self.promotion_probability:
            draw = torch.rand(standing.shape, device=self.device, generator=self.stop_rng)
            standing |= eligible & (draw < self.promotion_probability)
        standing = self._training_sample(env_ids, at_reset, standing)
        self.is_standing_env[env_ids] = standing
        self._record_resample(env_ids, previous_forward, eligible, eligible & standing, at_reset & standing)

    def _training_sample(self, env_ids: torch.Tensor, at_reset: torch.Tensor, standing: torch.Tensor) -> torch.Tensor:
        return standing

    def _record_resample(
        self, env_ids: torch.Tensor, previous_forward: torch.Tensor, eligible: torch.Tensor,
        stopped: torch.Tensor, standing_reset: torch.Tensor,
    ) -> None:
        events = torch.stack((eligible, stopped, standing_reset))
        for name, event in zip(METRICS, events.unbind(), strict=True):
            self.metrics[name][env_ids] += event
        self.exposure_totals += events.sum(dim=1)


@dataclass(kw_only=True)
class StopExposureCommandCfg(UniformVelocityCommandCfg):
    moving_stop_probability: float

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            self.heading_command or self.init_velocity_prob != 0 or self.ranges.heading is not None
            or self.ranges.lin_vel_y != (0.0, 0.0) or self.ranges.ang_vel_z != (0.0, 0.0)
            or self.ranges.lin_vel_x != (0.20, 0.80) or self.resampling_time_range != (3.0, 8.0)
            or self.rel_standing_envs != BASE_STOP_PROBABILITY
            or not BASE_STOP_PROBABILITY <= self.moving_stop_probability <= 1.0
        ):
            raise ValueError("Unexpected forward-only stop-exposure command configuration.")

    @classmethod
    def from_uniform(cls, source: UniformVelocityCommandCfg, moving_stop_probability: float) -> StopExposureCommandCfg:
        if type(source) is not UniformVelocityCommandCfg:
            raise ValueError("Expected the pinned Unitree velocity command configuration.")
        return cls(**{field.name: getattr(source, field.name) for field in fields(source)},
                   moving_stop_probability=moving_stop_probability)

    def build(self, env: ManagerBasedRlEnv) -> StopExposureCommand:
        return StopExposureCommand(self, env)
