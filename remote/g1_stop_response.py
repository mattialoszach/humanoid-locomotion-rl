"""Matched stop telemetry and a training-only quiet-margin cost for G1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from g1_stop_exposure import BASE_STOP_PROBABILITY, StopExposureCommand, StopExposureCommandCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

STEP_SECONDS = 0.02
PHASE_TICKS = 30
PHASE_BINS = 3
SPEED_BINS = 3
CELLS = SPEED_BINS * PHASE_BINS
TWO_SECONDS = 100
FOUR_SECONDS = 200
PLANAR_LIMIT = 0.10
MARGIN_START = 0.08
MARGIN_WIDTH = 0.04
COST_WEIGHT = -0.20
COST_NAME = "stop_planar_margin"
COUNTS = ("starts", "completed_2s", "completed_4s", "planar_violations", "late_planar_violations")


class StopResponseCommand(StopExposureCommand):
    def __init__(self, cfg: StopResponseCommandCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        phase = env.cfg.observations["actor"].terms["phase"]
        if (env.step_dt != STEP_SECONDS or phase.params["period"] != STEP_SECONDS * PHASE_TICKS
                or phase.params["command_name"] != "twist" or self.robot.is_fixed_base):
            raise ValueError("Unexpected G1 stop-response clock or fixed base.")
        self.planar_addresses = self.robot.data.indexing.free_joint_v_adr[:2]
        self.cell = torch.full((self.num_envs,), -1, dtype=torch.int64, device=self.device)
        self.switch_step = torch.zeros_like(self.cell)
        self.counts = torch.zeros((len(COUNTS), CELLS), dtype=torch.int64, device=self.device)
        self.last_violation = torch.zeros(CELLS, dtype=torch.int64, device=self.device)

    def _record_resample(
        self, env_ids: torch.Tensor, previous_forward: torch.Tensor, eligible: torch.Tensor,
        stopped: torch.Tensor, standing_reset: torch.Tensor,
    ) -> None:
        super()._record_resample(env_ids, previous_forward, eligible, stopped, standing_reset)
        speed = (previous_forward >= 0.40).long() + (previous_forward >= 0.60).long()
        phase = self._env.episode_length_buf[env_ids] % PHASE_TICKS // (PHASE_TICKS // PHASE_BINS)
        cell = speed * PHASE_BINS + phase
        self.cell[env_ids] = torch.where(stopped, cell, -1)
        self.switch_step[env_ids] = self._env.common_step_counter
        self.counts[0].scatter_add_(0, cell, stopped.long())

    def planar_speed(self) -> torch.Tensor:
        return torch.linalg.vector_norm(self.robot.data.data.qvel[:, self.planar_addresses], dim=1)

    def _update_metrics(self) -> None:
        super()._update_metrics()
        age = self._env.common_step_counter - self.switch_step
        active = (self.cell >= 0) & (age > 0)
        exceeded = active & (self.planar_speed() >= PLANAR_LIMIT)
        cell = self.cell.clamp_min(0)
        events = torch.stack((active & (age == TWO_SECONDS), active & (age == FOUR_SECONDS), exceeded,
                              exceeded & (age > TWO_SECONDS)))
        self.counts[1:].scatter_add_(1, cell.expand(len(COUNTS) - 1, -1), events.long())
        self.last_violation.scatter_reduce_(0, cell, torch.where(exceeded, age, 0), reduce="amax")

    def response_report(self) -> dict[str, list[int]]:
        return {**dict(zip(COUNTS, self.counts.tolist(), strict=True)),
                "last_violation_ticks_max": self.last_violation.tolist()}


@dataclass(kw_only=True)
class StopResponseCommandCfg(StopExposureCommandCfg):
    telemetry_protocol: str = "stop-response-v1"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.moving_stop_probability != BASE_STOP_PROBABILITY or self.telemetry_protocol != "stop-response-v1":
            raise ValueError("Use the matched 20% sampler and stop-response-v1 telemetry.")

    def build(self, env: ManagerBasedRlEnv) -> StopResponseCommand:
        return StopResponseCommand(self, env)


def stop_planar_margin(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    command = env.command_manager.get_term(command_name)
    if not isinstance(command, StopResponseCommand):
        raise ValueError("Stop margin requires the matched response command term.")
    active = (command.cell >= 0) & (env.common_step_counter > command.switch_step)
    quiet_error = ((command.planar_speed() - MARGIN_START) / MARGIN_WIDTH).clamp(0, 1).square()
    return torch.where(active, quiet_error, 0)
