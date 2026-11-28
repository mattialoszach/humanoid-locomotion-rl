"""Practice forward-to-zero stops in a balanced subset of training worlds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from g1_stop_response import (
    CELLS, FOUR_SECONDS, PHASE_BINS, PHASE_TICKS, TWO_SECONDS, StopResponseCommand, StopResponseCommandCfg,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

COHORT_PROTOCOL = "phase-grid-v1"
COHORT_COUNTS = ("cohort_attempts", "cohort_starts", "cohort_completed_2s", "cohort_completed_4s")
PHASE_WIDTH = PHASE_TICKS // PHASE_BINS


class StopCohortCommand(StopResponseCommand):
    def __init__(self, cfg: StopCohortCommandCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        ids = torch.arange(self.num_envs, device=self.device)
        self.cohort = ids % 2 == 0
        self.cohort_cell = ids // 2 % CELLS
        self.walking = torch.zeros_like(self.cohort)
        self.target_tick = torch.zeros_like(ids)
        self.cohort_counts = torch.zeros((len(COHORT_COUNTS), CELLS), dtype=torch.int64, device=self.device)
        self.cohort_rng = torch.Generator(device=self.device).manual_seed(env.cfg.seed + 2)

    def compute(self, dt: float) -> None:
        phase = self._env.episode_length_buf % PHASE_TICKS
        wait = self.walking & (self.time_left <= dt) & (phase != self.target_tick)
        self.time_left.copy_(torch.where(wait, 1.5 * dt, self.time_left))
        super().compute(dt)

    def _training_sample(self, env_ids: torch.Tensor, at_reset: torch.Tensor, standing: torch.Tensor) -> torch.Tensor:
        cohort = self.cohort[env_ids]
        stop = cohort & ~at_reset & self.walking[env_ids]
        walking = cohort & ~stop
        self.walking[env_ids] = walking
        cell = self.cohort_cell[env_ids]
        speed, duration, phase = torch.rand((3, len(env_ids)), device=self.device, generator=self.cohort_rng)
        self.target_tick[env_ids] = cell % PHASE_BINS * PHASE_WIDTH + (phase * PHASE_WIDTH).long()
        forward = 0.205 + 0.20 * (cell // PHASE_BINS) + 0.19 * speed
        self.vel_command_b[env_ids, 0] = torch.where(walking, forward, self.vel_command_b[env_ids, 0])
        hold = torch.where(walking, 3.0 + 2.0 * duration, 4.25 + duration)
        self.time_left[env_ids] = torch.where(cohort, hold, self.time_left[env_ids])
        self.cohort_counts[0].scatter_add_(0, cell, stop.long())
        return torch.where(cohort, stop, standing)

    def _record_resample(
        self, env_ids: torch.Tensor, previous_forward: torch.Tensor, eligible: torch.Tensor,
        stopped: torch.Tensor, standing_reset: torch.Tensor,
    ) -> None:
        super()._record_resample(env_ids, previous_forward, eligible, stopped, standing_reset)
        self.cohort_counts[1].scatter_add_(0, self.cell[env_ids].clamp_min(0), (self.cohort[env_ids] & stopped).long())

    def _update_metrics(self) -> None:
        super()._update_metrics()
        age = self._env.common_step_counter - self.switch_step
        active = self.cohort & (self.cell >= 0)
        self.cohort_counts[2].scatter_add_(0, self.cell.clamp_min(0), (active & (age == TWO_SECONDS)).long())
        self.cohort_counts[3].scatter_add_(0, self.cell.clamp_min(0), (active & (age == FOUR_SECONDS)).long())

    def response_report(self) -> dict[str, list[int]]:
        return {**super().response_report(), **dict(zip(COHORT_COUNTS, self.cohort_counts.tolist(), strict=True))}


@dataclass(kw_only=True)
class StopCohortCommandCfg(StopResponseCommandCfg):
    cohort_protocol: str = COHORT_PROTOCOL

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.cohort_protocol != COHORT_PROTOCOL:
            raise ValueError("Unexpected stop cohort protocol.")

    def build(self, env: ManagerBasedRlEnv) -> StopCohortCommand:
        return StopCohortCommand(self, env)
