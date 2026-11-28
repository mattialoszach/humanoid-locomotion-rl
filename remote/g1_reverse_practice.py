"""Schedule and measure low-speed walking-to-zero practice on CPU or Linux."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Literal

import torch

from g1_stop_cohort import PHASE_WIDTH, StopCohortCommand, StopCohortCommandCfg
from g1_stop_exposure import MIN_FORWARD_SPEED_MPS
from g1_stop_response import FOUR_SECONDS, PHASE_BINS, PHASE_TICKS, PLANAR_LIMIT, TWO_SECONDS

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

PRACTICE_COUNTS = ("practice_starts", "practice_completed_2s", "practice_completed_4s", "practice_late_planar_ticks")
BRAKING_COST = "reverse_braking"
BRAKING_WEIGHT = -2.0
DENSE_LANES = 30
LOW_ENTRY_SPEED_MPS = 0.05
LOW_ENTRY_COUNTS = "practice_low_entry_starts"


class ReversePracticeCommand(StopCohortCommand):
    cfg: ReversePracticeCfg

    def __init__(self, cfg: ReversePracticeCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        self.direction = cfg.practice_direction
        if cfg.extra_practice_lanes:
            spare = (~self.cohort).nonzero().flatten()[:cfg.extra_practice_lanes]
            if len(spare) != cfg.extra_practice_lanes:
                raise ValueError("Not enough unscheduled worlds for the extra reverse lanes.")
            self.cohort[spare] = True
            self.cohort_cell[spare] = torch.arange(len(spare), device=self.device) % PHASE_BINS
        self.practice = self.cohort & (self.cohort_cell < PHASE_BINS)
        self.practice_switch = torch.full_like(self.switch_step, -1)
        self.practice_phase = torch.zeros_like(self.switch_step)
        self.practice_counts = torch.zeros((len(PRACTICE_COUNTS), PHASE_BINS), dtype=torch.int64, device=self.device)
        self.low_entries = torch.zeros_like(self.practice_counts[0]) if cfg.practice_speed_floor_mps < MIN_FORWARD_SPEED_MPS else None

    def _training_sample(self, env_ids: torch.Tensor, at_reset: torch.Tensor, standing: torch.Tensor) -> torch.Tensor:
        standing = super()._training_sample(env_ids, at_reset, standing)
        forward = self.vel_command_b[env_ids, 0]
        low_speed_draw = (forward - 0.205) / 0.19
        practice_speed = self.direction * (0.21 + 0.11 * low_speed_draw)
        self.vel_command_b[env_ids, 0] = torch.where(self.practice[env_ids] & ~standing, practice_speed, forward)
        return standing

    def _record_resample(
        self, env_ids: torch.Tensor, previous_forward: torch.Tensor, eligible: torch.Tensor,
        stopped: torch.Tensor, standing_reset: torch.Tensor,
    ) -> None:
        super()._record_resample(env_ids, previous_forward, eligible, stopped, standing_reset)
        signed_speed = self.direction * self.robot.data.root_link_lin_vel_b[env_ids, 0]
        started = (self.practice[env_ids] & (self.command_counter[env_ids] > 0) & self.is_standing_env[env_ids]
                   & (self.direction * previous_forward > 0) & (signed_speed >= self.cfg.practice_speed_floor_mps))
        phase = self._env.episode_length_buf[env_ids] % PHASE_TICKS // PHASE_WIDTH
        self.practice_phase[env_ids] = phase
        self.practice_switch[env_ids] = torch.where(started, self._env.common_step_counter, -1)
        self.practice_counts[0].scatter_add_(0, phase, started.long())
        if self.low_entries is not None:
            self.low_entries.scatter_add_(0, phase, (started & (signed_speed < MIN_FORWARD_SPEED_MPS)).long())

    def _update_metrics(self) -> None:
        super()._update_metrics()
        age = self._env.common_step_counter - self.practice_switch
        active = self.practice_switch >= 0
        events = torch.stack((active & (age == TWO_SECONDS), active & (age == FOUR_SECONDS),
                              active & (age > TWO_SECONDS) & (self.planar_speed() >= PLANAR_LIMIT)))
        self.practice_counts[1:].scatter_add_(1, self.practice_phase.expand(len(PRACTICE_COUNTS) - 1, -1), events.long())

    def response_report(self) -> dict[str, list[int]]:
        report = {**super().response_report(), **dict(zip(PRACTICE_COUNTS, self.practice_counts.tolist(), strict=True))}
        if self.low_entries is not None:
            report[LOW_ENTRY_COUNTS] = self.low_entries.tolist()
        return report


@dataclass(kw_only=True)
class ReversePracticeCfg(StopCohortCommandCfg):
    practice_direction: Literal[-1, 1]
    extra_practice_lanes: int = 0
    practice_speed_floor_mps: float = MIN_FORWARD_SPEED_MPS

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.practice_direction not in (-1, 1):
            raise ValueError("Practice direction must be +1 for the control or -1 for reverse.")
        if self.extra_practice_lanes not in (0, DENSE_LANES) or (self.extra_practice_lanes and self.practice_direction != -1):
            raise ValueError("Only the balanced reverse schedule supports extra practice lanes.")
        if self.practice_speed_floor_mps != MIN_FORWARD_SPEED_MPS and (
            self.practice_speed_floor_mps != LOW_ENTRY_SPEED_MPS or self.extra_practice_lanes != DENSE_LANES
        ):
            raise ValueError("The lower braking cutoff requires the dense reverse schedule.")

    @classmethod
    def from_cohort(
        cls, source: StopCohortCommandCfg, direction: Literal[-1, 1], *, extra_lanes: int = 0,
        speed_floor_mps: float = MIN_FORWARD_SPEED_MPS,
    ) -> ReversePracticeCfg:
        if type(source) is not StopCohortCommandCfg:
            raise ValueError("Expected the existing phase-grid cohort configuration.")
        return cls(**{field.name: getattr(source, field.name) for field in fields(source)},
                   practice_direction=direction, extra_practice_lanes=extra_lanes, practice_speed_floor_mps=speed_floor_mps)

    def build(self, env: ManagerBasedRlEnv) -> ReversePracticeCommand:
        return ReversePracticeCommand(self, env)


def reverse_braking_cost(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    command = env.command_manager.get_term(command_name)
    if not isinstance(command, ReversePracticeCommand) or command.direction != -1:
        raise ValueError("Reverse braking requires the reverse practice schedule.")
    age = env.common_step_counter - command.practice_switch
    active = (command.practice_switch >= 0) & (age > 0)
    squared_speed = command.planar_speed().square()
    margin_cost = squared_speed / (squared_speed + PLANAR_LIMIT**2)
    return torch.where(active, margin_cost * (1 - (age - 1) / FOUR_SECONDS).clamp(0, 1), 0)
