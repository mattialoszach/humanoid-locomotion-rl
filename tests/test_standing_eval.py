import unittest
from math import cos, radians, sin
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from humanoid_learning.native_policy import DECIMATION, PHYSICS_DT, NativePolicyRun
from humanoid_learning.standing_eval import (
    PUSH_RELEASE_STEP,
    PUSH_START_STEP,
    QUIET_SAMPLES,
    QUIET_SPEED_MPS,
    QUIET_YAW_RADPS,
    MotionSample,
    StandingTrial,
    measure_standing,
    quiet_onset_steps,
    quiet_window,
    recovery_delay,
)


class StandingMetricsTests(unittest.TestCase):
    def test_quiet_window_requires_every_sample_and_uses_strict_thresholds(self) -> None:
        quiet = [MotionSample(step * DECIMATION, 0.01, 0.0) for step in range(QUIET_SAMPLES)]
        self.assertTrue(quiet_window(quiet))
        self.assertFalse(quiet_window(quiet[1:]))
        for speed, yaw in ((QUIET_SPEED_MPS, 0.0), (0.0, QUIET_YAW_RADPS)):
            self.assertFalse(quiet_window(quiet[:-1] + [MotionSample(quiet[-1].substep, speed, yaw)]))

    def test_recovery_requires_two_seconds_after_release_and_includes_deadline(self) -> None:
        def timeline(delay_ticks: int) -> list[MotionSample]:
            return [MotionSample(PUSH_RELEASE_STEP + tick * DECIMATION, 0.2 if 0 < tick < delay_ticks else 0.0, 0.0)
                    for tick in range(-QUIET_SAMPLES, delay_ticks + QUIET_SAMPLES)]

        self.assertEqual(recovery_delay(timeline(1)), 0.02)
        self.assertEqual(recovery_delay(timeline(QUIET_SAMPLES)), 2.0)
        self.assertIsNone(recovery_delay(timeline(QUIET_SAMPLES + 1)))
        self.assertIsNone(recovery_delay(timeline(1)[:-1]))

    def test_quiet_onset_cannot_bridge_a_missing_sample(self) -> None:
        timeline = [MotionSample(step * DECIMATION, 0.0, 0.0) for step in range(1, QUIET_SAMPLES + 2)]
        del timeline[9]
        self.assertIsNone(quiet_onset_steps(timeline, after_step=0))

    def stand(self, *, fall_step: int | None = None) -> tuple[Mock, list[int]]:
        run = Mock(spec=NativePolicyRun)
        run.initial_qpos = np.array([0.0, 0.0, 0.8, cos(radians(15)), sin(radians(15)), 0.0, 0.0])
        run.data = SimpleNamespace(qpos=run.initial_qpos.copy(), qvel=np.array([0.03, 0.04, 0.0, 0.0, 0.2, 0.0]),
                                   xfrc_applied=np.zeros((2, 6)))
        run.pelvis_id = 1
        run.substep = 0
        run.stop_reason = None
        run.peak_tilt_deg = 30.0
        forced_steps: list[int] = []

        def step() -> None:
            if np.any(run.data.xfrc_applied):
                np.testing.assert_allclose(run.data.xfrc_applied[1], (0, 30, 0, 0, 0, 0), atol=1e-12)
                np.testing.assert_array_equal(run.data.xfrc_applied[0], np.zeros(6))
                forced_steps.append(run.substep)
            run.substep += 1
            if run.substep == fall_step:
                run.data.qpos[2] = 0.49
            if run.substep == round(20 / PHYSICS_DT):
                run.stop_reason = "duration_reached"

        run.step.side_effect = step
        run.finished.side_effect = lambda: run.stop_reason is not None
        return run, forced_steps

    def test_push_lasts_twenty_substeps_and_metrics_use_world_frame(self) -> None:
        run, forced_steps = self.stand()
        score = measure_standing(run, StandingTrial(20, push_heading_deg=90))
        run.reset_stand.assert_called_once_with(seconds=20)
        self.assertEqual(forced_steps, list(range(PUSH_START_STEP, PUSH_RELEASE_STEP)))
        self.assertTrue(score["passed"])
        self.assertEqual(score["recovery_s_after_release"], 0.02)
        self.assertAlmostEqual(score["final_window_peak_planar_speed_mps"], 0.05)
        self.assertAlmostEqual(score["final_window_peak_yaw_speed_radps"], 0.10)
        self.assertFalse(np.any(run.data.xfrc_applied))

    def test_height_fall_stops_without_reset_and_clears_active_push(self) -> None:
        run, forced_steps = self.stand(fall_step=PUSH_START_STEP + 1)
        score = measure_standing(run, StandingTrial(20, push_heading_deg=90))
        run.reset_stand.assert_called_once_with(seconds=20)
        self.assertFalse(score["passed"])
        self.assertEqual(score["fall"], "height_limit")
        self.assertEqual(score["elapsed_s"], (PUSH_START_STEP + 1) * PHYSICS_DT)
        self.assertEqual(forced_steps, [PUSH_START_STEP])
        self.assertFalse(np.any(run.data.xfrc_applied))
