import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from humanoid_learning.native_policy import PHYSICS_DT, NativePolicyRun
from humanoid_learning.policy_eval import FORWARD_COMMANDS_MPS, TRIAL_SECONDS
from humanoid_learning.stopping_eval import SWITCH_TIMES_S, measure_forward_stop, measure_stop, score_suite


class StoppingMetricsTests(unittest.TestCase):
    def mock_run(self, switch_s: float, *, fall: bool = False) -> Mock:
        run = Mock(spec=NativePolicyRun)
        run.data = SimpleNamespace(qpos=np.array([0, 0, 0.8, 1, 0, 0, 0], dtype=float), qvel=np.zeros(6))
        run.substep = 0
        run.stop_reason = None
        run.peak_tilt_deg = 0.0
        switch_step = round(switch_s / PHYSICS_DT)

        def step() -> None:
            if run.substep < switch_step:
                run.stop_walking.assert_not_called()
                run.data.qvel[0] = 0.5
            else:
                run.stop_walking.assert_called_once_with()
                run.data.qvel[0] = 0.05
            run.data.qpos[0] += run.data.qvel[0] * PHYSICS_DT
            run.substep += 1
            if fall and run.substep == switch_step + 1:
                run.data.qpos[2] = 0.49
            if run.substep == round(TRIAL_SECONDS / PHYSICS_DT):
                run.stop_reason = "duration_reached"

        run.step.side_effect = step
        run.finished.side_effect = lambda: run.stop_reason is not None
        return run

    def test_switch_sample_belongs_to_walking_and_quiet_window_starts_after_switch(self) -> None:
        run = self.mock_run(4.6)
        score = measure_stop(run, 0.5, 4.6)
        run.reset.assert_called_once_with(seconds=10, forward_mps=0.5)
        run.reset_stand.assert_not_called()
        self.assertEqual(score["pre_stop_speed_samples"], 130)
        self.assertEqual(score["pre_stop_forward_rmse_mps"], 0.0)
        self.assertEqual(score["quiet_onset_s_after_switch"], 0.02)
        self.assertTrue(score["final_quiet"])
        self.assertAlmostEqual(score["peak_post_switch_displacement_m"], 0.27)

    def test_height_fall_stops_at_first_physics_substep_after_switch(self) -> None:
        run = self.mock_run(5.0, fall=True)
        score = measure_stop(run, 0.5, 5.0)
        self.assertEqual(score["fall"], "height_limit")
        self.assertAlmostEqual(score["elapsed_s"], 5.005)
        self.assertFalse(score["final_quiet"])
        self.assertIsNone(score["quiet_onset_s_after_switch"])

    def test_holdout_switch_preserves_frozen_gate_and_tick_alignment(self) -> None:
        run = self.mock_run(4.7)
        with self.assertRaisesRegex(ValueError, "frozen"):
            measure_stop(run, 0.5, 4.7)
        with self.assertRaisesRegex(ValueError, "policy tick"):
            measure_forward_stop(run, 0.5, 4.71)
        for switch_s in (2.0, 8.02, float("nan")):
            with self.subTest(switch_s=switch_s), self.assertRaisesRegex(ValueError, "window"):
                measure_forward_stop(run, 0.5, switch_s)
        run.reset.assert_not_called()
        score = measure_forward_stop(run, 0.5, 4.7)
        self.assertEqual(score["pre_stop_speed_samples"], 135)
        self.assertEqual(score["quiet_onset_s_after_switch"], 0.02)

    def test_gate_requires_every_schedule_to_walk_settle_on_time_and_stay_quiet(self) -> None:
        template = measure_stop(self.mock_run(5.0), 0.5, 5.0)
        scores = [{**template, "command_forward_mps": speed, "switch_s": switch_s,
                   "pre_stop_speed_samples": round((switch_s - 2.0) / 0.02),
                   "pre_stop_forward_rmse_mps": 0.03, "quiet_onset_s_after_switch": 2.0}
                  for speed in FORWARD_COMMANDS_MPS for switch_s in SWITCH_TIMES_S]
        reference = [{**score, "quiet_onset_s_after_switch": None, "final_quiet": False} for score in scores]
        _, passed = score_suite(scores, reference, "digest")
        self.assertTrue(passed)
        for change in (
            {"pre_stop_forward_rmse_mps": 0.081}, {"quiet_onset_s_after_switch": 2.02}, {"final_quiet": False},
            {"pre_stop_speed_samples": 129},
        ):
            with self.subTest(change=change):
                report, passed = score_suite([{**scores[0], **change}, *scores[1:]], reference, "digest")
                self.assertFalse(passed)
                self.assertEqual(report["passes"], 8)
