import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from experiments.g1_m6_restart import SCHEDULE, TRIAL_SECONDS, measure, score
from humanoid_learning.native_policy import DECIMATION, PHYSICS_DT, NativePolicyRun


class RestartProtocolTests(unittest.TestCase):
    def test_samples_use_the_active_command_at_each_handoff(self) -> None:
        case = SCHEDULE[1]
        run = Mock(spec=NativePolicyRun)
        run.data = SimpleNamespace(qpos=np.array([0, 0, 0.8, 1, 0, 0, 0], dtype=float), qvel=np.zeros(6))
        run.substep = 0
        run.stop_reason = None
        run.peak_tilt_deg = 0.0

        def step() -> None:
            if run.substep < case.stop_tick * DECIMATION:
                run.stop_walking.assert_not_called()
                run.data.qvel[0] = case.forward_mps
            elif run.substep < case.restart_tick * DECIMATION:
                run.stop_walking.assert_called_once_with()
                run.restart_walking.assert_not_called()
                run.data.qvel[0] = 0.0
            else:
                run.restart_walking.assert_called_once_with(case.restart_mps)
                run.data.qvel[0] = case.restart_mps
            run.substep += 1
            if run.substep == round(TRIAL_SECONDS / PHYSICS_DT):
                run.stop_reason = "duration_reached"

        run.step.side_effect = step
        run.finished.side_effect = lambda: run.stop_reason is not None
        result = measure(run, case)
        self.assertEqual((case.forward_mps, case.restart_mps), (0.25, 0.50))
        self.assertEqual(result.tracking_samples, (130, 195))
        self.assertEqual(result.forward_rmse_mps, (0.0, 0.0))
        self.assertEqual(result.quiet_onset_s, 0.02)
        self.assertTrue(result.pre_restart_quiet)
        self.assertTrue(score(case, result, result)["passed"])
        for change in ({"quiet_onset_s": 2.02}, {"pre_restart_quiet": False}, {"forward_rmse_mps": (0.0, 0.051)},
                       {"tracking_samples": (130, 194)}, {"stop_reason": "height_limit"}):
            with self.subTest(change=change):
                self.assertFalse(score(case, replace(result, **change), result)["passed"])
