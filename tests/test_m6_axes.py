import unittest
from math import sqrt
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from experiments.g1_m6_axes import ACTIVE_SAMPLES, SWITCH_TICKS, TRIAL_SECONDS, AxisCase, AxisRun, measure, signed_speed
from humanoid_learning.native_policy import DECIMATION, PHYSICS_DT, POLICY_DT


class AxisProtocolTests(unittest.TestCase):
    def test_active_tracking_uses_signed_pelvis_axes(self) -> None:
        run = Mock(spec=AxisRun)
        run.data = SimpleNamespace(qpos=np.array([0, 0, 0.8, sqrt(0.5), 0, 0, sqrt(0.5)]),
                                   qvel=np.array([0.3, -0.2, 0.0, 0.0, 0.0, -0.5]))
        rotation = np.empty(9)
        self.assertAlmostEqual(signed_speed(run, "reverse", rotation), -0.2)
        self.assertAlmostEqual(signed_speed(run, "lateral", rotation), -0.3)
        self.assertEqual(signed_speed(run, "turn", rotation), -0.5)

    def test_late_planar_stop_fails_even_with_full_tracking_and_quiet_tail(self) -> None:
        case = AxisCase("reverse", -0.25, SWITCH_TICKS[0])
        run = Mock(spec=AxisRun)
        run.data = SimpleNamespace(qpos=np.array([0, 0, 0.8, 1, 0, 0, 0], dtype=float), qvel=np.zeros(6))
        run.substep = 0
        run.stop_reason = None
        run.peak_tilt_deg = 0.0
        switch_step = case.switch_tick * DECIMATION

        def step() -> None:
            if run.substep < switch_step:
                run.stop_walking.assert_not_called()
                run.data.qvel[0] = case.value
            else:
                run.stop_walking.assert_called_once_with()
                run.data.qvel[0] = -0.10 if run.substep < switch_step + round(2.1 / PHYSICS_DT) else 0.0
            run.substep += 1
            if run.substep == round(TRIAL_SECONDS / PHYSICS_DT):
                run.stop_reason = "duration_reached"

        run.step.side_effect = step
        run.finished.side_effect = lambda: run.stop_reason is not None
        result = measure(run, case)
        self.assertEqual(result["active_samples"], ACTIVE_SAMPLES)
        self.assertEqual(result["active_rmse"], 0.0)
        self.assertAlmostEqual(result["quiet_onset_s"], 2.1 + POLICY_DT)
        self.assertEqual(result["late_planar_ticks"], 5)
        self.assertEqual(result["late_yaw_ticks"], 0)
        self.assertEqual(result["failures"], ["did not settle by deadline"])
