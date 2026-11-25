"""Checks for the nominal controller and its paired preview experiment."""

import json
import subprocess
import sys
import unittest
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from humanoid_learning.baseline import run_baseline
from humanoid_learning.cli import main
from humanoid_learning.control import NominalJointPD
from humanoid_learning.model import DEFAULT_ASSET_DIR, PREVIEW_XML, load_model
from humanoid_learning.simulation import Simulation


class NominalPDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = load_model(DEFAULT_ASSET_DIR / PREVIEW_XML)

    def setUp(self) -> None:
        self.simulation = Simulation(self.model)
        self.controller = NominalJointPD(self.simulation)

    def test_home_reset_preserves_free_root_and_clears_inputs(self) -> None:
        data = self.simulation.data
        self.simulation.set_joint_torque("left_knee_joint", 20)
        self.simulation.push_pelvis([25, 0, 0], 5)
        self.simulation.step()
        self.controller.reset_home()
        np.testing.assert_array_equal(data.qpos[:7], self.model.qpos0[:7])
        self.assertEqual(data.time, 0.0)
        self.assertEqual(data.qpos[self.model.joint("left_knee_joint").qposadr[0]], 0.30)
        self.assertEqual(data.qpos[self.model.joint("right_shoulder_roll_joint").qposadr[0]], -0.18)
        self.assertFalse(data.qvel.any())
        self.assertEqual(self.controller.apply(), 0)
        self.assertFalse(data.ctrl.any())
        self.simulation.step()
        self.assertFalse(data.xfrc_applied.any())
        self.assertNotEqual(data.qpos[2], self.model.qpos0[2])

    def test_pd_signs_formula_and_asymmetric_motor_caps(self) -> None:
        self.controller.reset_home()
        data = self.simulation.data
        knee = self.model.joint("left_knee_joint")
        data.qpos[knee.qposadr[0]] -= 0.1
        data.qvel[knee.dofadr[0]] = 0.5
        for side, speed in (("left", 100.0), ("right", -100.0)):
            ankle = self.model.joint(f"{side}_ankle_pitch_joint")
            data.qvel[ankle.dofadr[0]] = speed
        self.assertEqual(self.controller.apply(), 2)
        motors = self.simulation.motors
        self.assertAlmostEqual(
            data.ctrl[motors["left_knee_joint"]], 99.09842777666111 * 0.1 - 6.308801853496639 * 0.5
        )
        self.assertEqual(data.ctrl[motors["left_ankle_pitch_joint"]], -50.0)
        self.assertEqual(data.ctrl[motors["right_ankle_pitch_joint"]], 25.0)


class BaselineTests(unittest.TestCase):
    def test_rejects_unpinned_scene(self) -> None:
        with TemporaryDirectory() as directory:
            scene = Path(directory) / PREVIEW_XML
            scene.write_text("<mujoco/>")
            with self.assertRaisesRegex(ValueError, "requires the pinned scene"):
                run_baseline(scene)

    def test_headless_cli_reports_matched_trials(self) -> None:
        run = subprocess.run(
            [sys.executable, "-m", "humanoid_learning", "baseline"],
            capture_output=True,
            text=True,
            check=True,
        )
        report = json.loads(run.stdout)
        self.assertFalse(report["policy_compatible"])
        self.assertEqual(len(report["joints"]), 29)
        self.assertEqual(report["physics_timestep_s"], 0.002)
        self.assertEqual(report["push"]["impulse_world_ns"], [2.5, 0.0, 0.0])
        trials = report["trials"]
        self.assertEqual(set(trials), {"passive_gravity", "passive_push", "pd_gravity", "pd_push"})
        for trial in trials.values():
            self.assertAlmostEqual(trial["duration_s"], 5.0)
            self.assertGreater(trial["fall_time_s"], report["push"]["start_s"])
            self.assertGreater(trial["first_loaded_nonfoot_floor_contact_s"], 0)
            self.assertTrue(all(0 < seconds <= 5 for seconds in trial["loaded_floor_contact_time_s_by_foot"].values()))
        tracking = "joint_rms_error_pre_push_window_rad"
        for mode in ("passive", "pd"):
            gravity, push = trials[f"{mode}_gravity"], trials[f"{mode}_push"]
            self.assertEqual(gravity[tracking], push[tracking])
            self.assertNotEqual(gravity["fall_time_s"], push["fall_time_s"])
        self.assertLess(trials["pd_gravity"][tracking], trials["passive_gravity"][tracking])

    def test_pd_viewer_steps_and_resets_with_nominal_controller(self) -> None:
        def exercise_viewer(
            simulation: Simulation, reset: Callable[[], None], step: Callable[[], None]
        ) -> None:
            data = simulation.data
            knee_address = simulation.model.joint("left_knee_joint").qposadr[0]
            self.assertEqual(data.qpos[knee_address], 0.30)
            self.assertFalse(data.ctrl.any())
            for _ in range(10):
                step()
            self.assertAlmostEqual(data.time, 0.02)
            self.assertTrue(data.ctrl.any())
            reset()
            self.assertEqual(data.qpos[knee_address], 0.30)
            self.assertEqual(data.time, 0.0)
            self.assertFalse(data.ctrl.any())

        with patch("humanoid_learning.viewer.launch_viewer", side_effect=exercise_viewer) as launch:
            self.assertEqual(main(["simulate", "--viewer", "--pd"]), 0)
            launch.assert_called_once()
