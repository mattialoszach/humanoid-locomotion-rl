"""Regression and integration checks for the pinned upstream G1 scenes."""

import json
import subprocess
import sys
import unittest

import numpy as np

from humanoid_learning.model import (
    DEFAULT_ASSET_DIR,
    PREVIEW_XML,
    TRAINING_XML,
    compare_training_xml,
    joint_description,
    load_model,
    motor_map,
)
from humanoid_learning.simulation import Simulation


class G1SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = load_model(DEFAULT_ASSET_DIR / PREVIEW_XML)

    def setUp(self) -> None:
        self.simulation = Simulation(self.model)

    def test_dimensions_and_joint_addressing(self) -> None:
        self.assertEqual((self.model.nq, self.model.nv, self.model.nu), (36, 35, 29))
        self.assertEqual(self.model.joint(0).name, "floating_base_joint")
        motors = motor_map(self.model)
        for name, expected in {
            "left_hip_pitch_joint": (7, 6, 0),
            "left_knee_joint": (10, 9, 3),
            "right_wrist_yaw_joint": (35, 34, 28),
        }.items():
            info = joint_description(self.model, name, motors[name])
            self.assertEqual((info["qpos_address"], info["qvel_address"], info["ctrl_index"]), expected)
        self.assertEqual(set(motors), {self.model.joint(index).name for index in range(1, 30)})

    def test_raw_training_structure_matches_but_scene_is_not_policy_compatible(self) -> None:
        training = load_model(DEFAULT_ASSET_DIR / TRAINING_XML)
        report = compare_training_xml(self.model, training)
        self.assertTrue(all(report["shared_structure"].values()), report)
        self.assertEqual(report["preview_vs_raw"]["actuator_count"], [29, 0])
        self.assertEqual(report["preview_vs_raw"]["geom_count"], [72, 68])
        self.assertFalse(report["policy_compatible"])

    def test_torque_uses_actual_per_motor_limits_and_resets(self) -> None:
        self.simulation.set_joint_torque("left_ankle_pitch_joint", 30)
        with self.assertRaisesRegex(ValueError, "Torque for right_ankle_pitch_joint"):
            self.simulation.set_joint_torque("right_ankle_pitch_joint", 30)
        with self.assertRaises(ValueError):
            self.simulation.set_joint_torque("left_ankle_pitch_joint", float("nan"))
        self.simulation.step()
        joint = self.simulation.snapshot("left_ankle_pitch_joint")["joints"]["left_ankle_pitch_joint"]
        self.assertEqual(joint["ctrl_nm"], 30)
        self.assertEqual(joint["total_actuator_torque_nm"], 30)
        self.simulation.reset()
        self.assertFalse(self.simulation.data.ctrl.any())
        self.assertFalse(self.simulation.data.qvel.any())
        np.testing.assert_array_equal(self.simulation.data.qpos, self.model.qpos0)
        self.assertEqual(self.simulation.data.time, 0)

    def test_push_changes_motion_and_is_cleared_after_duration(self) -> None:
        unforced = Simulation(self.model)
        self.simulation.push_pelvis([25, 0, 0], 2)
        self.simulation.step()
        self.assertEqual(self.simulation.data.xfrc_applied[self.simulation.pelvis_id, 0], 25)
        self.simulation.step()
        for _ in range(2):
            unforced.step()
        self.assertFalse(self.simulation.data.xfrc_applied.any())
        self.assertGreater(self.simulation.data.qvel[0], unforced.data.qvel[0])
        self.simulation.push_pelvis([25, 0, 0], 2)
        self.simulation.reset()
        self.simulation.step()
        self.assertFalse(self.simulation.data.xfrc_applied.any())

    def test_open_loop_contact_smoke(self) -> None:
        for _ in range(2500):
            self.simulation.step()
        snapshot = self.simulation.snapshot()
        self.assertAlmostEqual(snapshot["time_s"], 5.0)
        self.assertEqual(len(snapshot["joints"]), 29)
        self.assertTrue(any(
            "floor" in contact["geom_names"] and contact["force_contact_n"][0] > 0
            for contact in snapshot["contacts"]
        ))

    def test_cli_emits_filtered_json_and_handles_missing_assets(self) -> None:
        cli = [sys.executable, "-m", "humanoid_learning"]
        run = subprocess.run(
            [*cli, "simulate", "--steps", "10", "--joint", "left_knee_joint", "--torque", "5"],
            capture_output=True,
            text=True,
            check=True,
        )
        state = json.loads(run.stdout)
        self.assertAlmostEqual(state["time_s"], 0.02)
        self.assertEqual(list(state["joints"]), ["left_knee_joint"])
        self.assertEqual(state["joints"]["left_knee_joint"]["ctrl_nm"], 5.0)
        missing = subprocess.run(
            [*cli, "inspect", "--assets", str(DEFAULT_ASSET_DIR / "does-not-exist")],
            capture_output=True,
            text=True,
        )
        self.assertEqual(missing.returncode, 1)
        self.assertIn("Fetch the pinned assets", missing.stderr)
