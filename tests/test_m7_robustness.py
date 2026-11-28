from collections import Counter
from hashlib import sha256
from pathlib import Path
from sys import path
import unittest
from unittest.mock import Mock

import numpy as np

from humanoid_learning.native_policy import DEFAULT_BUNDLE, PHYSICS_DT
from humanoid_learning.standing_eval import PUSH_FORCE_N

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
path.insert(0, str(EXPERIMENTS))
from g1_m7_physics import PhysicsAudit, velocity_before_audit_sample
from g1_m7_robustness import LEVELS, MODES, RobustnessRun, bank_payload, cases
path.remove(str(EXPERIMENTS))


class FrozenBankTests(unittest.TestCase):
    def test_frozen_bank_has_distinct_cases_and_fixed_bytes(self) -> None:
        self.assertEqual(sha256(bank_payload()).hexdigest(),
                         "6d4faf92e2b81addddf82ed909505e8e78bfe1d1cad43188b4802dadaf98faef")
        self.assertEqual(Counter(case.mode for case, _ in cases()), {mode: 20 for mode in MODES})
        self.assertEqual(len({seed for _, seed in cases()}), 100)


@unittest.skipUnless((DEFAULT_BUNDLE / "manifest.json").is_file(), "requires the nominal reference bundle")
class RobustnessRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        actor = Mock()
        actor.run.return_value = [np.zeros((1, 29), dtype=np.float32)]
        cls.playback = RobustnessRun(DEFAULT_BUNDLE, actor)
        cls.playback.configure()

    def test_prepare_restores_nominal_model_and_state(self) -> None:
        run = self.playback
        episode, seed = cases()[0]
        self.assertIsNone(run.prepare(episode, seed, 0, "nominal"))
        qpos, qvel = run.data.qpos.copy(), run.data.qvel.copy()
        limits, home, scale = run.model.actuator_forcerange.copy(), run.home.copy(), run.scale.copy()
        combined_push = run.prepare(episode, seed, 0, "combined")
        self.assertAlmostEqual(np.linalg.norm(combined_push), PUSH_FORCE_N)
        np.testing.assert_allclose(run.model.body_mass[run.robot_bodies], run.mass * LEVELS["mass_inertia_scale"][0])
        np.testing.assert_allclose(run.model.actuator_gainprm[:, 0], run.gain * LEVELS["pd_gain_scale"][0])
        np.testing.assert_allclose(run.model.geom_friction[run.foot_geoms, 0], run.friction * LEVELS["foot_friction_scale"][0])
        self.assertFalse(np.array_equal(run.data.qpos, qpos))
        self.assertFalse(np.array_equal(run.data.qvel, qvel))
        self.assertIsNotNone(run.sensor_bias)
        self.assertIsNone(run.prepare(episode, seed, 0, "nominal"))
        np.testing.assert_array_equal(run.data.qpos, qpos)
        np.testing.assert_array_equal(run.data.qvel, qvel)
        np.testing.assert_array_equal(run.model.body_inertia[run.robot_bodies], run.inertia)
        np.testing.assert_array_equal(run.model.actuator_biasprm[:, 1:3], run.bias)
        np.testing.assert_array_equal(run.model.geom_friction[run.foot_geoms, 0], run.friction)
        np.testing.assert_array_equal(run.model.actuator_forcerange, limits)
        np.testing.assert_array_equal(run.home, home)
        np.testing.assert_array_equal(run.scale, scale)
        self.assertIsNone(run.sensor_bias)

    def test_audit_counts_out_of_bounds_force_and_mechanical_work(self) -> None:
        run = self.playback
        run.prepare(*cases()[0], 0, "nominal")
        audit = PhysicsAudit(run)
        for _ in range(8):
            velocity = velocity_before_audit_sample(run)
            run.step()
            audit.sample(velocity)
        result = audit.report()
        self.assertTrue(result["finite"])
        self.assertEqual(result["actuator_samples"], 8 * 29)
        self.assertEqual(result["force_violations"], 0)
        self.assertGreater(result["work_magnitude_j"], 0)
        replaced_work = abs(audit.force[0, 0] * audit.velocity[0, 0]) * PHYSICS_DT
        work = result["work_magnitude_j"] - replaced_work
        audit.force[0, 0] = audit.force_limits[0, 1] + 1
        audit.velocity[0, 0] = 1
        result = audit.report()
        self.assertEqual(result["force_violations"], 1)
        self.assertAlmostEqual(result["work_magnitude_j"], work + audit.force[0, 0] * PHYSICS_DT)
