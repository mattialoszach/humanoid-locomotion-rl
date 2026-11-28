import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from math import cos, radians, sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from humanoid_learning.cli import main
from humanoid_learning.native_policy import (
    DECIMATION, DEFAULT_BUNDLE, NUMERICAL_WARNINGS, PHYSICS_DT, NativePolicyRun, verified_manifest,
)
from humanoid_learning.official_policy import DEFAULT_POLICY, OBSERVATION_SLICES, load_official_actor
from humanoid_learning.standing_eval import StandingTrial, reset_pose

HAS_REFERENCE = (DEFAULT_BUNDLE / "manifest.json").is_file() and DEFAULT_POLICY.is_file()


class BundleTests(unittest.TestCase):
    def test_missing_reference_explains_setup(self) -> None:
        with TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, "Missing reference bundle"):
            verified_manifest(Path(directory))

    def test_out_of_range_duration_fails_at_parse_time(self) -> None:
        for seconds in (1, 21):
            with self.subTest(seconds=seconds), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main(["policy-run", "--seconds", str(seconds)])
            self.assertEqual(error.exception.code, 2)

    @unittest.skipUnless(HAS_REFERENCE, "requires the nominal reference bundle")
    def test_rejects_changed_scene_before_loading_model(self) -> None:
        with TemporaryDirectory() as directory:
            bundle = Path(directory)
            (bundle / "manifest.json").write_bytes((DEFAULT_BUNDLE / "manifest.json").read_bytes())
            (bundle / "scene.mjb").write_bytes(b"not the resolved scene")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch for scene.mjb"):
                verified_manifest(bundle)


@unittest.skipUnless(HAS_REFERENCE and find_spec("onnxruntime"), "requires CPU actor and nominal reference bundle")
class NativePolicyTests(unittest.TestCase):
    def test_standing_reset_perturbs_only_pelvis_orientation_and_clears_history(self) -> None:
        run = NativePolicyRun(DEFAULT_BUNDLE, load_official_actor(DEFAULT_POLICY))
        run.step()
        run.data.xfrc_applied[run.pelvis_id, 0] = 30
        reset_pose(run, StandingTrial(20, "roll", 3.0))
        self.assertEqual(run.data.time, 0.0)
        self.assertEqual(run.command, (0.0, 0.0, 0.0))
        np.testing.assert_array_equal(run.data.qpos[:3], run.initial_qpos[:3])
        np.testing.assert_array_equal(run.data.qpos[7:], run.initial_qpos[7:])
        np.testing.assert_array_equal(run.data.qvel, run.initial_qvel)
        self.assertAlmostEqual(float(np.dot(run.data.qpos[3:7], run.initial_qpos[3:7])), cos(radians(1.5)))
        self.assertFalse(np.any(run.data.xfrc_applied))
        observation = run.observation(0, run.previous_action)[0]
        for term in ("command", "phase", "actions"):
            start, stop = OBSERVATION_SLICES[term]
            np.testing.assert_array_equal(observation[start:stop], np.zeros(stop - start))
        phase_start, phase_stop = OBSERVATION_SLICES["phase"]
        np.testing.assert_array_equal(run.observation(8, run.previous_action)[0, phase_start:phase_stop], np.zeros(2))
        run.step()
        run.reset_stand(seconds=60)
        np.testing.assert_array_equal(run.data.qpos, run.initial_qpos)
        self.assertEqual(run.substep_limit, 12000)

    def test_cli_verifies_closed_loop_through_foot_contact(self) -> None:
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["policy-run"]), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["policy_steps"], 100)
        self.assertAlmostEqual(report["duration_s"], 2.0)
        self.assertGreater(report["steps_with_foot_contact"], 0)
        self.assertAlmostEqual(report["forward_displacement_m"], 0.8314, delta=0.01)

    def test_live_actor_uses_four_substeps_and_clears_history_on_reset(self) -> None:
        run = NativePolicyRun(DEFAULT_BUNDLE, load_official_actor(DEFAULT_POLICY))
        reset_qpos = run.data.qpos.copy()
        with patch("humanoid_learning.native_policy.actor_action", return_value=np.full(29, 0.2, dtype=np.float32)) as actor:
            for _ in range(4):
                run.step()
                np.testing.assert_array_equal(run.data.ctrl[run.control_ids], run.home + run.scale * run.previous_action)
            actor.assert_called_once()
            run.step()
            self.assertEqual(actor.call_count, 2)
            np.testing.assert_array_equal(actor.call_args.args[1][0, 69:], run.previous_action)
            run.reset()
            self.assertEqual(run.data.time, 0.0)
            np.testing.assert_array_equal(run.data.qpos, reset_qpos)
            run.step()
            np.testing.assert_array_equal(actor.call_args.args[1][0, 69:], np.zeros(29))

    def test_longer_walk_is_reported_separately_from_parity(self) -> None:
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["policy-run", "--seconds", "10"]), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["policy_steps"], 100)
        self.assertAlmostEqual(report["duration_s"], 2.0)
        extended = report["exploratory_rollout"]
        self.assertEqual(extended["elapsed_seconds"], 10.0)
        self.assertEqual(extended["stop_reason"], "duration_reached")
        self.assertGreater(extended["forward_displacement_m"], 4.5)

    def test_stop_command_changes_only_observation_command_and_phase_at_boundary(self) -> None:
        run = NativePolicyRun(DEFAULT_BUNDLE, load_official_actor(DEFAULT_POLICY))
        run.step()
        with self.assertRaisesRegex(ValueError, "policy boundary"):
            run.stop_walking()
        for _ in range(DECIMATION - 1):
            run.step()
        position, velocity, target = run.data.qpos.copy(), run.data.qvel.copy(), run.target.copy()
        before = run.observation(1, run.previous_action).copy()
        run.stop_walking()
        self.assertEqual(run.substep, DECIMATION)
        self.assertAlmostEqual(run.data.time, DECIMATION * PHYSICS_DT)
        np.testing.assert_array_equal(run.data.qpos, position)
        np.testing.assert_array_equal(run.data.qvel, velocity)
        np.testing.assert_array_equal(run.target, target)
        command_start, _ = OBSERVATION_SLICES["command"]
        _, phase_stop = OBSERVATION_SLICES["phase"]
        self.assertTrue(np.any(before[0, command_start:phase_stop]))
        before[0, command_start:phase_stop] = 0.0
        with patch("humanoid_learning.native_policy.actor_action", return_value=run.previous_action) as actor:
            run.step()
        actor.assert_called_once()
        np.testing.assert_array_equal(actor.call_args.args[1], before)

    def test_restart_restores_phase_on_the_existing_clock_without_clearing_state(self) -> None:
        run = NativePolicyRun(DEFAULT_BUNDLE, load_official_actor(DEFAULT_POLICY))
        with self.assertRaisesRegex(ValueError, "from standing"):
            run.restart_walking(0.75)
        run.stop_walking()
        run.step()
        with self.assertRaisesRegex(ValueError, "policy boundary"):
            run.restart_walking(0.75)
        for _ in range(2 * DECIMATION - 1):
            run.step()
        with self.assertRaisesRegex(ValueError, "Forward walk command"):
            run.restart_walking(0.0)
        position, velocity, targets = run.data.qpos.copy(), run.data.qvel.copy(), run.target.copy()
        observation = run.observation(2, run.previous_action).copy()
        run.restart_walking(0.75)
        self.assertEqual(run.substep, 2 * DECIMATION)
        self.assertAlmostEqual(run.data.time, 2 * DECIMATION * PHYSICS_DT)
        np.testing.assert_array_equal(run.data.qpos, position)
        np.testing.assert_array_equal(run.data.qvel, velocity)
        np.testing.assert_array_equal(run.target, targets)
        observation[0, 6:11] = (0.75, 0.0, 0.0, sin(radians(24)), cos(radians(24)))
        with patch("humanoid_learning.native_policy.actor_action", return_value=run.previous_action) as actor:
            run.step()
        actor.assert_called_once()
        np.testing.assert_allclose(actor.call_args.args[1], observation, rtol=0, atol=1e-7)

    def test_overtilted_walk_stops_without_automatic_reset(self) -> None:
        run = NativePolicyRun(DEFAULT_BUNDLE, load_official_actor(DEFAULT_POLICY))
        run.reset(seconds=10)
        run.data.qpos[3:7] = (cos(radians(40)), sin(radians(40)), 0.0, 0.0)
        run.step()
        self.assertTrue(run.finished())
        self.assertEqual(run.stop_reason, "tilt_limit")
        stopped_at = run.data.time
        run.step()
        self.assertGreater(stopped_at, 0.0)
        self.assertEqual(run.data.time, stopped_at)
        run.reset(seconds=10)
        self.assertFalse(run.finished())

    def test_numerical_warning_at_first_step_is_not_silent(self) -> None:
        run = NativePolicyRun(DEFAULT_BUNDLE, load_official_actor(DEFAULT_POLICY))

        def warned_step(*_args: object) -> None:
            run.data.time = PHYSICS_DT
            run.data.warning[NUMERICAL_WARNINGS[0]].number = 1

        with (
            patch("humanoid_learning.native_policy.mujoco.mj_step", side_effect=warned_step),
            self.assertRaisesRegex(ValueError, "numerical warning"),
        ):
            run.step()

    def test_viewer_stays_closed_if_parity_fails(self) -> None:
        with (
            patch("humanoid_learning.cli.check_native_parity", side_effect=ValueError("parity failed")),
            patch("humanoid_learning.viewer.launch_viewer") as launch,
            redirect_stderr(io.StringIO()) as error,
            self.assertRaises(SystemExit) as exit_info,
        ):
            main(["policy-run", "--viewer"])
        self.assertEqual(exit_info.exception.code, 1)
        self.assertIn("parity failed", error.getvalue())
        launch.assert_not_called()

    def test_viewer_uses_checked_candidate_after_official_parity(self) -> None:
        candidate_actor = object()
        checksum = "a" * 64
        with (
            patch("humanoid_learning.cli.load_actor", return_value=candidate_actor) as load,
            patch("humanoid_learning.viewer.launch_viewer") as launch,
            redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(main([
                "policy-run", "--viewer", "--candidate", "trained.onnx", "--candidate-sha256", checksum,
                "--seconds", "10", "--forward-mps", "0.75",
            ]), 0)
        load.assert_called_once_with(Path("trained.onnx"), expected_sha256=checksum)
        launch.assert_called_once()
        run, reset, _ = launch.call_args.args
        self.assertIs(run.actor, candidate_actor)
        self.assertEqual(run.command, (0.75, 0.0, 0.0))
        run.reset()
        reset()
        self.assertEqual(run.command, (0.75, 0.0, 0.0))
        self.assertEqual(run.substep_limit * PHYSICS_DT, 10)
        report = json.loads(output.getvalue())
        self.assertEqual(report["policy_steps"], 100)
        self.assertEqual(report["candidate_policy_sha256"], checksum)
