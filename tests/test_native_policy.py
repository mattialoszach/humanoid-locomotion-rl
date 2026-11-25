import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from humanoid_learning.cli import main
from humanoid_learning.native_policy import DEFAULT_BUNDLE, NativePolicyRun, verified_manifest
from humanoid_learning.official_policy import DEFAULT_POLICY, load_official_actor

HAS_REFERENCE = (DEFAULT_BUNDLE / "manifest.json").is_file() and DEFAULT_POLICY.is_file()


class BundleTests(unittest.TestCase):
    def test_missing_reference_explains_setup(self) -> None:
        with TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, "Missing reference bundle"):
            verified_manifest(Path(directory))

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
