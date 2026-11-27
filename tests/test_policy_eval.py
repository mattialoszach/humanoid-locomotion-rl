import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from math import sqrt
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from humanoid_learning.cli import main
from humanoid_learning.native_policy import DEFAULT_BUNDLE, NativePolicyRun
from humanoid_learning.official_policy import DEFAULT_POLICY, POLICY_SHA256
from humanoid_learning.policy_eval import WalkScore, comparison_failures, measure_walk


class WalkMetricsTests(unittest.TestCase):
    def test_speed_uses_pelvis_axis_after_warmup_and_drift_keeps_peak(self) -> None:
        run = Mock(spec=NativePolicyRun)
        run.initial_qpos = np.array([0.0, 2.0, 0.8, sqrt(0.5), 0.0, 0.0, sqrt(0.5)])
        run.data = SimpleNamespace(qpos=run.initial_qpos.copy(), qvel=np.zeros(6))
        run.substep = 0
        run.stop_reason = None
        run.peak_tilt_deg = 0.0

        def step() -> None:
            run.substep += 1
            run.data.qvel[:3] = (0.0, 2.0 if run.substep <= 400 else 0.75, 0.0)
            run.data.qpos[1] = 2.375 if run.substep == 101 else 1.875
            if run.substep == 2000:
                run.stop_reason = "duration_reached"

        run.step.side_effect = step
        run.finished.side_effect = lambda: run.stop_reason is not None
        score = measure_walk(run, 0.5)
        run.reset.assert_called_once_with(seconds=10, forward_mps=0.5)
        self.assertAlmostEqual(score["forward_rmse_mps"], 0.25)
        self.assertEqual(score["speed_samples"], 400)
        self.assertEqual(score["peak_lateral_drift_m"], 0.375)
        self.assertEqual(score["final_lateral_displacement_m"], -0.125)

    def test_comparison_requires_survival_and_both_metric_margins(self) -> None:
        official: WalkScore = {
            "command_forward_mps": 0.5, "elapsed_s": 10.0, "fell": False, "peak_tilt_deg": 4.0,
            "speed_samples": 400, "forward_rmse_mps": 0.04,
            "final_lateral_displacement_m": 0.125, "peak_lateral_drift_m": 0.2,
        }
        self.assertEqual(comparison_failures(official, official | {
            "forward_rmse_mps": 0.09, "peak_lateral_drift_m": 0.3,
        }), [])
        self.assertEqual(comparison_failures(official, official | {
            "forward_rmse_mps": 0.091, "peak_lateral_drift_m": 0.301,
        }), ["forward RMSE exceeds allowance", "peak lateral drift exceeds allowance"])
        self.assertEqual(comparison_failures(official, official | {
            "fell": True, "elapsed_s": 1.0, "speed_samples": 0, "forward_rmse_mps": None,
        }), ["candidate fell"])
        self.assertEqual(comparison_failures(official, official | {"speed_samples": 399}),
                         ["candidate did not complete the trial"])

    def test_candidate_requires_checksum(self) -> None:
        for command in ("policy-eval", "policy-run", "policy-stand-eval"):
            for flag, value in (("--candidate", "policy.onnx"), ("--candidate-sha256", "a" * 64)):
                with self.subTest(command=command, flag=flag):
                    with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as error:
                        main([command, flag, value])
                    self.assertEqual(error.exception.code, 2)
                    self.assertIn("must be supplied together", stderr.getvalue())

    @unittest.skipUnless(
        find_spec("onnxruntime") and DEFAULT_POLICY.is_file() and (DEFAULT_BUNDLE / "manifest.json").is_file(),
        "requires CPU actor and nominal reference bundle",
    )
    def test_matched_identical_actors_repeat_all_scores(self) -> None:
        with redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(main([
                "policy-eval", "--candidate", str(DEFAULT_POLICY), "--candidate-sha256", POLICY_SHA256,
            ]), 0)
        report = json.loads(stdout.getvalue())
        self.assertTrue(report["comparison"]["passed"])
        self.assertEqual(report["official"], report["candidate"])
        self.assertEqual(report["official"]["falls"], 0)
        self.assertEqual(report["official_reference_parity"]["policy_steps"], 100)
        trials = report["official"]["trials"]
        self.assertEqual([trial["command_forward_mps"] for trial in trials], [0.25, 0.5, 0.75])
        for trial in trials:
            self.assertEqual(trial["speed_samples"], 400)
            self.assertLess(trial["forward_rmse_mps"], 0.1)
            self.assertGreater(trial["peak_lateral_drift_m"], 0.0)
