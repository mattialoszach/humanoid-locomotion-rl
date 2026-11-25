import os
import tempfile
import unittest
from pathlib import Path

from remote.profile_g1 import clean_checkout, gpu_samples, run_stage, throughput, training_args


class RemoteProfileTests(unittest.TestCase):
    def test_warmup_is_excluded_and_rates_count_world_steps(self) -> None:
        result = throughput(512, [100.0, 1.0, 2.0, 4.0])
        self.assertEqual(result["warmup_seconds"], 100.0)
        self.assertEqual(result["transitions_per_second"], [12288.0, 6144.0, 3072.0])
        self.assertEqual(result["median_physics_steps_per_second"], 24576.0)
        for invalid in ([1.0], [1.0, 1.0, 0.0, 1.0], [1.0, float("nan"), 1.0, 1.0]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                throughput(512, invalid)

    def test_gpu_sample_summary_rejects_invalid_data(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gpu.csv"
            path.write_text("2026/11/25 16:37:00.000, 100, 0\n2026/11/25 16:37:00.200, 300, 90\n")
            result = gpu_samples(path, 400)
            self.assertEqual(result["peak_device_memory_mib"], 300)
            self.assertEqual(result["headroom_fraction"], 0.25)
            self.assertEqual(result["median_utilization_percent"], 45)
            with self.assertRaises(ValueError):
                gpu_samples(path, 200)
            path.write_text("")
            with self.assertRaises(ValueError):
                gpu_samples(path, 400)

    def test_overflow_fails_even_on_zero_exit_and_preserves_log(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkout = Path(directory)
            log = checkout / "stage.log"
            warning = "nefc overflow - please increase njmax to 301"
            with self.assertRaisesRegex(RuntimeError, "overflow"):
                run_stage(["-c", f"print({warning!r})"], checkout, log, dict(os.environ))
            self.assertEqual(log.read_text().strip(), warning)

    def test_trainer_binding_and_checkout_gate(self) -> None:
        args = training_args(512, "g1-profile-test")
        self.assertEqual(args[:4], ["scripts/train.py", "Unitree-G1-Flat", "--gpu-ids", "[0]"])
        self.assertIn("--agent.max-iterations=4", args)
        self.assertIn("--env.scene.num-envs=512", args)
        self.assertIn("--video=False", args)
        self.assertTrue(clean_checkout("?? src/tasks/__pycache__/g1.cpython-311.pyc\0"))
        self.assertFalse(clean_checkout(" M src/tasks/__init__.py\0"))
        self.assertFalse(clean_checkout("?? scripts/overrides.py\0"))


if __name__ == "__main__":
    unittest.main()
