import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from humanoid_learning.official_policy import (
    DEFAULT_POLICY,
    OBSERVATION_SLICES,
    check_official_policy,
    probe_observations,
)


class OfficialPolicyTests(unittest.TestCase):
    def test_each_sensitivity_probe_changes_only_its_named_term(self) -> None:
        probes = probe_observations()
        forward = probes["forward"]
        self.assertEqual(forward.shape, (1, 98))
        self.assertEqual(forward.dtype, np.float32)
        np.testing.assert_array_equal(probes["standing"][0, :11], [0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(forward[0, 6:11], [0.5, 0, 0, 0, 1])
        self.assertEqual([index for start, stop in OBSERVATION_SLICES.values() for index in range(start, stop)],
                         list(range(98)))
        for term, (start, stop) in OBSERVATION_SLICES.items():
            with self.subTest(term=term):
                probe = probes[term]
                np.testing.assert_array_equal(probe[:, :start], forward[:, :start])
                np.testing.assert_array_equal(probe[:, stop:], forward[:, stop:])
                self.assertFalse(np.array_equal(probe[:, start:stop], forward[:, start:stop]))

    def test_rejects_missing_and_unpinned_files_before_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.onnx"
            with self.assertRaisesRegex(ValueError, "Missing policy"):
                check_official_policy(path)
            path.write_bytes(b"not the pinned actor")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                check_official_policy(path)

    @unittest.skipUnless(find_spec("onnxruntime") and DEFAULT_POLICY.is_file(), "requires policy extra and asset")
    def test_pinned_actor_cpu_probe(self) -> None:
        report = check_official_policy(DEFAULT_POLICY)
        self.assertEqual(report["providers"], ["CPUExecutionProvider"])
        self.assertEqual(len(report["joint_names"]), 29)
        self.assertEqual(len(report["probes"]), 9)
        np.testing.assert_allclose(
            [report["probes"][term]["max_abs_delta_from_forward"] for term in OBSERVATION_SLICES],
            [0.157988, 0.899491, 1.074202, 0.954461, 0.888524, 0.065566, 0.305142],
            rtol=1e-4, atol=1e-5,
        )
