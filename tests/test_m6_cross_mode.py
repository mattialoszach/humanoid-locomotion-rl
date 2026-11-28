from collections import Counter
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
from sys import executable, path
from tempfile import TemporaryDirectory
import unittest

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
path.insert(0, str(EXPERIMENTS))
from g1_m6_cross_mode import ACTIVE_SAMPLES, MODES, bank_payload, schedule, summarize
path.remove(str(EXPERIMENTS))


class CrossModeTests(unittest.TestCase):
    def test_frozen_cross_mode_balance_and_timing(self) -> None:
        with TemporaryDirectory() as directory:
            bank = Path(directory) / "bank.json"
            check_output([executable, str(EXPERIMENTS / "g1_m6_cross_mode.py"), str(bank), "--freeze"])
            payload = bank.read_bytes()
        self.assertEqual(sha256(payload).hexdigest(), "0e2087be94f48e6b5da4805962917149c7540108ce40862204f048d03128b464")
        cases = schedule()
        self.assertEqual(payload, bank_payload(cases))
        self.assertEqual(Counter(case.mode for case in cases), Counter({mode: 20 for mode in MODES}))
        for mode in MODES[1:]:
            subset = [case for case in cases if case.mode == mode]
            self.assertEqual(len({case.switch_tick for case in subset}), 20)
            self.assertTrue(all(580 <= case.switch_tick <= 745 for case in subset))
            self.assertEqual(Counter(case.switch_tick % 30 // 10 for case in subset), {0: 7, 1: 7, 2: 6})
        for mode, index, target in (("lateral", 1, 0.25), ("turn", 2, 0.50)):
            self.assertEqual(Counter(case.command[index] for case in cases if case.mode == mode), {-target: 10, target: 10})

    def test_failures_are_counted_not_dropped_or_averaged_away(self) -> None:
        trials = [{"mode": case.mode, "survived": True, "passed": True, "quiet_completed": True,
                   "active_samples": ACTIVE_SAMPLES if case.mode != "stand" else 0, "active_squared_error": 0.0}
                  for case in schedule()]
        self.assertTrue(summarize(trials)["passed"])
        reverse = [trial for trial in trials if trial["mode"] == "reverse"]
        for trial in reverse[:3]:
            trial.update(survived=False, passed=False, quiet_completed=False, active_samples=10, active_squared_error=1.0)
        summary = summarize(trials)
        self.assertFalse(summary["passed"])
        self.assertEqual(summary["survivors"], 97)
        self.assertEqual(summary["modes"]["reverse"]["quiet_completed"], 17)
        self.assertEqual(summary["modes"]["reverse"]["active_samples"], 17 * ACTIVE_SAMPLES + 30)
        self.assertGreater(summary["modes"]["reverse"]["pooled_rmse"], 0)
