from collections import Counter
import unittest

from experiments.g1_m6_stop_validation import ARMS, EXCLUDED_TICKS, SEEDS, SPEED_BANDS, decision, validation_bank


class StopResponseProtocolTests(unittest.TestCase):
    def test_validation_is_deterministic_off_grid_and_stratified(self) -> None:
        bank = validation_bank()
        self.assertEqual(bank, validation_bank())
        ticks, counts = set(), Counter()
        for case in bank["cases"]:
            tick, phase, band = case["switch_tick"], case["phase_bin"], case["speed_band"]
            self.assertNotIn(tick, ticks | set(EXCLUDED_TICKS))
            self.assertEqual(tick % 30 // 10, phase)
            self.assertTrue(160 <= tick <= 340)
            low, high = SPEED_BANDS[band]
            self.assertTrue(low <= case["forward_mps"] < high)
            ticks.add(tick)
            counts[phase, band] += 1
        self.assertEqual(counts, Counter({(phase, band): 3 for phase in range(3) for band in range(3)}))

    def pair(self) -> dict:
        return {f"{arm}-seed{seed}": {"nominal_passes": 8, "shifted_passes": 8, "all_walk_stand_push_gates": True,
                                     "validation": {"passes": 17 if arm == ARMS[1] else 14},
                                     "passing_forward_iterations": []}
                for arm in ARMS for seed in SEEDS}

    def test_gpu_requires_guard_and_improvement_over_both_baselines(self) -> None:
        pair = self.pair()
        self.assertTrue(decision(pair, 14)["cpu_evidence_supports_gpu"])
        self.assertFalse(decision(pair, 15)["cpu_evidence_supports_gpu"])
        pair[f"{ARMS[1]}-seed43"]["all_walk_stand_push_gates"] = False
        self.assertFalse(decision(pair, 14)["cpu_evidence_supports_gpu"])

    def test_other_seed_may_not_regress_and_cpu_pass_skips_gpu(self) -> None:
        pair = self.pair()
        pair[f"{ARMS[1]}-seed43"]["validation"]["passes"] = 13
        self.assertFalse(decision(pair, 14)["cpu_evidence_supports_gpu"])
        pair = self.pair()
        pair[f"{ARMS[0]}-seed42"]["passing_forward_iterations"] = [6300]
        verdict = decision(pair, 14)
        self.assertEqual(verdict["cpu_forward_passes"], [f"{ARMS[0]}-seed42/model_6300"])
        self.assertFalse(verdict["cpu_evidence_supports_gpu"])
