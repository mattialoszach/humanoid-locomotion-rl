from collections import Counter
import unittest

from experiments.g1_m6_stop_validation import (
    ARMS, COHORT_ARMS, EXCLUDED_TICKS, SEEDS, SPEED_BANDS, cohort_coverage, decision, validation_bank, wide_coverage,
)


class StopResponseProtocolTests(unittest.TestCase):
    def test_validation_is_deterministic_off_grid_and_stratified(self) -> None:
        ticks = set(EXCLUDED_TICKS)
        for protocol in ({}, {"wide": True}, {"cohort": True}, {"capacity": True}):
            bank = validation_bank(**protocol)
            self.assertEqual(bank, validation_bank(**protocol))
            counts = Counter()
            for case in bank["cases"]:
                tick, phase, band = case["switch_tick"], case["phase_bin"], case["speed_band"]
                self.assertNotIn(tick, ticks)
                self.assertEqual(tick % 30 // 10, phase)
                self.assertTrue(160 <= tick <= 340)
                low, high = SPEED_BANDS[band]
                self.assertTrue(low <= case["forward_mps"] < high)
                ticks.add(tick)
                counts[phase, band] += 1
            self.assertEqual(counts, Counter({(phase, band): 3 for phase in range(3) for band in range(3)}))
        with self.assertRaises(ValueError):
            validation_bank(wide=True, cohort=True)
        with self.assertRaises(ValueError):
            validation_bank(cohort=True, capacity=True)

    def test_wide_probe_requires_all_cells_and_long_holds_at_low_speed(self) -> None:
        coverage = {"completed_2s": [3] * 9, "completed_4s": [1, 1, 1, 0, 0, 0, 0, 0, 0]}
        self.assertTrue(wide_coverage(coverage))
        coverage["completed_2s"][-1] = 0
        self.assertFalse(wide_coverage(coverage))
        coverage["completed_2s"][-1] = 1
        coverage["completed_4s"][2] = 0
        self.assertFalse(wide_coverage(coverage))
        self.assertFalse(decision(self.pair(), 14, coverage_passed=False)["cpu_evidence_supports_gpu"])

    def test_cohort_selection_ignores_stock_world_coverage(self) -> None:
        report = {"completed_2s": [4] * 9, "cohort_completed_2s": [1] * 8 + [0], "cohort_completed_4s": [1, 1] + [0] * 7}
        self.assertFalse(cohort_coverage(report))
        report["cohort_completed_2s"][-1] = 1
        self.assertTrue(cohort_coverage(report))
        self.assertFalse(cohort_coverage(report, final=True))
        report["cohort_completed_4s"][2] = 1
        self.assertTrue(cohort_coverage(report, final=True))

    def test_missing_coverage_eligible_save_does_not_recommend_gpu(self) -> None:
        pair = self.pair(COHORT_ARMS)
        self.assertTrue(decision(pair, 14, arms=COHORT_ARMS)["cpu_evidence_supports_gpu"])
        pair[f"{COHORT_ARMS[0]}-seed42"]["validation"] = None
        verdict = decision(pair, 14, arms=COHORT_ARMS)
        self.assertFalse(verdict["cpu_evidence_supports_gpu"])
        self.assertEqual(verdict["validation_gain_vs_both_by_seed"], {42: None, 43: 3})

    def pair(self, arms: tuple[str, str] = ARMS) -> dict:
        return {f"{arm}-seed{seed}": {"nominal_passes": 8, "shifted_passes": 8, "all_walk_stand_push_gates": True,
                                     "validation": {"passes": 17 if arm == arms[1] else 14},
                                     "passing_forward_iterations": []}
                for arm in arms for seed in SEEDS}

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
