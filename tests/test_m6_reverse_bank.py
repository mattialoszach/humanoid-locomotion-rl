import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
from sys import executable
from tempfile import TemporaryDirectory
import unittest

from experiments.g1_m6_axes import SWITCH_TICKS


class ReverseBankTests(unittest.TestCase):
    def test_density_bank_keeps_new_cases_separate_from_isolated_and_cross_mode_gates(self) -> None:
        script = Path(__file__).resolve().parents[1] / "experiments/g1_m6_reverse_bank.py"
        with TemporaryDirectory() as fresh:
            directory = Path(fresh)
            for filename, flags in (("previous", []), ("braking", ["--braking"]), ("density", ["--density"])):
                check_output([executable, str(script), str(directory / filename), *flags])
            previous, braking, payload = ((directory / name).read_bytes() for name in ("previous", "braking", "density"))
        self.assertEqual(sha256(payload).hexdigest(), "e8929a04ad3f5b25c6c65e8b4427e150408e34525d286bfb76dc9ab5cdb25bef")
        suites = ("development", "holdout")
        used_cases = {(case["switch_tick"], case["value"]) for bank in (json.loads(previous), json.loads(braking))
                      for suite in suites for case in bank[suite]}
        used_ticks = set(SWITCH_TICKS)
        bands = ((0.21, 0.245), (0.245, 0.275), (0.275, 0.32))
        density = json.loads(payload)
        for suite, per_cell in zip(suites, (1, 2), strict=True):
            cells: Counter[tuple[int, int]] = Counter()
            for case in density[suite]:
                tick, value = case["switch_tick"], case["value"]
                phase, band = case["phase_bin"], case["speed_band"]
                self.assertTrue(500 <= tick < 580)
                self.assertNotIn(tick, used_ticks)
                self.assertNotIn((tick, value), used_cases)
                self.assertEqual(tick % 30 // 10, phase)
                self.assertTrue(bands[band][0] <= -value < bands[band][1])
                used_ticks.add(tick)
                cells[phase, band] += 1
            self.assertEqual(cells, Counter({(phase, band): per_cell for phase in range(3) for band in range(3)}))

    def test_braking_bank_excludes_previous_reverse_ticks(self) -> None:
        script = Path(__file__).resolve().parents[1] / "experiments/g1_m6_reverse_bank.py"
        with TemporaryDirectory() as fresh:
            previous, braking = Path(fresh) / "previous.json", Path(fresh) / "braking.json"
            check_output([executable, str(script), str(previous)])
            check_output([executable, str(script), str(braking), "--braking"])
            payload = braking.read_bytes()
            old, current = json.loads(previous.read_bytes()), json.loads(payload)
        self.assertEqual(sha256(payload).hexdigest(), "223dfa2a09630d7c06323fc32053960164f33438a660e25114719e6c02fd009e")
        used = set(SWITCH_TICKS) | {case["switch_tick"] for case in (*old["development"], *old["holdout"])}
        for name, per_cell in (("development", 1), ("holdout", 2)):
            cells: Counter[tuple[int, int]] = Counter()
            for case in current[name]:
                tick, phase, band = case["switch_tick"], case["phase_bin"], case["speed_band"]
                self.assertNotIn(tick, used)
                self.assertEqual(tick % 30 // 10, phase)
                cells[phase, band] += 1
                used.add(tick)
            self.assertEqual(cells, Counter({(phase, band): per_cell for phase in range(3) for band in range(3)}))

    def test_banks_are_immutable_disjoint_and_stratified(self) -> None:
        script = Path(__file__).resolve().parents[1] / "experiments/g1_m6_reverse_bank.py"
        with TemporaryDirectory() as fresh:
            bank = Path(fresh) / "reverse-bank.json"
            check_output([executable, str(script), str(bank)])
            payload = bank.read_bytes()
        self.assertEqual(sha256(payload).hexdigest(), "ae78e3fe2ea33af27fd6418845096d31caf6d4e716067662a7bbcd464c7c7181")
        data = json.loads(payload)
        used = set(SWITCH_TICKS)
        bands = ((0.21, 0.245), (0.245, 0.275), (0.275, 0.32))
        for name, count in (("development", 1), ("holdout", 2)):
            cells: Counter[tuple[int, int]] = Counter()
            for case in data[name]:
                tick, speed = case["switch_tick"], abs(case["value"])
                band, phase = case["speed_band"], case["phase_bin"]
                self.assertTrue(505 <= tick <= 570)
                self.assertNotIn(tick, used)
                self.assertEqual(tick % 30 // 10, phase)
                self.assertLess(case["value"], 0)
                self.assertTrue(bands[band][0] <= speed < bands[band][1])
                cells[phase, band] += 1
                used.add(tick)
            self.assertEqual(cells, Counter({(phase, band): count for phase in range(3) for band in range(3)}))
