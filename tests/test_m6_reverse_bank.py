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
