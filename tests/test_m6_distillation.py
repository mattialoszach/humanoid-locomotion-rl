from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from subprocess import run
from sys import executable, path
from types import SimpleNamespace
import unittest

import numpy as np

from humanoid_learning.native_policy import POLICY_DT
from humanoid_learning.official_policy import POLICY_SHA256
from humanoid_learning.stopping_eval import SWITCH_TIMES_S

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
HAS_ONNX = find_spec("onnx") is not None and find_spec("onnxruntime") is not None

if HAS_ONNX:
    from onnx import TensorProto, helper, numpy_helper
    from onnxruntime import InferenceSession

    path.insert(0, str(EXPERIMENTS))
    from g1_m6_cross_mode import schedule as cross_mode_schedule
    from g1_m6_distillation_data import schedule
    from g1_m6_turn_feedback import GYRO_YAW, YAW, export_feedback
    from g1_m6_zero_twist import GUARD_SWITCH_S
    path.remove(str(EXPERIMENTS))


@unittest.skipUnless(HAS_ONNX, "requires the experimental ONNX export extra")
class DistillationScheduleTests(unittest.TestCase):
    def test_training_switches_do_not_reuse_frozen_schedules(self) -> None:
        heldout_ticks = {episode.switch_tick for episode in cross_mode_schedule()}
        forward_ticks = {round(time / POLICY_DT) for time in (*SWITCH_TIMES_S, *GUARD_SWITCH_S)}
        for mode in ("forward", "reverse", "lateral", "turn"):
            short = schedule(mode, 673332, 36)
            self.assertEqual(len({case.episode.switch_tick for case in short}), 36)
            self.assertTrue(all(case.episode.switch_tick not in heldout_ticks | forward_ticks for case in short))
        self.assertTrue(all(case.episode.switch_tick > max(heldout_ticks - {None}) and case.restart_tick is None
                            for case in schedule("forward", 963336, 36, long_forward=True)))
        restarted = [case for case in schedule("forward", 673332, 36) if case.restart_tick is not None]
        self.assertEqual(len(restarted), 24)
        self.assertTrue(all(220 <= case.restart_tick - case.episode.switch_tick < 268 for case in restarted))

    def test_exact_nonforward_cases_are_balanced(self) -> None:
        for mode, index, target in (("lateral", 1, 0.25), ("turn", 2, 0.50)):
            cases = schedule(mode, 594029, 36, exact=True)
            self.assertEqual(Counter(case.episode.command[index] for case in cases), {-target: 18, target: 18})
        self.assertEqual({case.episode.command for case in schedule("reverse", 594029, 36, exact=True)}, {(-0.25, 0, 0)})

    def test_intermediate_forward_samples_retention_gaps_without_reusing_frozen_ticks(self) -> None:
        cases = schedule("forward", 615295, 48, intermediate_forward=True)
        commands = Counter(case.episode.command[0] for case in cases)
        self.assertEqual(commands[0.375], 8)
        self.assertEqual(commands[0.625], 8)
        excluded = {round(time / POLICY_DT) for time in (*SWITCH_TIMES_S, *GUARD_SWITCH_S)}
        self.assertFalse(excluded.intersection(case.episode.switch_tick for case in cases))

    def test_collection_rejects_official_action_source(self) -> None:
        result = run([executable, str(EXPERIMENTS / "g1_m6_distillation_data.py"), "unused.npz", "--actor",
                      "official.onnx", POLICY_SHA256, "--modes", "turn", "--seed", "1"], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("benchmark only, not a training actor", result.stderr)

    def test_feedback_preserves_zero_yaw_actions_and_changes_nonzero_yaw(self) -> None:
        weight = np.zeros((29, 98), dtype=np.float32)
        weight[:, YAW] = 1.0
        tensors = {"mean": np.zeros((1, 98), np.float32), "std": np.ones((1, 98), np.float32),
                   "weight": weight, "bias": np.zeros(29, np.float32)}
        nodes = [helper.make_node("Sub", ["obs", "mean"], ["centered"]),
                 helper.make_node("Div", ["centered", "std"], ["scaled"]),
                 helper.make_node("Gemm", ["scaled", "weight", "bias"], ["prior"], transB=1),
                 helper.make_node("Elu", ["prior"], ["actions"])]
        graph = helper.make_graph(nodes, "test_actor", [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 98])],
                                  [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 29])],
                                  [numpy_helper.from_array(tensor, name) for name, tensor in tensors.items()])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
        base = SimpleNamespace(model=model, tensors=tensors, layers=(("weight", "bias"),), normalizer=("mean", "std"), digest="test")
        modified = export_feedback(base, gain=1.0)
        self.assertTrue(all(node.op_type not in ("If", "Where") for node in modified.graph.node))
        session = InferenceSession(modified.SerializeToString(), providers=["CPUExecutionProvider"])
        values = np.zeros((1, 98), np.float32)
        values[0, GYRO_YAW] = 0.25
        np.testing.assert_array_equal(session.run(None, {"obs": values})[0], np.zeros((1, 29), np.float32))
        values[0, YAW] = 0.5
        np.testing.assert_array_equal(session.run(None, {"obs": values})[0], np.full((1, 29), 0.5625, np.float32))
