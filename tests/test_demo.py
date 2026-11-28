from argparse import Namespace
from collections.abc import Callable
from contextlib import nullcontext
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from glfw import KEY_DOWN, KEY_ENTER, KEY_LEFT, KEY_RIGHT, KEY_UP
from mujoco import MjvCamera
import numpy as np

from humanoid_learning.demo import DemoRun, PUSH_STEPS, command_twist
from humanoid_learning.demo_bundle import (
    ACTOR_NAME, DEMO_MANIFEST, OFFICIAL_NAME, REFERENCE_DIR, build_demo_bundle, sha256_file, verify_demo_bundle,
)
from humanoid_learning.demo_cli import event_step, launch_demo_viewer, parse_schedule
from humanoid_learning.native_policy import DECIMATION, DEFAULT_BUNDLE, PHYSICS_DT, STAND_COMMAND
from humanoid_learning.official_policy import UNITREE_REVISION


class PlaybackBundleTests(unittest.TestCase):
    def test_portable_bundle_verifies_payload_and_rejects_tampering(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            actor, official = root / "actor.onnx", root / "benchmark.onnx"
            actor.write_bytes(b"actor")
            official.write_bytes(b"reference actor")
            reference = root / "ref"
            reference.mkdir()
            names = ("scene.mjb", "trace.jsonl", "LICENCE")
            for name in names:
                (reference / name).write_text(name)
            manifest = reference / "manifest.json"
            manifest.write_text(json.dumps({"files_sha256": {name: sha256_file(reference / name) for name in names}}))
            acceptance = root / "acceptance.json"
            acceptance.write_text(json.dumps({"policy": {"path": str(actor), "sha256": sha256_file(actor)},
                                               "scene_manifest": {"sha256": sha256_file(manifest)},
                                               "unitree_revision": UNITREE_REVISION}))
            bundle = root / "moved-bundle"
            with patch("humanoid_learning.demo_bundle.POLICY_SHA256", sha256_file(official)):
                digest = build_demo_bundle(bundle, acceptance=acceptance, reference=reference, official=official)
                self.assertEqual(sha256_file(bundle / DEMO_MANIFEST), digest)
                actor.unlink()
                official.unlink()
                self.assertIn(OFFICIAL_NAME, verify_demo_bundle(bundle, digest))
                self.assertEqual((bundle / REFERENCE_DIR / "LICENCE").read_bytes(), b"LICENCE")
                with self.assertRaisesRegex(ValueError, "manifest SHA-256 mismatch"):
                    verify_demo_bundle(bundle, "invalid")
                (bundle / ACTOR_NAME).write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError, "checksum mismatch for policy.onnx"):
                    verify_demo_bundle(bundle, digest)
                with self.assertRaises(FileExistsError):
                    build_demo_bundle(bundle, acceptance=acceptance, reference=reference, official=official)


class SchedulingTests(unittest.TestCase):
    def test_twist_bounds_and_clock_alignment(self) -> None:
        self.assertEqual(command_twist((0, -0.25, 0)), (0.0, -0.25, 0.0))
        for invalid in ((0.5, 0.25, 0), (float("nan"), 0, 0), (-0.26, 0, 0), (0, 0, 0.51)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                command_twist(invalid)
        self.assertEqual(event_step(0.18, 2), 9 * DECIMATION)
        for seconds in (0.01, 2.0, 2.0 - 1e-10, float("nan"), float("inf")):
            with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                event_step(seconds, 2)

    def test_schedule_rejects_duplicate_ticks_and_overlapping_pushes(self) -> None:
        args = Namespace(seconds=2, command_at=[(0, 0.5, 0, 0), (0, 0, 0, 0)], push_at=[])
        with self.assertRaisesRegex(ValueError, "Only one"):
            parse_schedule(args)
        args.command_at.pop()
        args.push_at = [(1.0, 90), (1.08, 0)]
        with self.assertRaisesRegex(ValueError, "overlap"):
            parse_schedule(args)
        args.push_at[1] = (1.10, 0)
        commands, pushes = parse_schedule(args)
        self.assertEqual(commands, {0: (0.5, 0.0, 0.0)})
        self.assertEqual(pushes, {200: 90, 220: 0})


class ViewerControlsTests(unittest.TestCase):
    def test_demo_keys_queue_only_the_intended_policy_input(self) -> None:
        run = Mock(spec=DemoRun)
        run.duration_s = 20
        run.finished.return_value = False
        with (patch("humanoid_learning.viewer.launch_viewer") as launch,
              patch("humanoid_learning.demo_cli.stderr", StringIO())):
            launch_demo_viewer(run)
        on_key = launch.call_args.kwargs["on_key"]
        for key, twist in (
            (KEY_UP, (0.5, 0.0, 0.0)), (KEY_DOWN, (-0.25, 0.0, 0.0)),
            (KEY_LEFT, (0.0, 0.25, 0.0)), (KEY_RIGHT, (0.0, -0.25, 0.0)),
            (ord("-"), (0.0, 0.0, 0.5)), (ord("="), (0.0, 0.0, -0.5)), (KEY_ENTER, STAND_COMMAND),
        ):
            with self.subTest(key=key):
                on_key(key)
                run.queue_command.assert_called_once_with(twist)
                run.queue_command.reset_mock()
        for key in "WSADQEP0R6 ":
            on_key(ord(key))
        run.queue_command.assert_not_called()
        run.queue_push.assert_not_called()
        on_key(ord("9"))
        run.queue_push.assert_called_once_with()
        run.finished.return_value = True
        on_key(KEY_UP)
        on_key(ord("9"))
        run.queue_command.assert_not_called()
        run.queue_push.assert_called_once_with()

    def test_shared_viewer_resets_only_with_six(self) -> None:
        from humanoid_learning.viewer import launch_viewer

        simulation = SimpleNamespace(model=SimpleNamespace(opt=SimpleNamespace(timestep=0.005)),
                                     data=SimpleNamespace(xpos=[(0, 0, 0)]), pelvis_id=0)
        handle = Mock(cam=MjvCamera())
        handle.lock.return_value = nullcontext()
        reset, step = Mock(), Mock()

        def launch(*args: object, key_callback: Callable[[int], None], **kwargs: object) -> nullcontext[Mock]:
            def frame() -> bool:
                if not handle.sync.called:
                    key_callback(ord("R"))
                elif handle.sync.call_count == 1:
                    reset.assert_not_called()
                    key_callback(ord("6"))
                else:
                    return False
                return True

            handle.is_running.side_effect = frame
            return nullcontext(handle)

        with patch("humanoid_learning.viewer.viewer.launch_passive", side_effect=launch):
            launch_viewer(simulation, reset, step)
        reset.assert_called_once_with()
        step.assert_not_called()


@unittest.skipUnless((DEFAULT_BUNDLE / "manifest.json").is_file(), "requires the nominal reference scene")
class PlaybackRuntimeTests(unittest.TestCase):
    def test_queued_changes_apply_at_boundary_preserve_clocks_and_reset(self) -> None:
        actor = Mock()
        actor.run.return_value = [np.full((1, 29), 0.01, dtype=np.float32)]
        run = DemoRun(DEFAULT_BUNDLE, actor)
        run.begin(2)
        run.step()
        run.queue_command((0.5, 0.0, 0.0))
        self.assertTrue(run.queue_push(90))
        self.assertFalse(run.queue_push())
        for _ in range(DECIMATION - 1):
            run.step()
            self.assertEqual(run.command, STAND_COMMAND)
            self.assertEqual(run.last_push_n, 0)
        self.assertEqual(len(run.inference_ns), 1)
        for _ in range(PUSH_STEPS):
            run.step()
            self.assertEqual(run.command, (0.5, 0.0, 0.0))
            self.assertEqual(run.last_push_n, 30.0)
            np.testing.assert_array_equal(run.data.xfrc_applied[run.pelvis_id], np.zeros(6))
        run.step()
        self.assertEqual(run.last_push_n, 0)
        self.assertAlmostEqual(run.data.time, (DECIMATION + PUSH_STEPS + 1) * PHYSICS_DT)
        self.assertEqual(run.pushes_applied, 1)
        self.assertEqual(actor.run.call_count, len(run.inference_ns))
        run.begin(2)
        np.testing.assert_array_equal(run.data.qpos, run.initial_qpos)
        np.testing.assert_array_equal(run.previous_action, np.zeros(29))
        self.assertEqual(run.command, STAND_COMMAND)
        self.assertEqual(run.data.time, 0)
        self.assertEqual(run.report()["inference_calls"], 0)
