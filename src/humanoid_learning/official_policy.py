"""CPU loading and open-loop probes for the pinned Unitree G1 velocity actor."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from onnxruntime import InferenceSession

UNITREE_REVISION = "1425b15f73bd4095f0df53709d7c389c3eb9e790"
DEFAULT_POLICY = Path("third_party/unitree_rl_mjlab/deploy/robots/g1/config/policy/velocity/v0/exported/policy.onnx")
POLICY_SHA256 = "2a66ca6336eadb3c0b34b557763f3e06d01ff8fcf6260dd4cedbd69d6093fc28"
OBSERVATION_SLICES = {
    "base_ang_vel": (0, 3), "projected_gravity": (3, 6), "command": (6, 9), "phase": (9, 11),
    "joint_pos": (11, 40), "joint_vel": (40, 69), "actions": (69, 98),
}
JOINT_NAMES = tuple(f"{name}_joint" for name in (
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
    "waist_yaw", "waist_roll", "waist_pitch",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
    "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
    "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
))
ACTION_DELTA_FLOOR = 1e-5


class ProbeResult(TypedDict):
    action: list[float]
    max_abs_delta_from_forward: float


class PolicyReport(TypedDict):
    schema_version: int
    unitree_revision: str
    policy_sha256: str
    runtime_version: str
    providers: list[str]
    observation_slices: dict[str, tuple[int, int]]
    joint_names: tuple[str, ...]
    probes: dict[str, ProbeResult]


def probe_observations() -> dict[str, NDArray[np.float32]]:
    standing = np.zeros((1, 98), dtype=np.float32)
    start, stop = OBSERVATION_SLICES["projected_gravity"]
    standing[0, start:stop] = (0.0, 0.0, -1.0)
    forward = standing.copy()
    start, stop = OBSERVATION_SLICES["command"]
    forward[0, start:stop] = (0.5, 0.0, 0.0)
    start, stop = OBSERVATION_SLICES["phase"]
    forward[0, start:stop] = (0.0, 1.0)
    probes = {"forward": forward, "standing": standing}
    for term, values in (
        ("base_ang_vel", (0.2, -0.1, 0.3)),
        ("projected_gravity", (0.0, 0.28, -0.96)),
        ("command", (-0.25, 0.2, -0.3)),
        ("phase", (1.0, 0.0)),
        ("joint_pos", np.linspace(-0.1, 0.1, 29)),
        ("joint_vel", np.linspace(0.4, -0.4, 29)),
        ("actions", np.linspace(-0.3, 0.3, 29)),
    ):
        start, stop = OBSERVATION_SLICES[term]
        probe = forward.copy()
        probe[0, start:stop] = values
        probes[term] = probe
    return probes


def load_official_actor(path: Path) -> InferenceSession:
    return load_actor(path, expected_sha256=POLICY_SHA256)


def load_actor(path: Path, *, expected_sha256: str) -> InferenceSession:
    try:
        model = path.read_bytes()
    except FileNotFoundError as error:
        raise ValueError(f"Missing policy at {path}; see the README policy setup.") from error
    if sha256(model).hexdigest() != expected_sha256:
        raise ValueError(f"Policy SHA-256 mismatch for {path}.")
    try:
        import onnxruntime as ort
    except ModuleNotFoundError as error:
        if error.name != "onnxruntime":
            raise
        raise RuntimeError("Use uv run --locked --extra policy to enable CPU ONNX Runtime.") from error

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
    inputs = [(tensor.name, tensor.shape, tensor.type) for tensor in session.get_inputs()]
    outputs = [(tensor.name, tensor.shape, tensor.type) for tensor in session.get_outputs()]
    if inputs != [("obs", [1, 98], "tensor(float)")] or outputs != [("actions", [1, 29], "tensor(float)")]:
        raise ValueError("Unexpected ONNX tensor interface.")
    metadata = session.get_modelmeta().custom_metadata_map
    for key, expected in (
        ("observation_names", ",".join(OBSERVATION_SLICES)),
        ("joint_names", ",".join(JOINT_NAMES)),
        ("command_names", "twist"),
    ):
        if metadata.get(key) != expected:
            raise ValueError(f"Unexpected ONNX metadata for {key}.")
    return session


def load_compatible_actor(path: Path, digest: str, reference: InferenceSession) -> InferenceSession:
    actor = load_actor(path, expected_sha256=digest)
    official_metadata = reference.get_modelmeta().custom_metadata_map
    candidate_metadata = actor.get_modelmeta().custom_metadata_map
    for key in ("default_joint_pos", "action_scale", "joint_stiffness", "joint_damping"):
        if candidate_metadata.get(key) != official_metadata[key]:
            raise ValueError(f"Candidate ONNX metadata disagrees with the nominal contract for {key}.")
    return actor


def actor_action(session: InferenceSession, observation: NDArray[np.float32]) -> NDArray[np.float32]:
    if observation.shape != (1, 98) or observation.dtype != np.float32 or not np.isfinite(observation).all():
        raise ValueError("Expected a finite float32 observation of shape [1, 98].")
    (action,) = session.run(["actions"], {"obs": observation})
    if action.shape != (1, 29) or action.dtype != np.float32 or not np.isfinite(action).all():
        raise ValueError("Expected a finite float32 action of shape [1, 29].")
    return action[0]


def check_official_policy(path: Path) -> PolicyReport:
    session = load_official_actor(path)
    from onnxruntime import __version__

    actions: dict[str, NDArray[np.float32]] = {}
    for name, observation in probe_observations().items():
        action = actor_action(session, observation)
        if not np.array_equal(action, actor_action(session, observation)):
            raise ValueError(f"Non-repeatable action for {name} probe.")
        actions[name] = action
    results: dict[str, ProbeResult] = {}
    for name, action in actions.items():
        delta = float(np.max(np.abs(action - actions["forward"])))
        if name in OBSERVATION_SLICES and delta <= ACTION_DELTA_FLOOR:
            raise ValueError(f"No measurable action response for {name} probe.")
        results[name] = {"action": action.tolist(), "max_abs_delta_from_forward": delta}
    return {
        "schema_version": 1, "unitree_revision": UNITREE_REVISION, "policy_sha256": POLICY_SHA256,
        "runtime_version": __version__, "providers": session.get_providers(),
        "observation_slices": OBSERVATION_SLICES, "joint_names": JOINT_NAMES,
        "probes": results,
    }
