"""Package a fitted turn-feedback actor and check checkpoint-to-ONNX parity on CPU."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from fit_g1_command_transfer import initialized_actor
from g1_m6_distillation_data import MODES, Trace, rollout, schedule
from g1_m6_retention import HIDDEN_WIDTHS, Export
from g1_m6_turn_feedback import GYRO_YAW, PROTOCOL, YAW, export_feedback
from humanoid_learning.official_policy import DEFAULT_POLICY, POLICY_SHA256, actor_action, load_compatible_actor, load_official_actor


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--actor", nargs=2, required=True, metavar=("ONNX", "SHA256"))
    parser.add_argument("--parent", nargs=2, required=True, metavar=("ONNX", "SHA256"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    source, digest = args.actor
    parent_path, parent_digest = args.parent
    if torch.cuda.is_available() or POLICY_SHA256 in (digest, parent_digest):
        raise ValueError("Package only project-trained CPU actors.")
    torch.set_num_threads(2)
    official = load_official_actor(DEFAULT_POLICY)
    parent = Export(Path(parent_path), parent_digest, official, allow_expanded=True)
    session = load_compatible_actor(Path(source), digest, official)
    metadata = session.get_modelmeta().custom_metadata_map
    gain = float(metadata["turn_feedback_gain"])
    expected = export_feedback(parent, gain).SerializeToString()
    if metadata["turn_feedback_parent_sha256"] != parent_digest or sha256(expected).hexdigest() != digest:
        raise ValueError("The ONNX bytes do not match a fitted export from the specified parent.")
    width_shapes = tuple(parent.tensors[name].shape[0] for name, _ in parent.layers[:-1])
    width = next(name for name, values in HIDDEN_WIDTHS.items() if values == width_shapes)
    actor = initialized_actor(parent, parent, width).eval().requires_grad_(False)
    mean, spread = (torch.from_numpy(parent.tensors[key].copy()) for key in parent.normalizer)
    coefficient = gain * actor[0].weight[:, YAW] / spread[0, YAW]
    state = dict(protocol=PROTOCOL, actor=actor.state_dict(), normalizer=dict(zip(parent.normalizer, (mean, spread), strict=True)),
                 parent_sha256=parent_digest, onnx_sha256=digest, hidden_widths=width_shapes,
                 feedback_coefficient=coefficient.unsqueeze(0).clone(), turn_gain=gain)
    with args.checkpoint.open("xb") as stream:
        torch.save(state, stream)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    actor.load_state_dict(saved["actor"], strict=True)
    mean, spread = (saved["normalizer"][key] for key in parent.normalizer)
    run = Trace(session)
    errors, zero_errors, counts = {}, {}, {}
    with torch.no_grad():
        for mode in MODES:
            errors[mode], zero_errors[mode], counts[mode] = 0.0, 0.0, 0
            for case in schedule(mode, 918697, 6, exact=mode in ("lateral", "turn", "reverse"))[:2]:
                rollout(run, case)
                for sample in run.observations[::20]:
                    raw = torch.from_numpy(sample.reshape(1, 98))
                    error = raw[:, YAW:YAW + 1] - raw[:, GYRO_YAW:GYRO_YAW + 1]
                    feature = raw[:, YAW:YAW + 1].square() * error
                    activation = actor[0]((raw - mean) / spread) + feature * saved["feedback_coefficient"]
                    prediction = actor[1:](activation).numpy()[0]
                    actual = actor_action(session, raw.numpy())
                    errors[mode] = max(errors[mode], float(np.max(np.abs(prediction - actual))))
                    if sample[YAW] == 0.0:
                        original = actor_action(parent.actor, raw.numpy())
                        zero_errors[mode] = max(zero_errors[mode], float(np.max(np.abs(original - actual))))
                    counts[mode] += 1
    if max(errors.values()) > 1e-5 or any(zero_errors.values()):
        raise ValueError("Checkpoint parity or exact zero-yaw action retention failed.")
    manifest = dict(protocol=PROTOCOL, onnx=args.actor, parent=args.parent, checkpoint=str(args.checkpoint),
                    checkpoint_sha256=sha256(args.checkpoint.read_bytes()).hexdigest(), gain=gain, rows=counts,
                    action_max_abs_error=errors, zero_yaw_action_max_abs_error=zero_errors)
    with args.report.open("x") as stream:
        stream.write(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
