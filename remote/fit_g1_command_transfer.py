"""Fit one CPU ELU actor from independently collected project-policy traces."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import numpy as np
from onnxruntime import InferenceSession
import torch
from torch import nn
from torch.nn import functional

from g1_m6_retention import HIDDEN_WIDTHS, Export
from humanoid_learning.official_policy import DEFAULT_POLICY, POLICY_SHA256, actor_action, load_compatible_actor, load_official_actor

PROTOCOL = "m6-unified-distillation-fit-v1"
PROTECTED_MODES = ("forward", "stand")
BankTensors = dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]]


def read_banks(specs: list[list[str]], parent: Export) -> tuple[BankTensors, dict]:
    grouped = defaultdict(list)
    sources = {}
    for bank_path, modes in specs:
        path = Path(bank_path)
        metadata_bytes = path.with_suffix(".json").read_bytes()
        metadata = json.loads(metadata_bytes)
        if any(metadata.get(key) and metadata[key][1] == POLICY_SHA256 for key in
               ("teacher", "behavior", "offline_handoff", "offline_brake")):
            raise ValueError("Unitree is a benchmark only, not a training actor.")
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != metadata["bank_sha256"]:
            raise ValueError(f"Bank checksum mismatch: {path}.")
        with np.load(path, allow_pickle=False) as bank:
            found = set()
            for group in bank.files:
                mode = group.split("_", 1)[0]
                if mode not in modes.split(","):
                    continue
                if mode in PROTECTED_MODES and metadata["teacher"][1] != parent.digest:
                    raise ValueError(f"Wrong retention teacher: {path} ({group}).")
                rows = bank[group]
                if rows.ndim != 2 or rows.shape[1] != 127 or not len(rows) or not np.isfinite(rows).all():
                    raise ValueError(f"Invalid bank rows: {path} ({group}).")
                grouped[group].append(rows)
                found.add(mode)
        if found != set(modes.split(",")):
            raise ValueError(f"Missing or unrecognized mode in {path}: {modes}.")
        sources[bank_path] = {"sha256": digest, "metadata_sha256": sha256(metadata_bytes).hexdigest(),
                              "modes": modes, "teacher": metadata["teacher"]}

    mean, denom = (parent.tensors[key] for key in parent.normalizer)
    by_mode = defaultdict(dict)
    for group, parts in sorted(grouped.items()):
        mode = group.split("_", 1)[0]
        rows = np.concatenate(parts)
        by_mode[mode][group] = (torch.from_numpy((rows[:, :98] - mean) / denom), torch.from_numpy(rows[:, 98:].copy()))
    if not all(mode in by_mode for mode in PROTECTED_MODES) or len(by_mode) < 3:
        raise ValueError("Fit requires both protection modes and at least one new command mode.")
    return dict(by_mode), sources


def initialized_actor(source: Export, parent: Export, width: str) -> nn.Sequential:
    sizes = (98, *HIDDEN_WIDTHS[width], 29)
    modules = []
    for index, (inputs, outputs) in enumerate(zip(sizes, sizes[1:])):
        layer = nn.Linear(inputs, outputs)
        source_weight, source_bias = (source.tensors[key].copy() for key in source.layers[index])
        if index == 0 and source is not parent:
            source_mean, source_scale = (source.tensors[key][0].astype(np.float64) for key in source.normalizer)
            parent_mean, parent_scale = (parent.tensors[key][0].astype(np.float64) for key in parent.normalizer)
            source_bias = source_bias.astype(np.float64) + source_weight @ ((parent_mean - source_mean) / source_scale)
            source_weight = source_weight.astype(np.float64) * (parent_scale / source_scale)
        old_outputs, old_inputs = source_weight.shape
        if old_outputs > outputs or old_inputs > inputs:
            raise ValueError("Requested width is smaller than the initialization.")
        with torch.no_grad():
            layer.weight[:old_outputs].zero_()
            layer.weight[:old_outputs, :old_inputs] = torch.from_numpy(source_weight)
            layer.bias[:old_outputs] = torch.from_numpy(source_bias)
        modules.append(layer)
        if index < len(sizes) - 2:
            modules.append(nn.ELU())
    return nn.Sequential(*modules)


def parity(actor: nn.Sequential, reference: InferenceSession, parent: Export, data: BankTensors) -> float:
    mean, denom = (torch.from_numpy(parent.tensors[key].copy()) for key in parent.normalizer)
    maximum = 0.0
    with torch.no_grad():
        for groups in data.values():
            for inputs, _ in groups.values():
                for entry in inputs[::max(1, len(inputs) // 9)][:10]:
                    raw = (entry.reshape(1, 98) * denom + mean).numpy()
                    expected = actor((torch.from_numpy(raw) - mean) / denom).numpy()[0]
                    observed = actor_action(reference, raw)
                    maximum = max(maximum, float(np.max(np.abs(expected - observed))))
    if maximum > 1e-5:
        raise ValueError(f"Actor action parity exceeded tolerance: {maximum}.")
    return maximum


def rms(actor: nn.Sequential, inputs: torch.Tensor, targets: torch.Tensor) -> float:
    error_sum = 0.0
    with torch.no_grad():
        for batch, expected in zip(inputs.split(1024), targets.split(1024), strict=True):
            error_sum += float((actor(batch) - expected).square().sum())
    return (error_sum / targets.numel()) ** 0.5


def save_actor(path: Path, actor: nn.Sequential, parent: Export, official: InferenceSession,
               optimizer: torch.optim.Optimizer, steps: int, report: dict, data: BankTensors) -> None:
    update = {key: value.detach().numpy().copy()
              for names, index in zip(parent.layers, (0, 2, 4, 6), strict=True)
              for key, value in zip(names, (actor[index].weight, actor[index].bias), strict=True)}
    norm = {key: torch.from_numpy(parent.tensors[key].copy()) for key in parent.normalizer}
    checkpoint = path.with_suffix(".pt")
    with checkpoint.open("xb") as stream:
        torch.save({"protocol": PROTOCOL, "actor": actor.state_dict(), "normalizer": norm, "step": steps,
                    "optimizer": optimizer.state_dict(), "parent_sha256": parent.digest}, stream)
    digest = parent.save(path, parent, update, PROTOCOL)
    native = load_compatible_actor(path, digest, official)
    report.update(onnx_sha256=digest, checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
                  max_action_error=parity(actor, native, parent, data))


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parent", nargs=2, required=True, metavar=("ONNX", "SHA256"))
    parser.add_argument("--bank", nargs=2, action="append", required=True, metavar=("NPZ", "MODES"))
    parser.add_argument("--initial", nargs=2, metavar=("ONNX", "SHA256"))
    parser.add_argument("--retention", type=float, default=32)
    parser.add_argument("--mode-weight", nargs=2, action="append", default=[], metavar=("MODE", "WEIGHT"))
    parser.add_argument("--seed", type=int, default=67333)
    parser.add_argument("--updates", type=int, default=3200)
    parser.add_argument("--save-every", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=0.00025)
    parser.add_argument("--width", choices=HIDDEN_WIDTHS, default="baseline")
    args = parser.parse_args()
    if torch.cuda.is_available():
        raise ValueError("This experiment must not expose CUDA.")
    if args.parent[1] == POLICY_SHA256 or (args.initial and args.initial[1] == POLICY_SHA256):
        raise ValueError("Unitree is a benchmark only, not a training actor.")
    if (args.updates < args.save_every or args.save_every <= 0 or not 0 < args.retention < float("inf") or args.updates % args.save_every
            or not 0 < args.learning_rate <= 0.001):
        raise ValueError("Use positive updates divisible by the save interval, retention and learning rate.")
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    sampler = torch.Generator(device="cpu").manual_seed(args.seed + 1)
    official = load_official_actor(DEFAULT_POLICY)
    parent = Export(Path(args.parent[0]), args.parent[1], official, allow_expanded=True)
    initial = Export(Path(args.initial[0]), args.initial[1], official, allow_expanded=True) if args.initial else parent
    domains, sources = read_banks(args.bank, parent)
    command_weights = {mode: 1.0 for mode in domains if mode not in PROTECTED_MODES}
    for mode, text in args.mode_weight:
        value = float(text)
        if mode not in command_weights or not isfinite(value) or value <= 0:
            raise ValueError("Mode weights apply to enabled non-forward modes and must be positive and finite.")
        command_weights[mode] = value
    args.output.mkdir(exist_ok=False)
    actor = initialized_actor(initial, parent, args.width)
    initial_error = parity(actor, initial.actor, parent, domains)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=args.learning_rate, weight_decay=0.0)
    grouped = [(mode, group, inputs, targets) for mode, groups in domains.items()
               for group, (inputs, targets) in groups.items()]
    grouped_modes = [mode for mode, *_ in grouped]
    batch = 64
    report = dict(protocol=PROTOCOL, parent=args.parent, initial=args.initial, sources=sources,
                  retention=args.retention, width=args.width, seed=args.seed, learning_rate=args.learning_rate,
                  updates=args.updates, save_every=args.save_every,
                  mode_weights=command_weights, initial_action_error=initial_error, candidates={})
    for step in range(1, args.updates + 1):
        rows = [torch.randint(len(inputs), (batch,), generator=sampler) for _, _, inputs, _ in grouped]
        inputs = torch.cat([inputs[indices] for (_, _, inputs, _), indices in zip(grouped, rows, strict=True)])
        targets = [targets[indices] for (_, _, _, targets), indices in zip(grouped, rows, strict=True)]
        predictions = actor(inputs).split(batch)
        losses: defaultdict[str, list[torch.Tensor]] = defaultdict(list)
        for mode, predicted, actual in zip(grouped_modes, predictions, targets, strict=True):
            losses[mode].append(functional.mse_loss(predicted, actual))
        by_mode = {mode: torch.stack(items).mean() for mode, items in losses.items()}
        protected = torch.stack([loss for mode, loss in by_mode.items() if mode in PROTECTED_MODES]).mean()
        commands = sum(by_mode[mode] * weight for mode, weight in command_weights.items()) / sum(command_weights.values())
        loss = commands + args.retention * protected
        if not loss.isfinite():
            raise ValueError("Nonfinite training loss.")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 4.0)
        optimizer.step()
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate * (1 - 0.88 * step / args.updates)
        if step % args.save_every:
            continue
        path = args.output / f"model_{step}.onnx"
        metrics = {name: rms(actor, inputs, targets) for _, name, inputs, targets in grouped}
        entry = {"step": step, "rms": metrics}
        save_actor(path, actor, parent, official, optimizer, step, entry, domains)
        report["candidates"][path.name] = entry
        path.with_suffix(".json").write_text(json.dumps(entry, indent=2, allow_nan=False) + "\n")
        print(path, {label: round(value, 5) for label, value in metrics.items()}, flush=True)
    (args.output / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
