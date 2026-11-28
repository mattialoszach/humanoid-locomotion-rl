"""Training-only output-layer trust region around our accepted M5 actor."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from rsl_rl.modules import EmpiricalNormalization
from torch import nn

if TYPE_CHECKING:
    from rsl_rl.algorithms import PPO

ANCHOR_RMS_LIMIT = 0.0015
ANCHOR_DAMPING = 32.0
REGIMES = ("walking", "standing")


def read_bank(path: Path, expected_sha256: str) -> tuple[np.ndarray, ...]:
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("Walking retention bank checksum mismatch.")
    with np.load(BytesIO(payload), allow_pickle=False) as bank:
        if set(bank.files) != set(REGIMES):
            raise ValueError("Expected a walking and a standing observation bank.")
        observations = tuple(bank[name] for name in REGIMES)
    for name, regime in zip(REGIMES, observations, strict=True):
        if (regime.ndim != 2 or regime.shape[1] != 98 or regime.shape[0] < 128
                or regime.dtype != np.float32 or not np.isfinite(regime).all()
                or np.any(regime[:, 7:9] != 0)):
            raise ValueError(f"Unexpected {name} observation bank.")
    if not (np.all(observations[0][:, 6] > 0) and np.all(observations[1][:, 6:11] == 0)):
        raise ValueError("Expected forward walking and exact zero-command standing.")
    return observations


@torch.no_grad()
def warm_start(algorithm: PPO, path: Path, expected_sha256: str) -> None:
    import onnx
    from onnx import numpy_helper

    payload = path.read_bytes()
    if sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("Retained warm-start checksum mismatch.")
    graph = onnx.load_model_from_string(payload).graph
    if (tuple(node.op_type for node in graph.node) != ("Sub", "Div", "Gemm", "Elu", "Gemm", "Elu", "Gemm", "Elu", "Gemm")
            or any(tensor.external_data for tensor in graph.initializer)):
        raise ValueError("Expected one self-contained normalized MLP for warm start.")
    tensors = {tensor.name: numpy_helper.to_array(tensor) for tensor in graph.initializer}
    actor = algorithm.actor
    if not isinstance(actor.obs_normalizer, EmpiricalNormalization):
        raise ValueError("Expected the M5 actor normalizer.")
    normalizer = actor.obs_normalizer
    retained = {"mlp.6.weight", "mlp.6.bias"}
    unchanged = {graph.node[0].input[1]: normalizer._mean,
                 graph.node[1].input[1]: normalizer._std + normalizer.eps,
                 **{name: parameter for name, parameter in actor.named_parameters()
                    if name.startswith("mlp.") and name not in retained}}
    if set(tensors) != set(unchanged) | retained or any(
        not np.array_equal(parameter.cpu().numpy(), tensors[name]) for name, parameter in unchanged.items()
    ):
        raise ValueError("Warm-start export did not preserve M5 hidden weights and normalization.")
    for name in sorted(retained):
        parameter = actor.get_parameter(name)
        value = tensors[name]
        if value.shape != tuple(parameter.shape) or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Unexpected warm-start initializer: {name}.")
        parameter.copy_(torch.as_tensor(value.copy(), device=parameter.device))


class WalkRetention:
    def __init__(self, algorithm: PPO, bank: tuple[np.ndarray, ...]) -> None:
        actor = algorithm.actor
        layers = tuple(actor.mlp)
        if tuple(type(layer) for layer in layers) != (nn.Linear, nn.ELU) * 3 + (nn.Linear,):
            raise ValueError("Expected the M5 four-layer ELU MLP.")
        if not isinstance(actor.obs_normalizer, EmpiricalNormalization) or actor.distribution is None:
            raise ValueError("Expected the M5 normalizer and training action distribution.")
        self.output = layers[-1]
        if (self.output.in_features, self.output.out_features) != (128, 29) or self.output.bias is None:
            raise ValueError("Unexpected output dimensions.")
        actor.requires_grad_(False)
        self.output.requires_grad_(True)
        actor.obs_normalizer.until = int(actor.obs_normalizer.count)
        device = self.output.weight.device
        with torch.no_grad():
            self.parent = self.parameters().clone()
            hidden = nn.Sequential(*layers[:-1])
            grams = []
            for observations in bank:
                features = hidden(actor.obs_normalizer(torch.from_numpy(observations).to(device))).double()
                features = torch.cat((features, torch.ones_like(features[:, :1])), dim=1)
                grams.append(features.T @ features / len(features))
            self.grams = torch.stack(grams).float()
            mean = torch.stack(grams).mean(dim=0)
            identity = torch.eye(len(mean), device=device, dtype=mean.dtype)
            self.damping = torch.linalg.solve(identity + ANCHOR_DAMPING * mean / mean.diag().mean(), identity).float()
        self.before = self.parent
        self.pre_hook = algorithm.optimizer.register_step_pre_hook(self.before_step)
        self.post_hook = algorithm.optimizer.register_step_post_hook(self.after_step)

    def parameters(self) -> torch.Tensor:
        return torch.cat((self.output.weight, self.output.bias[:, None]), dim=1)

    def action_rms(self, delta: torch.Tensor) -> torch.Tensor:
        return ((delta * (delta @ self.grams)).sum(dim=-1).mean(dim=-1).clamp_min(0)).sqrt()

    @torch.no_grad()
    def before_step(self, optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict) -> None:
        self.before = self.parameters()

    @torch.no_grad()
    def after_step(self, optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict) -> None:
        step = (self.parameters() - self.before) @ self.damping
        delta = self.before - self.parent + step
        scale = (self.action_rms(delta).max() / ANCHOR_RMS_LIMIT).clamp_min(1).reciprocal()
        retained = self.parent + delta * scale
        self.output.weight.copy_(retained[:, :-1])
        self.output.bias.copy_(retained[:, -1])

    @torch.no_grad()
    def report(self) -> dict[str, float]:
        values = self.action_rms(self.parameters() - self.parent).tolist()
        if not all(0 <= value <= ANCHOR_RMS_LIMIT + 1e-6 for value in values):
            raise ValueError(f"Actor exceeded its action trust-region bound: {values}.")
        return dict(zip(REGIMES, values, strict=True))
