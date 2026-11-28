"""Training-only action trust regions for the retained G1 actor."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from rsl_rl.modules import EmpiricalNormalization
from torch import nn
from torch.nn import functional

if TYPE_CHECKING:
    from rsl_rl.algorithms import PPO

ANCHOR_RMS_LIMIT = 0.0015
ANCHOR_DAMPING = 32.0
REGIMES = ("walking", "standing")
TRANSITION_REGIMES = ("stopping", "restarting")
OUTPUT_PARAMETERS = frozenset(("mlp.6.weight", "mlp.6.bias"))
PENULTIMATE_PARAMETERS = frozenset(("mlp.4.weight", "mlp.4.bias"))


def augmented(features: torch.Tensor) -> torch.Tensor:
    return torch.cat((features, torch.ones_like(features[:, :1])), dim=1)


def anchor_gram(features: torch.Tensor) -> torch.Tensor:
    return features.T @ features / len(features)


def anchor_damping(grams: list[torch.Tensor]) -> torch.Tensor:
    mean = torch.stack(grams).mean(dim=0)
    identity = torch.eye(len(mean), device=mean.device, dtype=mean.dtype)
    return torch.linalg.solve(identity + ANCHOR_DAMPING * mean / mean.diag().mean(), identity).float()


def read_observations(path: Path, expected_sha256: str, regimes: tuple[str, ...]) -> tuple[np.ndarray, ...]:
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("Retention bank checksum mismatch.")
    with np.load(BytesIO(payload), allow_pickle=False) as bank:
        if set(bank.files) != set(regimes):
            raise ValueError(f"Expected observation regimes {regimes}.")
        observations = tuple(bank[name] for name in regimes)
    for name, regime in zip(regimes, observations, strict=True):
        if (regime.ndim != 2 or regime.shape[1] != 98 or regime.shape[0] < 128
                or regime.dtype != np.float32 or not np.isfinite(regime).all()
                or np.any(regime[:, 7:9] != 0)):
            raise ValueError(f"Unexpected {name} observation bank.")
    return observations


def read_bank(path: Path, expected_sha256: str) -> tuple[np.ndarray, ...]:
    observations = read_observations(path, expected_sha256, REGIMES)
    if not (np.all(observations[0][:, 6] > 0) and np.all(observations[1][:, 6:11] == 0)):
        raise ValueError("Expected forward walking and exact zero-command standing.")
    return observations


def read_transition_bank(path: Path, expected_sha256: str) -> tuple[np.ndarray, ...]:
    observations = read_observations(path, expected_sha256, TRANSITION_REGIMES)
    if not (np.all(observations[0][:, 6:11] == 0) and np.all(observations[1][:, 6] > 0)):
        raise ValueError("Expected forward stopping and restarting observations.")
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
    retained = OUTPUT_PARAMETERS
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
    def __init__(self, algorithm: PPO, bank: tuple[np.ndarray, ...], regimes: tuple[str, ...] = REGIMES) -> None:
        if len(bank) != len(regimes):
            raise ValueError("Each retention bank must have a regime name.")
        self.regimes = regimes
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
        with torch.no_grad():
            self.parent = self.parameters().clone()
            hidden = nn.Sequential(*layers[:-1])
            grams = []
            for observations in bank:
                features = hidden(actor.obs_normalizer(torch.from_numpy(observations).to(self.output.weight.device)))
                grams.append(anchor_gram(augmented(features.double())))
            self.grams = torch.stack(grams).float()
            self.damping = anchor_damping(grams)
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
        return self.checked_report(self.action_rms(self.parameters() - self.parent))

    def checked_report(self, rms: torch.Tensor) -> dict[str, float]:
        values = rms.tolist()
        if not all(0 <= value <= ANCHOR_RMS_LIMIT + 1e-6 for value in values):
            raise ValueError(f"Actor exceeded its action trust-region bound: {values}.")
        return dict(zip(self.regimes, values, strict=True))


class PenultimateWalkRetention(WalkRetention):
    @torch.no_grad()
    def __init__(self, algorithm: PPO, bank: tuple[np.ndarray, ...], regimes: tuple[str, ...] = REGIMES) -> None:
        super().__init__(algorithm, bank, regimes)
        actor = algorithm.actor
        self.hidden = actor.mlp[4]
        if (self.hidden.in_features, self.hidden.out_features) != (256, 128) or self.hidden.bias is None:
            raise ValueError("Unexpected last hidden affine layer.")
        self.hidden.requires_grad_(True)
        self.hidden_parent = self.hidden_parameters()
        prefix = nn.Sequential(*tuple(actor.mlp)[:4])
        self.inputs = tuple(prefix(actor.obs_normalizer(torch.from_numpy(regime).to(self.output.weight.device)))
                            for regime in bank)
        self.hidden_damping = anchor_damping([anchor_gram(augmented(features.double())) for features in self.inputs])
        self.reference = tuple(self.predict(features, self.hidden_parent, self.parent) for features in self.inputs)

    def hidden_parameters(self) -> torch.Tensor:
        return torch.cat((self.hidden.weight, self.hidden.bias[:, None]), dim=1)

    @staticmethod
    def predict(features: torch.Tensor, hidden: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        activation = functional.elu(functional.linear(features, hidden[:, :-1], hidden[:, -1]))
        return functional.linear(activation, output[:, :-1], output[:, -1])

    def measured_rms(self, hidden: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        return torch.stack([(self.predict(features, hidden, output) - reference).square().mean().sqrt()
                            for features, reference in zip(self.inputs, self.reference, strict=True)])

    @torch.no_grad()
    def before_step(self, optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict) -> None:
        super().before_step(optimizer, args, kwargs)
        self.hidden_before = self.hidden_parameters()

    @torch.no_grad()
    def after_step(self, optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict) -> None:
        output_delta = self.before - self.parent + (self.parameters() - self.before) @ self.damping
        hidden_delta = (self.hidden_before - self.hidden_parent
                        + (self.hidden_parameters() - self.hidden_before) @ self.hidden_damping)
        scale = 1.0
        for _ in range(12):
            hidden = self.hidden_parent + scale * hidden_delta
            output = self.parent + scale * output_delta
            rms = float(self.measured_rms(hidden, output).max())
            if not np.isfinite(rms):
                raise ValueError("Nonfinite penultimate-layer action drift.")
            if rms <= ANCHOR_RMS_LIMIT:
                self.hidden.weight.copy_(hidden[:, :-1])
                self.hidden.bias.copy_(hidden[:, -1])
                self.output.weight.copy_(output[:, :-1])
                self.output.bias.copy_(output[:, -1])
                return
            scale *= min(0.999, 0.999 * ANCHOR_RMS_LIMIT / rms)
        raise ValueError("Could not project penultimate-layer update into the action trust region.")

    @torch.no_grad()
    def report(self) -> dict[str, float]:
        return self.checked_report(self.measured_rms(self.hidden_parameters(), self.parameters()))
