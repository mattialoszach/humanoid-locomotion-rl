"""Check the two trusted run directories from the CUDA smoke and resume."""

import argparse
import math
from pathlib import Path

import onnx
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def inspect_run(run: Path) -> tuple[int, set[int], tuple[int, int]]:
    checkpoints = list(run.glob("model_*.pt"))
    assert len(checkpoints) == 1, checkpoints
    state = torch.load(checkpoints[0], map_location="cpu", weights_only=True)

    normalizer_counts = []
    for role in ("actor", "critic"):
        tensors = state[f"{role}_state_dict"]
        assert all(torch.isfinite(tensor).all().item() for tensor in tensors.values())
        normalizer_counts.append(int(tensors["obs_normalizer.count"].item()))

    optimizer = state["optimizer_state_dict"]["state"]
    optimizer_steps = {int(parameter["step"].item()) for parameter in optimizer.values()}
    assert optimizer_steps
    assert all(
        torch.isfinite(tensor).all().item()
        for parameter in optimizer.values()
        for tensor in parameter.values()
    )

    policy = run / "policy.onnx"
    onnx.checker.check_model(str(policy), full_check=True)
    graph = onnx.load(policy, load_external_data=False).graph
    assert graph.input[0].type.tensor_type.shape.dim[-1].dim_value == 98
    assert graph.output[0].type.tensor_type.shape.dim[-1].dim_value == 29
    external_data = [tensor.name for tensor in graph.initializer if tensor.external_data]

    assert (run / "params/env.yaml").is_file()
    assert (run / "params/agent.yaml").is_file()
    events = EventAccumulator(str(run)).Reload()
    loss_tags = [tag for tag in events.Tags()["scalars"] if tag.startswith("Loss/")]
    assert loss_tags
    for tag in events.Tags()["scalars"]:
        assert all(math.isfinite(event.value) for event in events.Scalars(tag)), tag

    counter = state["infos"]["env_state"]["common_step_counter"]
    print(
        f"{run.name}: curriculum={counter}, optimizer={sorted(optimizer_steps)}, "
        f"normalizers={normalizer_counts}, finite losses={loss_tags}, "
        f"ONNX external tensors={external_data}"
    )
    return counter, optimizer_steps, (normalizer_counts[0], normalizer_counts[1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fresh", type=Path)
    parser.add_argument("resumed", type=Path)
    args = parser.parse_args()

    fresh_counter, fresh_steps, fresh_counts = inspect_run(args.fresh)
    resumed_counter, resumed_steps, resumed_counts = inspect_run(args.resumed)
    assert (fresh_counter, resumed_counter) == (24, 48)
    assert fresh_steps == {20} and resumed_steps == {40}
    assert all(before > 0 and after > before for before, after in zip(fresh_counts, resumed_counts))


if __name__ == "__main__":
    main()
