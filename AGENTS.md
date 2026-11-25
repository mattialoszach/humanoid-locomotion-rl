# Project instructions

- Work one milestone at a time. Start with the smallest measurable change; document the hypothesis, evidence, and limits. Do not start a GPU job or provision a paid RunPod instance without explicit user approval.
- Commit each coherent, validated milestone as you go. Review the staged diff, use a short, descriptive commit message, and keep unrelated or unfinished changes out of the commit.
- V1 is flat-ground simulation only. No physical robot integration, rough-terrain task, or custom production PPO. Keep local code free of CUDA, Warp, Torch, and training-framework imports; extend upstream task interfaces on the Linux side instead of forking the training stack.
- Treat the pinned source revision, joint names/addresses, coordinate frames, clocks, and actuator semantics as explicit contracts. Never silently substitute models, gains, friction, limits, solver settings, or nominal poses. Do not fix the floating base to claim balance.
- Use typed Python, small modules, resolved configs, and relative paths. Keep downloaded upstream assets, secrets, generated checkpoints, policies, and experiment outputs out of Git. Retain original asset licenses; record artifact sources and checksums.
- From the repo root, validate with `uv sync --locked` and `uv run --locked python -m unittest discover -s tests -v` after fetching the README's pinned models. Run a short headless smoke after simulation changes; use `mjpython` to verify viewer changes on macOS when possible. Report tests actually executed, not proposed ones.
- Keep [architecture](docs/architecture.md), [model semantics](docs/g1-model.md), and [remote plans](docs/runpod.md) in sync with changes. Keep the raw preview and policy-compatible inference environment clearly distinguished.
