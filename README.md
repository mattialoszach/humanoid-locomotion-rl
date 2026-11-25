# Humanoid Locomotion RL

A simulation-only research project to teach a 29-actuator Unitree G1 to stand, recover from small pushes, and track planar velocity commands. Develop, debug, and eventually run policies on Apple Silicon with native MuJoCo. Train on NVIDIA Linux with Unitree RL MJLab, MuJoCo Warp, and RSL-RL PPO, subject to the [RunPod preflight](docs/runpod.md#preflight).

**Status:** The RunPod preflight and 512-world profile passed. The bundled Unitree actor completed a two-second CPU reference rollout in the upstream flat task. Native closed-loop playback and baseline training are still pending. The native preview is not the policy inference scene.

## Local quickstart

Use `uv` (tested with 0.13.8) and Git from the repository root. The local lock installs MuJoCo and NumPy, not PyTorch, Warp, CUDA, or Isaac Sim. A standalone MuJoCo app does not install the Python bindings into this environment.

```sh
uv sync --locked
git clone --filter=blob:none --no-checkout https://github.com/unitreerobotics/unitree_rl_mjlab.git third_party/unitree_rl_mjlab
git -C third_party/unitree_rl_mjlab sparse-checkout set --no-cone /LICENCE '/src/assets/robots/unitree_g1/xmls/**'
git -C third_party/unitree_rl_mjlab checkout --detach 1425b15f73bd4095f0df53709d7c389c3eb9e790

uv run --locked humanoid inspect --joint left_knee_joint
uv run --locked humanoid inspect --compare-training-xml
uv run --locked humanoid simulate --steps 500 --joint left_knee_joint --torque 5
uv run --locked humanoid simulate --steps 500 --push 25 0 0 --push-steps 50
uv run --locked humanoid baseline
uv run --locked mjpython -m humanoid_learning simulate --viewer
uv run --locked mjpython -m humanoid_learning simulate --viewer --pd
uv run --locked python -m unittest discover -s tests -v
```

- `inspect` emits JSON, including the preview reset state and the compiled model's joint, body, and collider properties. Use `--compare-training-xml` on an unfiltered inspection to compare the two MJCF inputs.
- `simulate` emits the final joint and contact state in headless mode. `--joint` filters telemetry and, with `--torque`, applies constant joint torque in N·m. `--push` applies a world-frame force in N to the pelvis CoM for the first `--push-steps` physics steps (default: one).
- `baseline` emits four matched five-second trials: zero torque and bounded home-pose PD, each under gravity alone and with one forward push. It verifies the pinned preview XML and reports the resolved joint settings, tracking, contact, and fall metrics. See the [experiment results](docs/classical-baseline.md).
- The macOS viewer opens paused. Press **Space** to run/pause and **R** to reset. Inspect actuator controls in the viewer's Control panel. Use `--assets /path/to/xmls` after a subcommand if the assets are stored elsewhere. No assets are downloaded implicitly.
- Add `--pd` to start and reset at the nominal home joint angles and apply bounded PD each physics step. This mode owns all motor controls and cannot be combined with `--torque`. The base is still free and the robot still falls. Without `--pd`, the viewer uses the raw preview pose and default zero torque.

## Official policy check (CPU)

After the pinned checkout above, fetch the bundled actor and run the offline probes:

```sh
git -C third_party/unitree_rl_mjlab sparse-checkout add \
  /deploy/robots/g1/config/policy/velocity/v0/exported/policy.onnx
uv run --locked --extra policy humanoid policy-check
```

This checks the exact policy bytes, ordered tensor interface, and repeatable action response to synthetic observations. It never loads a MuJoCo scene or sends actions to actuators. See the [results and limits](docs/official-baseline.md).

See the [closed-loop reference recipe](docs/official-baseline.md#upstream-flat-task-reference) to capture the resolved scene and upstream rollout in a separate environment on Apple Silicon. This is not yet an interactive policy viewer.

## Project notes

- [Framework assessment, architecture, roadmap, and V1 acceptance](docs/architecture.md)
- [G1 model, coordinates, and how to interpret telemetry](docs/g1-model.md)
- [RunPod environment and artifact plan](docs/runpod.md)
