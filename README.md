# Humanoid Locomotion RL

A simulation-only research project to teach a 29-actuator Unitree G1 to stand, recover from small pushes, and track planar velocity commands. Develop, debug, and eventually run policies on Apple Silicon with native MuJoCo. Train on NVIDIA Linux with Unitree RL MJLab, MuJoCo Warp, and RSL-RL PPO, subject to the [RunPod preflight](docs/runpod.md#preflight).

**M6 unified commands passed.** One [accepted actor](docs/commands.md#unified-policy-passes-the-frozen-m6-gate) preserves the prior walking, standing and push gates and passes all 18 forward stops, 18 forward restarts, 3 reverse stops, 6 lateral stops and 6 turns. The same actor passes all 100 frozen cross-mode episodes on native MuJoCo CPU. See the [acceptance manifest](experiments/g1_m6_acceptance.json) for checksummed artifacts. Unitree is a comparison benchmark only.

**M7 robustness measured.** The actor passed 100/100 new nominal episodes and 20/20 held-out standing pushes. Reverse and lateral stops were less reliable under changes to mass, actuator gains, and sensor calibration. See the [800-trial CPU sweep](docs/robustness.md#results).

## Training progress

![Nine stages of G1 training, from early falls to forward walking, alongside the original Unitree policy](docs/media/g1-learning-progress.gif)

Nine training snapshots, from the first update to the M4 walking baseline at 6,256 updates, run alongside the original Unitree policy. Each gets the same +0.75 m/s forward command for up to 10 seconds. A panel freezes if the robot loses balance. The M4 walking baseline is at the bottom center, with the original Unitree policy to its right. [Checkpoint sources and scores](docs/official-baseline.md#learning-progress-replay)

## Run the final policy on CPU

**M8 local inference passed.** The [offline demo](docs/local-inference.md) loads the accepted actor on its checksummed nominal flat scene, not the raw preview. Use arrow keys to move and Enter to stand without toggling MuJoCo's scene settings, or schedule inputs and save JSON, CSV, and optional MP4 headlessly. After installation, the demo runs from a portable bundle without RunPod or network access. Follow the [bundle setup](docs/local-inference.md#prepare-the-bundle) first; the final policy and resolved scene are not in Git.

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
- The macOS viewer opens paused. Press **Space** to run/pause and **6** to reset. Inspect actuator controls in the viewer's Control panel. Use `--assets /path/to/xmls` after a subcommand if the assets are stored elsewhere. No assets are downloaded implicitly.
- Add `--pd` to start and reset at the nominal home joint angles and apply bounded PD each physics step. This mode owns all motor controls and cannot be combined with `--torque`. The base is still free and the robot still falls. Without `--pd`, the viewer uses the raw preview pose and default zero torque.

## Official policy check (CPU)

After the pinned checkout above, fetch the bundled actor and run the offline probes:

```sh
git -C third_party/unitree_rl_mjlab sparse-checkout add \
  /deploy/robots/g1/config/policy/velocity/v0/exported/policy.onnx
uv run --locked --extra policy humanoid policy-check
```

This checks the exact policy bytes, ordered tensor interface, and repeatable action response to synthetic observations. It never loads a MuJoCo scene or sends actions to actuators. See the [results and limits](docs/official-baseline.md).

## Watch the G1 walk in MuJoCo

If `artifacts/g1-reference/nominal-v1/` is missing, follow the [reference capture recipe](docs/official-baseline.md#upstream-flat-task-reference) first. From the repository root on macOS, open the original Unitree policy at the forward command shown in the GIF.

```sh
uv run --locked --extra policy mjpython -m humanoid_learning policy-run --viewer --seconds 10 --forward-mps 0.75
```

Open the M4 walking baseline from the training GIF at +0.75 m/s with its recorded ONNX checksum. To score the newer M5 policy, use the [M5 evaluation commands](docs/standing.md#fast-forward-pilot-and-m5-acceptance).

```sh
trained_policy=artifacts/g1-training/g1-curriculum-u2v56qi7vqtj6n/adaptive-resume-6205/transfer/policy.onnx
uv run --locked --extra policy mjpython -m humanoid_learning policy-run \
  --viewer --seconds 10 --forward-mps 0.75 --candidate "$trained_policy" \
  --candidate-sha256 fefb76dbcf341a98bd3445e2ae9397f1a83e8d93e8ed0ed5d3d45a1873149ad7
```

The viewer opens paused after a two-second check against the original Unitree run. Click the window and press **Space** to start or pause, and **6** to reset at the selected speed. The viewer pauses at the requested duration or at 70° of tilt. `--seconds` accepts 2–20 (default 2) and `--forward-mps` defaults to +0.5 m/s. Omit `--viewer` for headless playback. Use `policy-eval` to score a policy.

## Compare walking performance

With the same policy and reference bundle, run the headless CPU comparison suite:

```sh
uv run --locked --extra policy humanoid policy-eval
```

This reports falls, forward-speed error and sideways drift for three 10-second walks. Add `--candidate PATH --candidate-sha256 SHA256` to compare a verified ONNX export with the original Unitree policy on the same walks. [How the walking tests are scored](docs/official-baseline.md#m4-forward-comparison)

`uv run --locked --extra policy humanoid policy-stand-eval` checks zero-command standing, reset tilts, and push recovery on CPU. It accepts the same candidate flags. [Standing protocol](docs/standing.md)

`uv run --locked --extra policy humanoid policy-stop-eval` scores nine continuous forward-to-zero transitions on CPU. It accepts the same candidate flags. [Walk-to-stop protocol and results](docs/commands.md)

## Project notes

- [Framework assessment, architecture, roadmap, and V1 acceptance](docs/architecture.md)
- [G1 model, coordinates, and how to interpret telemetry](docs/g1-model.md)
- [RunPod environment and artifact plan](docs/runpod.md)
