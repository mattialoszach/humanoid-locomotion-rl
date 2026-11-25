# RunPod plan (Milestone 3, not provisioned)

Keep Linux training independent from the root `uv.lock`. Start with a single NVIDIA CUDA-capable GPU on an Ubuntu 22.04 x86_64 image, Python 3.11, CUDA 12.8 PyTorch wheels and the CUDA 12 Warp build. This is a candidate matrix, not a tested container. Choose a driver with full CUDA 12.8 support for the selected GPU; do not assume Unitree's older generic 550 recommendation works with every CUDA 12.8 JIT path. Record image digest, Python patch version, PyTorch/Warp build and GPU/driver, then publish a separate resolved Linux lock at Milestone 3.

## Candidate pins

| Dependency | Candidate and source |
| --- | --- |
| Unitree RL MJLab | `1425b15f73bd4095f0df53709d7c389c3eb9e790`, editable checkout; see [installation](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/1425b15f73bd4095f0df53709d7c389c3eb9e790/doc/setup_en.md) and [setup.py](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/1425b15f73bd4095f0df53709d7c389c3eb9e790/setup.py). |
| MJLab / RSL-RL | `mjlab==1.2.0` (source tag `5af32e378dcb93c9e881ace83cc5a3f5d373fe60`), `rsl-rl-lib==5.0.1`; see [MJLab metadata](https://github.com/mujocolab/mjlab/blob/v1.2.0/pyproject.toml). |
| MuJoCo / MJWarp | Start with `mujoco==3.5.0` to match the native binding, and the vendor pin `mujoco-warp==3.5.0`. Do not reuse the MJLab development lock verbatim: it selects a MuJoCo nightly and a different Warp-engine revision. |
| Warp and Torch | Start with [Warp `1.12.0+cu12` x86_64 wheel](https://github.com/NVIDIA/warp/releases/tag/v1.12.0) and `torch==2.9.0+cu128` from PyTorch's CUDA 12.8 wheel index. Validate the combination on the actual GPU. See [NVIDIA's driver compatibility notes](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html) for JIT caveats. |
| Explicit SciPy | `scipy==1.16.3`. Importing published MJLab 1.2.0 failed without SciPy: its terrain module imports `scipy.interpolate` although the wheel does not declare SciPy. |

An isolated Darwin CPU preflight with the corresponding CPU Torch/Warp wheels, Python 3.12 and explicit SciPy confirmed `--help`, one-world initialization, reset, and a finite zero-action step. No optimizer, CUDA runtime, Pod, checkpoint save/resume or policy rollout was exercised. This smoke did not change the local project's lock.

The [classical PD experiment](classical-baseline.md) is native-preview evidence only. Its tracking and falls do not validate or change the remote task, reset, actuators, or policy parity gates. Milestone 3 remains unprovisioned and requires approval before renting a Pod or starting a GPU job.

## Preflight

1. **After approval**, attach a [RunPod Secure Cloud network volume](https://docs.runpod.io/storage/network-volumes) at Pod creation (normally `/workspace`; check the mount). Keep the upstream checkout on the mounted volume or link its `logs/` into it: Unitree's trainer writes relative to the checkout working directory. Write checkpoints/logs to a run-specific directory and back them up off-Pod; don't treat container disk as persistent storage.
2. Run `nvidia-smi`, check that `torch.cuda.is_available()` is true, print `torch.version.cuda` and compute capability, then run a small Warp CUDA kernel. Verify the pinned task registry and resolved CLI using `python scripts/train.py Unitree-G1-Flat --help` **from the Unitree checkout**. Check MJCF assembly and observation/action dimensions, privileged slices, and decimation before running training. Do not silently use CPU if CUDA fails.
3. After a budget is approved, smoke with tens of worlds and one iteration, no video. Verify finite observations/rewards/losses, actual GPU use, logs, checkpoint, ONNX and any sidecar data. Test resume on a fresh process using exact checkpoint/run selection. If the suite cannot pass with the declared pins, isolate dependency vs task mismatches before choosing an explicit patch or the standalone MJLab fallback.

Commands to validate on the pinned Pod; only `--help` has run (in the CPU preflight):

```sh
python scripts/train.py Unitree-G1-Flat --help
python scripts/train.py Unitree-G1-Flat --gpu-ids 0 --env.scene.num-envs=32 --agent.logger=tensorboard --agent.seed=42 --agent.max-iterations=1
python scripts/train.py Unitree-G1-Flat --gpu-ids 0 --env.scene.num-envs=32 --agent.logger=tensorboard --agent.resume=True --agent.load-run='^EXACT_RUN_DIRECTORY$' --agent.load-checkpoint='^model_0\.pt$' --agent.max-iterations=1
```

Use the actual saved model name, not necessarily `model_0.pt`, and the same settings as the source run. Unitree calls `runner.load` and then `learn` in a **new** log directory. Verify optimizer/normalizer and curriculum counter restoration; neither the ability to load a checkpoint nor a saved seed implies bit-identical environment/RNG continuation after interruption. Preserve the parent checkpoint reference. Confirm Tyro boolean spelling against `--help` and the pinned environment before operating the command.

## Artifacts and observability

- Next approved benchmark: warm up JIT/CUDA graphs, measure environment-only transitions/s, physics steps/s (report decimation), end-to-end transitions/s including PPO, peak allocated VRAM, GPU utilization, and elapsed time at 512, 1024, 2048 and 4096 worlds when memory allows. Hold rollout lengths, scene, solver and logging fixed. Watch contact/constraint overflow as well as CUDA OOM. Don't infer our results from upstream benchmark charts.
- Record resolved `params/env.yaml` and `params/agent.yaml`, run/parent IDs, seed, repo/framework commits, model and asset hashes, image and GPU details, lock, simulator settings, flags, duration and versioned metrics. Use TensorBoard for decomposed rewards, episode stats, losses, throughput and eval numbers; GPU sampling with `nvidia-smi` or equivalent. Keep W&B optional.
- Preserve the exact `.pt` for resuming, `policy.onnx` and any external data for CPU inference, plus scene MJCF/meshes and a manifest. Unitree's velocity runner writes the same ONNX name on saves; copy it alongside the corresponding checkpoint under an immutable ID rather than assuming a later export matches an old `.pt`. Start with MJLab's `Scene.write` export mechanism; check that the exported model includes resolved simulator/actuator settings and serialize any remaining overrides explicitly.
- Transfer an artifact bundle over SSH with `rsync` or via persistent object storage, verify SHA-256 checksums locally, then run schema, native-physics and parity tests before playback. The manifest needs phase clock, bounds, gravity and frame conventions, normalization, actions and command definitions in addition to hashes. Never load an untrusted PyTorch checkpoint (the upstream Python loader is not a sandbox). No credentials or binary run outputs in Git.
