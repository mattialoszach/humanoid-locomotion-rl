# RunPod preflight and training

Keep Linux training independent from the root `uv.lock`. The [Linux runtime lock](../remote/requirements-cu128.lock) resolves the [declared inputs](../remote/requirements-cu128.in) for Linux x86_64 / Python 3.11. Use a driver that supports both CUDA builds and the selected GPU; do not assume Unitree's older generic 550 recommendation covers all JIT paths.

## Runtime pins

| Dependency | Pin and source |
| --- | --- |
| RunPod image | `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2204`; registry Linux amd64 manifest `sha256:12434d45ed37678000e0eb33176652a306c4a62e32ef7a61e9a33444a5de40bb`. Use that digest to pin a new Pod; the first Pod was configured by tag. Its bundled Torch is not used. |
| Unitree RL MJLab | `1425b15f73bd4095f0df53709d7c389c3eb9e790`, editable checkout; see [installation](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/1425b15f73bd4095f0df53709d7c389c3eb9e790/doc/setup_en.md) and [setup.py](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/1425b15f73bd4095f0df53709d7c389c3eb9e790/setup.py). |
| MJLab / RSL-RL | `mjlab==1.2.0` (source tag `5af32e378dcb93c9e881ace83cc5a3f5d373fe60`), `rsl-rl-lib==5.0.1`; see [MJLab metadata](https://github.com/mujocolab/mjlab/blob/v1.2.0/pyproject.toml). |
| MuJoCo / MJWarp | `mujoco==3.5.0` matches the native binding; `mujoco-warp==3.5.0` matches Unitree. Do not reuse the MJLab development lock verbatim: it selects a MuJoCo nightly and a different Warp-engine revision. |
| Warp and Torch | [Warp `1.12.0+cu12` x86_64 wheel](https://github.com/NVIDIA/warp/releases/tag/v1.12.0) and `torch==2.9.0+cu128` from PyTorch's CUDA 12.8 wheel index. Both URLs and hashes are in the lock. See [NVIDIA's driver compatibility notes](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html) for JIT caveats. |
| Explicit SciPy | `scipy==1.16.3`. Importing published MJLab 1.2.0 failed without SciPy: its terrain module imports `scipy.interpolate` although the wheel does not declare SciPy. |

An isolated Darwin CPU preflight with the corresponding CPU Torch/Warp wheels, Python 3.12 and explicit SciPy confirmed `--help`, one-world initialization, reset, and a finite zero-action step. No optimizer, CUDA runtime, Pod, checkpoint save/resume or policy rollout was exercised. This smoke did not change the local project's lock.

The [classical PD experiment and viewer](classical-baseline.md) use only the native preview. They do not validate or change the remote task, reset, actuators, or policy parity gates. Provisioning and GPU jobs require explicit approval.

## Preflight

1. **After approval**, attach a [RunPod Secure Cloud network volume](https://docs.runpod.io/storage/network-volumes) at Pod creation (normally `/workspace`; check the mount). Keep the isolated venv and `uv` cache on container disk for install speed. Put a dedicated upstream checkout on the volume or link its `logs/` into it: Unitree's trainer writes relative to the checkout working directory. Back up artifacts off-Pod.
2. From a Linux copy of this repo beside the pinned Unitree checkout, run the setup below. Check `nvidia-smi`, then run the CUDA probe and task contract checks from the **Unitree checkout**. Do not fall back to CPU.
3. Run one iteration at 32 worlds with seed 42 and no video, then launch a fresh process with exact checkpoint/run selection for one more iteration. Use distinct run names. If the pins fail, isolate dependency vs task mismatches before changing either.

In Bash, with this repo and a clean, full Unitree checkout in sibling directories:

```sh
set -e
remote_src="$PWD/remote"
upstream=../unitree_rl_mjlab
test "$(git -C "$upstream" rev-parse HEAD)" = 1425b15f73bd4095f0df53709d7c389c3eb9e790
export UV_CACHE_DIR=/tmp/g1-preflight-uv-cache UV_LINK_MODE=hardlink WANDB_MODE=disabled
uv venv --python /usr/bin/python3.11 /tmp/g1-preflight-venv
py=/tmp/g1-preflight-venv/bin/python
uv pip sync --python "$py" --require-hashes "$remote_src/requirements-cu128.lock"
uv pip install --python "$py" --no-deps -e "$upstream"
uv pip check --python "$py"
cd "$upstream"
"$py" scripts/train.py Unitree-G1-Flat --help
PYTHONPATH="$PWD" "$py" "$remote_src/check_cuda.py"
args=(Unitree-G1-Flat --gpu-ids '[0]' --env.scene.num-envs=32 --agent.logger=tensorboard --agent.seed=42 --agent.max-iterations=1)
"$py" scripts/train.py "${args[@]}" --agent.run-name=fresh
"$py" scripts/train.py "${args[@]}" --agent.run-name=resumed --agent.resume=True --agent.load-run='^EXACT_FRESH_DIRECTORY$' --agent.load-checkpoint='^model_0\.pt$'
"$py" "$remote_src/check_smoke.py" logs/rsl_rl/g1_velocity/EXACT_FRESH_DIRECTORY logs/rsl_rl/g1_velocity/EXACT_RESUMED_DIRECTORY
```

The locked Tyro parser expects a Python list literal for `--gpu-ids`; plain `0` is rejected. Use the actual saved model name, not necessarily `model_0.pt`, and the same settings as the source run. Unitree calls `runner.load` and then `learn` in a **new** log directory. Preserve the parent checkpoint reference; resuming does not imply bit-identical continuation of simulator or RNG state.

## Result: November 25, 2026

**Hypothesis:** The pinned stack can run the unchanged G1 flat task on an RTX PRO 4500 Blackwell and resume from its own checkpoint. Test host: compute capability 12.0, driver `595.112.07`, Ubuntu 22.04.5 x86_64, Python `3.11.14`, `uv 0.9.18`. The image's `nvcc` reported 12.8.93; the pinned PyTorch and Warp builds reported CUDA 12.8 and 12.9 respectively. The driver's `nvidia-smi` CUDA version was 13.2, not the runtime version used by the wheels.

- **CUDA/task:** Torch CUDA arithmetic and a compiled Warp kernel passed. The pinned task assembled and reset on GPU; its zero-action step had finite observations and reward (`0.040507972`). Actor/critic/action widths were 98/113/29; the critic-only slices and 5 ms physics / 20 ms policy clocks matched the contract.
- **Training/resume:** `2026-11-25_16-37-20_fresh` and `2026-11-25_16-37-46_resumed` (Pod timestamps) each ran 32 worlds × 24 steps on `cuda:0`. The second process loaded the first `model_0.pt`. TensorBoard scalars and saved parameters were finite; optimizer steps advanced 20 → 40, both observation normalizers advanced 768 → 1536, and the shared curriculum counter advanced 24 → 48. Both ONNX graphs passed validation at 98 inputs / 29 outputs and needed no sidecars.
- **Transfer:** The remote bundle contained both checkpoints, ONNX exports, TensorBoard logs, resolved configs and provenance. SSH transfer into ignored `artifacts/runpod-preflight/` passed the archive and per-file checksums. Archive SHA-256: `9cc76fab0a9eab88b336bf88255522e01d9c6934e00597c3df6c7d24714738e9`.
- **Limits:** The preflight validates the setup on one GPU, not learning performance, deterministic resume, or native playback parity. The smoke bundle is not a deployment bundle. The larger profile below tests throughput separately.

## 512-world profile

**Hypothesis:** One RTX PRO 4500 can run the unchanged flat task at 512 worlds with finite outputs, no reported buffer overflow, and enough sampled VRAM headroom to justify testing 1024. Count is the only tuning variable; do not change model, solver, rewards, gains, or asset revision to get a pass.

**After separate GPU-time approval**, copy this repo's `remote/` directory to `/workspace` and use the pinned checkout, image and venv setup above. On the smoke volume, the existing full checkout is at `humanoid-locomotion-rl/preflight.iWSvfrsj/unitree_rl_mjlab` relative to `/workspace`. Run only this 512-world pass first, with a 12-minute execution cap (dependency setup and Pod uptime are separate):

```bash
timeout -k 15s 12m "$py" "$remote_src/profile_g1.py" \
  --checkout "$unitree_checkout" --output-root /workspace/humanoid-locomotion-rl/profiles \
  --worlds 512
```

Set `remote_src` and `unitree_checkout` to the actual directories on the volume. The launcher requires a single idle RTX PRO 4500, Linux Python 3.11, the declared runtime pins and unchanged Unitree source. Run the installation commands through `uv pip check` first; there is no fallback to CPU. The launcher does not provision or stop a Pod.

- **Measurement:** Each phase discards its first 24-step window and reports three subsequent windows at seed 42, without video or external logging. The environment-only phase synchronizes CUDA around each window and supplies pre-generated Gaussian actions, not the learned policy. The unchanged Unitree trainer measures policy collection and PPO updates using its TensorBoard timers; their sum excludes logging and checkpoint overhead. Separate elapsed time includes both launches, warmup, saves and sampler teardown. Rates count transitions across all worlds; physics steps count four integrations per transition, not extra `forward` calls.
- **Decision:** Require a successful run, finite boundary observations/rewards and logged PPO scalars, and no reported overflow or OOM. A sampled VRAM headroom of at least 25% is a screening rule to request a separately approved 1024-world run, not proof it will fit. `nvidia-smi` samples device-wide usage every 200 ms across both phases; it can miss short peaks, and utilization includes warmup and idle periods. Overflow detection relies on the engine's emitted diagnostics, not exhaustive instrumentation. Random-action environment timing cannot be subtracted from PPO collection timing to isolate policy cost.
- **Evidence:** Keep `summary.json`, raw GPU samples, subprocess logs, resolved configs and upstream TensorBoard run together in the unique output directory. If a stage fails, its log remains on `/workspace` and there is no success summary; the trainer's partial files may still be under its original `logs/` directory. Archive and checksum the output before transfer (as in the preflight). This is capacity/throughput evidence, not a training or policy-quality result.

### 512-world result: November 25, 2026

Run `g1-512-0btpmskj` passed on the RTX PRO 4500 Blackwell, driver `595.112.07`, Python `3.11.14`. The first attempt failed at EGL import before simulation; the passing retry cleared the launcher’s inherited renderer overrides without changing the task or dependency lock. Environment-only CUDA graphs were active. Finite-output and PPO scalar checks passed with no reported buffer overflow or OOM.

| Median across three measured windows | Transitions/s | Physics integrations/s |
| --- | ---: | ---: |
| Environment only | 20,618 | 82,474 |
| PPO collection | 18,741 | 74,964 |
| PPO collection plus update | 16,342 | 65,370 |

The launcher elapsed time was 132 s including startup, cold kernel compilation, and saves, excluding dependency installation. The observed windows varied (environment-only 5,653–20,825 transitions/s; PPO collection plus update 10,794–16,536), so the medians are a short-run reference, not a steady-state guarantee. The 658 device-wide samples peaked at 600 MiB of 32,623 MiB (~98% sampled headroom) and 59% utilization; median utilization was 0% because the sample set includes startup and compilation. The result clears the screening gate for a separately approved 1,024-world run; it is not a capacity extrapolation or learning result.

The archive and per-file checksums were verified after transfer. The results archive is on `/workspace/humanoid-locomotion-rl/profiles/` and the local copy is `artifacts/runpod-profile/g1-512-0btpmskj.tar.gz` (SHA-256 `1438947ce4291995462ecb0357c4365f92095322815180c24ba1a7369e7fe93a`).

## M4 training proposal

**Original proposal.** Run one fresh seed-42 `Unitree-G1-Flat` job on one RTX PRO 4500 Blackwell with 512 worlds, the pinned image and Linux lock, and the same trainer as the profile. Keep the upstream environment, rewards, randomization, curriculum, PPO settings, 24-step rollouts and 100-update save interval. Cap this first attempt at **3,000 updates** (36,864,000 transitions) rather than the upstream 10,001. It does not reach the 5,000-update command-range expansion; a match is a hypothesis, not a promise. The [actual run](#m4-training-result-november-26-2026) used a user-started Pod with no wall-clock timeout or automatic teardown at the user's direction.

**Time and spend gates.** At the observed short-window PPO rates, collection plus update alone would take roughly 37–57 min, excluding setup, compilation, logging and export. Request up to **75 minutes of Pod lifetime and $1.25 USD total** for this one attempt. As checked November 26, 2026, the [Secure Cloud GPU list rate](https://www.runpod.io/gpu-models/rtx-pro-4500) is $0.72/h. Allow at most 60 GB combined container and Pod disk, no new network volume, and confirm the [combined deployment rate](https://docs.runpod.io/pods/pricing) is at most $0.80/h before creating anything (approximately $0.91 at list rates for the full window, before tax). Do not deploy if the quoted total with any applicable fees exceeds the budget, the tested GPU is unavailable, or timed teardown cannot be arranged. No substitutions, retries or extensions without approval.

**Originally proposed launch and collection steps:**

1. Set the teardown deadline before deployment. Use an external, timed control-plane deletion of this specific Pod by T+75 min (independent of training or SSH) and verify it is gone; terminate earlier after successful transfer or failure. Use the Pod's own disk for scratch and copy results off-Pod. Stopping the trainer or the Pod is not equivalent to terminating billing for its disk. Reserve the last 10 minutes for collection and teardown.
2. Use the preflight's locked venv setup, CUDA probe and a clean pinned Unitree checkout. Check for the same GPU and clear inherited renderer overrides as in the passing profile. Run the unchanged trainer below, with a unique run name. Set `train_limit_s` to the smaller of 3,585 s and the seconds remaining until T+65 min minus 15 s, and skip the launch if it is not positive. Keep the console log and reject numerical failures, OOM, or reported overflow.

   ```sh
   unset MUJOCO_GL PYOPENGL_PLATFORM
   export CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
   timeout --kill-after=15s "${train_limit_s}s" "$py" -u scripts/train.py Unitree-G1-Flat \
     --gpu-ids '[0]' --env.scene.num-envs=512 --agent.logger=tensorboard --agent.seed=42 \
     --agent.max-iterations=3000 --video=False --agent.run-name="$run_name"
   ```

3. On clean completion, preserve `model_2999.pt` and the final `policy.onnx` together; the runner numbers updates from zero and overwrites the same ONNX name on saves. Diff resolved configs against the reference's `training-env.yaml` and `training-agent.yaml`, allowing only the explicit launch overrides and paths, and verify finite training scalars. Bundle those configs, console and TensorBoard logs, runtime/commit provenance, checkpoint and ONNX with the upstream license and per-file checksums. Verify the transfer before teardown when possible, but do not overrun the deadline to recover artifacts. On timeout or failure, keep available diagnostics; never pair a partial checkpoint with whichever ONNX is present or claim a reproduction from an incomplete run.
4. After teardown, use `uv run --locked --extra policy humanoid policy-eval --candidate PATH --candidate-sha256 SHA256` locally with the copied ONNX and its recorded checksum. Save the raw comparison report under `artifacts/`. The ONNX keeps its learned observation normalization; native actuation uses the same full-precision nominal scene for both actors. Record pass or fail against the [frozen margins](official-baseline.md#m4-forward-comparison). Stop at that result; no M5 experiments in this run.

### M4 training result: November 26, 2026

The approved run `g1-512-seed42-CdRNg3` used the existing RTX PRO 4500 Blackwell Pod with driver `595.112.07`, Ubuntu 22.04 and Python 3.11.14. The CUDA probe passed in a fresh environment installed from the hashed Linux lock, and the checkout was clean at Unitree revision `1425b15`. The Pod image digest was not independently verified. The resolved environment config matched the 512-world profile byte-for-byte, and only the run name and update cap changed in the agent config. The run completed all 3,000 updates with finite TensorBoard scalars. Training and export returned at 13:25:09 UTC; packaging finished at 13:25:14 UTC with exit code 0. The Pod was left running as requested; no further run was launched.

The run is preserved at `/workspace/humanoid-locomotion-rl/m4/g1-512-seed42-CdRNg3`. The archive and per-file checksums passed after SSH transfer to `artifacts/g1-training/g1-512-seed42-CdRNg3/`. That directory also holds `training-validation.json`, `comparison.json`, and local `previews/through-3000-updates.mp4` (a 6 s visual check, not the scoring run).

| Artifact | SHA-256 |
| --- | --- |
| `final.tar.gz` | `6d30b0c7e4a52e336eee12e6c5c38fd22898554d90efad66e24e8ed475086961` |
| `final/model_2999.pt` | `9ce00fde8624a5f1e7c1b44528fba6c47d674e50d1f08edfa4c1c1d6797330b2` |
| `final/policy.onnx` | `505e01375bbdd301560d3dd760e35cea617ef06fe0176daeb8a0c3cfe3d94566` |

The trainer and transfer succeeded; the [native comparison](official-baseline.md#first-trained-candidate-november-26-2026) did not. The [upstream CPU diagnosis](official-baseline.md#upstream-checkpoint-diagnosis) reproduced the stall with the Torch checkpoint, verified its actions against the shipped ONNX on those observations, and found that Unitree's walk earned more task reward at every tested speed. Do not resume or launch another GPU job without separate approval.

### M4 continuation proposal

**Evidence and hypothesis.** Mean episode length rose from 73 to 949 policy steps (of 1,000) between the first and last 500-update console windows; that is evidence of survival, not command tracking. The saved curriculum counter is `72,000` (`3,000 × 24`), below the `>120,000` threshold checked at resets. All three test speeds already fall within the first-stage forward range of −0.5 to +1.0 m/s, but training also samples lateral and heading commands. The cap stopped well short of the pinned [10,001-update default](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/1425b15f73bd4095f0df53709d7c389c3eb9e790/src/tasks/velocity/config/g1/rl_cfg.py); Unitree's [example launch](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/1425b15f73bd4095f0df53709d7c389c3eb9e790/README.md#1-velocity-tracking-training) uses 4,096 worlds, eight times our batch. Neither difference is proven causal. The smallest controlled GPU follow-up is to test more updates at 512 worlds before changing the task or batch size.

1. **On separate approval**, resume the checksummed `model_2999.pt` at 512 worlds for **3,000 additional updates** (6,000 total, 73,728,000 cumulative transitions). Retain the task, model, reward, PPO settings, seed and Linux lock. Follow the [preflight's exact run/checkpoint match](#preflight) with a new run name; verify it loaded the intended checkpoint, not a fresh actor. Expect the shared counter to reach `144,000` (`72,000 + 3,000 × 24`). RSL-RL starts at the stored iteration index on resume, so expect `model_5998.pt` and verify the saved counter rather than inferring update count from the filename. Resume preserves model, normalizer, optimizer state and the curriculum counter, not the exact simulator state or RNG stream.
2. **Cap the run**: about 34 min of training at the observed rate, plus setup, compilation and transfer. Propose the same 75 min lifetime ceiling with the final 10 min reserved for collection; reconfirm the Pod quote and teardown before any launch. Save the new checkpoint and its matching final ONNX with hashes, logs and resolved configs. After the run, execute the unchanged three-speed `policy-eval` and record the per-command results; TensorBoard return is not a continuation gate.
3. **Decide on measured progress.** If all original criteria pass, M4 passes. If they do not, consider a separately approved extension to 10,001 cumulative updates only if all three trials finish and +0.50 m/s RMSE improves by at least `0.10 m/s` versus the first checkpoint (about `0.40 m/s` or lower). This is a spend checkpoint, not a relaxed acceptance gate. If the policy is still flat, do not keep adding updates at 512: profile 1,024 worlds before a same-task scale-up, or test a forward-only command curriculum as a separate, explicitly changed task with the same native evaluation. Do not change rewards and command distribution in the same experiment.

### M4 continuation result: November 26, 2026

The approved `g1-512-seed42-resume-CdRNg3` run resumed the verified `model_2999.pt` on the same Pod, with the same 512 worlds, seed, resolved environment and locked dependencies. The hypothesis was that more PPO updates alone would improve tracking. At the user's direction, the run had a 3,000-update cap but no wall-clock cap or automatic teardown. Training and export returned at 15:35:01 CET after 6,000 total updates. Validation confirmed the `144,000` curriculum counter, the expected optimizer and normalizer advances, and finite TensorBoard scalars. The archive and its per-file checksums passed after transfer.

The unchanged [native comparison](official-baseline.md#m4-forward-comparison) completed all three 10 s trials without falls at every checkpoint below. The final paired ONNX **failed M4**: forward RMSE missed all three allowances, and peak lateral drift at +0.50 m/s was 0.3412 m against a 0.3399 m allowance. The intermediate exports are checksum-verified CPU re-exports from saved checkpoints, evaluated diagnostically against the same frozen gate.

| Total PPO updates | +0.25 m/s RMSE | +0.50 m/s RMSE | +0.75 m/s RMSE |
| --- | ---: | ---: | ---: |
| 3,000 (original) | 0.252 | 0.499 | 0.737 |
| 4,502 | 0.180 | 0.368 | 0.564 |
| 5,002 | 0.148 | 0.275 | 0.415 |
| 5,502 | 0.179 | 0.365 | 0.562 |
| 6,000 (final paired export) | 0.203 | 0.392 | 0.589 |
| Allowed (Unitree + 0.05 m/s) | 0.081 | 0.084 | 0.079 |

The final checkpoint improved +0.50 m/s RMSE by 0.107 m/s versus the original, which met the criterion to consider more training. The 5,002-update checkpoint led the initial sample. The [denser CPU sweep](official-baseline.md#cpu-sweep-across-the-command-range-expansion) now brackets the command-range expansion and informs the training decision below.

The remote run is under `/workspace/humanoid-locomotion-rl/m4/g1-512-seed42-resume-CdRNg3`. Local `artifacts/g1-training/g1-512-seed42-resume-CdRNg3/` contains `final/`, `comparison.json`, intermediate `comparison-*.json` reports, and `previews/` with the 6 s videos and the preserved 5,002-update checkpoint. These visual checks are not the scoring runs.

| Artifact | SHA-256 |
| --- | --- |
| `final.tar.gz` | `0f25a036feb8f01fa242eed7346fdd3cb41d24020706d035cdf80448ca2304dc` |
| `final/model_5998.pt` | `d4b259e44b873a393ff9e605a9ca4cae720ed2626d3d4fad74ef97d3ba551abb` |
| `final/policy.onnx` | `93972849641e6c987d8480483a36a7c01d69346f9c18d1ed76d9576c9439034d` |
| `previews/model_5000.pt` | `b67abd422ea7f34e973545221981b900686511173501c7a3ecff79c120c16328` |
| `previews/model_5000.onnx` | `741e8e0fb7c9baaad2d5c547d186faf578cd282b53cc3156e866027d26e26aae` |

### M4 training decision after the CPU sweep

Hold the extension from 6,000 to 10,001 updates. The CPU sweep found that every save from 5,102 through 6,000 tracked all three M4 speeds worse than the 4,902-update checkpoint, which also met all three drift allowances. The final +0.50 m/s RMSE was 0.3921 m/s, up from 0.2695 m/s at 4,902 and well above the 0.0837 m/s allowance. M4 remains open.

If a GPU follow-up is approved, test whether delaying the range expansion preserves the earlier tracking. Resume the checksummed `model_4900.pt` (4,902 updates, counter 117,648) for 300 updates in each arm. Use the original curriculum in one arm and hold the first-stage forward and lateral bounds in the other. Both arms should resume from the same checkpoint at 512 worlds with the same seed, rewards, optimizer settings and locked stack. Evaluate each periodic and final save against the same M4 gate and match the arms by saved step counter. One seed would still limit how far the result generalizes.

The candidate parent is preserved at `command-range-v1/checkpoints/model_4900.pt` under the local continuation artifact directory. Its SHA-256 is `71049fcc7aaab1c3aaa33c257c892e1514b992e29fe982a5d23068bf5d04e16e`. The sweep transferred existing files and ran the comparisons on CPU. A new GPU run needs separate approval.

The paired launcher [uses Unitree's upstream trainer](../remote/train_g1_curriculum.py) from the clean pinned checkout. Both arms start with the first-stage bounds because the upstream trainer resets the environment at counter zero before loading the checkpoint and the curriculum uses a strict `>` test. The control widens at the first reset after 120,000. The delayed arm uses 124,848, the counter at its final save, so its first-stage bounds cover the experiment. The arms differ in that threshold and their log names. In the isolated CPU preflight, the real task reset applied both schedules at the expected counters, and each arm took a finite zero-action step.

### M4 paired curriculum result

Both approved arms ran on November 26, 2026 on a user-started RTX PRO 4500 Blackwell Pod with a mounted workspace and the pinned Linux dependencies. Control training took 4 min 52 s and delayed training took 4 min 47 s, including process startup and exports. The CUDA preflight passed. Both resolved configs matched the prior task with the documented startup ranges and their respective schedule thresholds. Validation checked the exact resume path, all four saved counters per arm, the expected optimizer and normalizer advances, finite training scalars and the final exports.

The [CPU results](official-baseline.md#paired-test-of-expansion-timing) favored delaying the expansion at the two later saves. The final delayed actor improved tracking at every speed relative to the parent and control, with two lateral drift misses and three forward RMSE misses. Keep the extension from the original 6,000-update checkpoint on hold. The delayed schedule has the better evidence for a separately approved follow-up. A follow-up that holds the narrow ranges longer needs a new threshold beyond its run's final counter.

The remote bundle is under `/workspace/humanoid-locomotion-rl/g1-curriculum-u2v56qi7vqtj6n`. The verified local copy is under `artifacts/g1-training/g1-curriculum-u2v56qi7vqtj6n/`, with archive hashes in `download-checksums.json` and file hashes in `transfer/SHA256SUMS`. The paired CPU manifest at `cpu-eval/manifest.json` has SHA-256 `55d104e929c1f49488b8fceb93b2a23b16b12a7fdc17c7059f2033cb30d92c3b`.

### M4 delayed extension

**Hypothesis.** Another 300 updates with the first-stage command ranges can improve the delayed checkpoint's forward tracking and sideways drift. The `delayed-extension` mode of the [upstream launcher](../remote/train_g1_curriculum.py) resumes the verified delayed `model_5199.pt` at 5,202 cumulative updates. It moves the expansion threshold to the final counter of 132,048, which keeps the narrower ranges through update 5,502. Use the same 512 worlds, seed, rewards and PPO settings. Compare each saved checkpoint on the three frozen M4 trials before choosing another run.

The run completed November 26, 2026 on the same RTX PRO 4500 and locked runtime. Training and export took 5 min 01 s. The resolved config, exact parent, four saved counters, optimizer and normalizer advances, and TensorBoard scalars passed validation. The [CPU comparison](official-baseline.md#delayed-curriculum-extension) showed that better forward tracking came with greater drift at the final save. Keep the 5,204-update checkpoint (`model_5200.pt`) as the candidate parent for a separately approved steering experiment. It met all three drift limits. The final replay points to heading drift as a measurable outcome for that experiment.

The remote bundle is under `/workspace/humanoid-locomotion-rl/g1-curriculum-u2v56qi7vqtj6n/extension-5502/`. The local copy is under `artifacts/g1-training/g1-curriculum-u2v56qi7vqtj6n/extension-5502/`. Archive SHA-256 is `6c53e47130e9b6372619d12807444302afc45338947fd0feabcf78560461432e`. Per-file checksums are in `transfer/SHA256SUMS`. The CPU manifest SHA-256 is `a9795836876b290e6708164d1f5bc552b9961b8002462432dfacd17371d941bb`. The separate yaw and lateral projection report is `cpu-eval/drift-diagnostic.json`.

Matched 10-second replays compare the parent, extension and Unitree reference. The local clips include the 5,304-update +0.25 m/s pass (`artifacts/g1-training/g1-curriculum-u2v56qi7vqtj6n/extension-5502/previews/m4-extension-5304-25.mp4`) and the final save at +0.50 m/s (`artifacts/g1-training/g1-curriculum-u2v56qi7vqtj6n/extension-5502/previews/m4-extension-5502-50.mp4`) and +0.75 m/s (`artifacts/g1-training/g1-curriculum-u2v56qi7vqtj6n/extension-5502/previews/m4-extension-5502-75.mp4`). The same directory contains GIFs and metadata with the actor and clip checksums.

### M4 forward-focused run

**Hypothesis.** Training primarily on straight-ahead commands can improve speed tracking while limiting heading drift. Resume the checksummed 5,204-update `model_5200.pt`, which met all three drift limits. The `forward-focus` launcher mode samples forward speed uniformly from +0.20 to +0.80 m/s, holds lateral and yaw-rate commands at zero, and disables the heading target and range expansion. The upstream 5% standing allocation and 3–8 s resampling interval still apply. The resolved comparison holds the physics, randomization, rewards, model and PPO settings fixed at the existing 512-world configuration.

The approved cap is one run of 1,200 additional PPO updates (6,404 cumulative). Transfer each periodic checkpoint with its checksum and score it with the frozen [three-speed CPU gate](official-baseline.md#m4-forward-comparison). Preserve the exact passing checkpoint, its verified export and report before requesting an early stop. Collect the final paired export if the run reaches the cap. A pass would establish nominal forward reproduction for this focused curriculum. Training under the original mixed-command distribution remains a separate question.

The run reached the cap on November 26, 2026 on the same RTX PRO 4500 and Linux lock. Training and final export took 18 min 12 s. The final counter was 153,696. The resolved config, optimizer and normalizer advances, finite training scalars and paired export passed validation. The [CPU gate](official-baseline.md#forward-focused-training-result) scored all 13 saves. The closest checkpoint at 6,205 updates met every drift limit and passed two speed trials. The remaining gap is sustained forward speed at +0.75 m/s. Preserve `model_6200.pt` as the candidate for any separately approved follow-up. Its SHA-256 is `7f187d8af71b5556437c734bba5a031edb19f08d61c63fd8b1299f6ad5bc239e`.

The remote bundle is under `/workspace/humanoid-locomotion-rl/g1-curriculum-u2v56qi7vqtj6n/forward-focus/`. The local copy is under `artifacts/g1-training/g1-curriculum-u2v56qi7vqtj6n/forward-focus/`. Archive SHA-256 is `7ee07892253d46a9dc47b330e848cc5bb25a653e8404c293c301993abddd08b1`. The CPU manifest `cpu-eval/manifest.json` has SHA-256 `fb3499fb1d362519980853833e4f4cceb3c84db5fa06bf422f32dfd8ba64abe0`. The exact final ONNX rerun is recorded in `cpu-eval/selected-archive.json`.

The local +0.75 m/s replays compare the training parent, the saved actor and the Unitree reference at matched commands for 10 seconds. See the closest save (`artifacts/g1-training/g1-curriculum-u2v56qi7vqtj6n/forward-focus/previews/m4-forward-6205-75.mp4`) and final save (`artifacts/g1-training/g1-curriculum-u2v56qi7vqtj6n/forward-focus/previews/m4-forward-6404-75.mp4`). The same directory holds GIFs and clip metadata.

### Adaptive learning rate on resume

The [M4 launcher](../remote/train_g1_curriculum.py) restores the adaptive controller's rate from the optimizer after Unitree loads a checkpoint. In the pinned RSL-RL implementation the optimizer loads its saved rate, and the controller starts with the configured default. The controller then writes its own rate into the optimizer before the first Adam step. Restoring both values carries over the previous run's step size. The controller can then raise or lower it based on how far the policy's action distribution moves relative to the collected rollout. [Pinned RSL-RL implementation](https://github.com/leggedrobotics/rsl_rl/blob/4c9900fe242805266b30a91cd75302a6ad376833/rsl_rl/algorithms/ppo.py)

The launcher uses MJLab's task registry to select a Unitree runner subclass with this load hook. The hook logs the restored rate. The resolved configuration still records the configured startup default. The historical runs above used the original upstream resume behavior.

**CPU check (November 27, 2026).** Ran the upstream training entry point for one 24-step rollout and one PPO update on one world, using CPU-mapped copies of the checksummed 5,204- and 6,205-update checkpoints. The original runner applied `1e-3` on its first Adam step in both cases. The fixed runner applied the saved `2.25e-5` and `1e-5`, respectively. Both fixed runs still adjusted the rate up and down within the update. The counters advanced by 24, optimizer steps advanced by 20, and both ONNX exports validated.

The local regression trace and command script are under `artifacts/g1-training/resume-lr-fix-cpu/`. The observed optimizer step rates are in `verified-runs/results.json` (SHA-256 `b09e76eff7e16ea39243e9f4ac9a83a0841bb14a0534a0f3f5f2b1e5a974a084`).

### M4 continuation with the restored rate

We tested whether continuing the closest checkpoint with its saved adaptive rate could close the +0.75 m/s tracking gap while meeting the drift limits at all three speeds. The `forward-resume` mode resumes the checksummed 6,205-update `model_6200.pt` at shared counter 148,920 and saved optimizer rate `1e-5`. It keeps the resolved forward-focused environment, 512 worlds, seed 42 and PPO settings. It caps training at 300 additional updates and saves every 25 updates plus the final update so the native gate can catch progress between the original 100-update saves. [M4 launcher](../remote/train_g1_curriculum.py)

Score each completed save with the frozen M4 gate. Repeat the full gate on any passing export and preserve its checkpoint, actor and report together. The final counter at the cap is 156,120 (6,505 cumulative updates). An early stop preserves the verified save even if training takes more steps during its evaluation. [Evaluation protocol](official-baseline.md#m4-forward-comparison)

The November 27, 2026 run `g1-m4-adaptive-resume-6205` ran on the existing RTX PRO 4500 Blackwell Pod with the pinned Linux lock and Unitree checkout. CUDA passed the one-world task smoke. The initial validation compared a planned config with a runtime dump and stopped before training. Comparing each config at the corresponding stage verified that the training environment was identical and the only agent config changes were the run name, resume selectors, update cap and save interval. The trainer logged the restored `1e-5` rate.

The first passing save was `model_6250.pt` at 6,256 total updates. Training stopped after 2 min 29 s of wall time, including startup and the wait for the passing export to be scored. Validation confirmed counter 150,144, the expected Adam and observation-normalizer advances, finite training scalars, and ONNX validity. The copied archive passed its archive and per-file checksums. A CLI rerun on the archived ONNX reproduced the passing report byte for byte. [M4 results](official-baseline.md#adaptive-resume-m4-result)

The remote bundle is under `/workspace/humanoid-locomotion-rl/g1-curriculum-u2v56qi7vqtj6n/adaptive-resume-6205/`. Its local copy is in `artifacts/g1-training/g1-curriculum-u2v56qi7vqtj6n/adaptive-resume-6205/` alongside the CPU sweep and replay metadata.

| Artifact | SHA-256 |
| --- | --- |
| `result.tar.gz` | `252e5b34bcfef79947dbc4c1b2b3fabf4c64aad64b30ea60ae5518ac8a36c290` |
| `transfer/model_6250.pt` | `723601ee44d3707ebe890778d6db1c82ad13481c3384a663c86f4186364f29e3` |
| `transfer/policy.onnx` | `fefb76dbcf341a98bd3445e2ae9397f1a83e8d93e8ed0ed5d3d45a1873149ad7` |
| `transfer/acceptance.json` | `5460bbb9305db091969ef0bbaf9e69bf75df2e61b55e21226b8ad98baef068e5` |
| `cpu-eval/manifest.json` | `68a63890f888eaea7e9c6747bec1cd2b539295d19fb83af5a33c70b12bb634fa` |

The 10-second replays compare each resumed save with the 6,205-update parent and the Unitree actor on the nominal scene at +0.75 m/s. Each MP4 has a matching GIF and a JSON record of the checkpoint's export, command and clip hashes. Passing save (`artifacts/g1-training/g1-curriculum-u2v56qi7vqtj6n/adaptive-resume-6205/previews/m4-adaptive-6256-75.mp4`) · First resumed save (`artifacts/g1-training/g1-curriculum-u2v56qi7vqtj6n/adaptive-resume-6205/previews/m4-adaptive-6206-75.mp4`)

The same archived ONNX supports live replay on macOS at the scored command. [Open the passing policy in MuJoCo](official-baseline.md#replay-the-benchmarks)

## M5 standing-exposure pilot

The [native and upstream CPU tests](standing.md#upstream-cpu-diagnosis) reproduced the M4 actor's failure to settle at zero command. Test whether increasing the probability of a zero-command interval at resampling improves standing without losing M4 walking. Resume the same verified M4 `model_6250.pt` (counter 150,144, saved rate `1e-5`) in both arms. `standing-control` keeps the 5% zero-command probability; `standing-exposure` raises it to 20%. Keep the forward range, scene, randomization, rewards, PPO settings, 512 worlds, seed 42, and save interval of 25 updates. The 200-update cap per arm yields counter 154,944 at `model_6449.pt`. A matched control separates the effect of sampling from that of simply taking more PPO steps.

**Activation and stop rule.** Activate only after explicit approval. The original proposal allowed a 20-minute Pod session and six minutes per trainer; use the approved wall-clock limits for the actual run. Use the locked runtime and existing volume with the M4 parent. Stop on setup/config/checksum failure; do not retry, extend, or scale on the same approval. Shut the Pod down after preserving the artifacts, before CPU evaluation. If transfer cannot finish within the approved budget, retain the artifacts on the persistent volume and stop anyway.

After approval, use Bash from the pinned Unitree checkout on the volume. Set `py` to the locked Linux venv's Python, `remote_src` to this revision's `remote/` on the volume, and `out` to a new absolute output path on the persistent volume. Run `uv pip check --python "$py"` and verify a single idle GPU as in the [preflight](#preflight).

```bash
set -euo pipefail
mkdir "$out"
unset MUJOCO_GL PYOPENGL_PLATFORM
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled
timeout -k 15s 2m env PYTHONPATH="$PWD" "$py" "$remote_src/check_cuda.py" > "$out/cuda-check.log" 2>&1
for arm in standing-control standing-exposure; do
  "$py" "$remote_src/train_g1_curriculum.py" "$arm" "g1-m5-$arm" --resolve-only "$out/$arm-planned"
done
sed 's/rel_standing_envs: 0\.05$/rel_standing_envs: 0.2/' "$out/standing-control-planned/env.yaml" |
  cmp - "$out/standing-exposure-planned/env.yaml"
sed 's/run_name: g1-m5-standing-control$/run_name: g1-m5-standing-exposure/' "$out/standing-control-planned/agent.yaml" |
  cmp - "$out/standing-exposure-planned/agent.yaml"
for arm in standing-control standing-exposure; do
  timeout -k 15s 6m "$py" -u "$remote_src/train_g1_curriculum.py" "$arm" "g1-m5-$arm" > "$out/$arm.log" 2>&1
  grep -F '[INFO] Restored adaptive learning rate 1e-05 from checkpoint.' "$out/$arm.log"
done
```

Both plans resolved on the pinned CPU checkout without launching training. The control environment matched the archived M4 plan byte-for-byte. The exposure plan differed from control only in `commands.twist.rel_standing_envs` and the agent run name. Planned SHA-256 checksums:

| Arm | Environment | Agent |
| --- | --- | --- |
| Control | `3339efde24e2107f6d11ff249d2262d1cce91c9e0fd4c52a45bab4e62d813550` | `135b0a3636febadbfa20527a1cc7bb5a944689eaa23d696dc08d266a33bbe84b` |
| Exposure | `d2fab57341f6fc8b933bcea8d613121db46cf852b8b5bda935ffcf0186192495` | `d23786b8a4b1c0f20bd069eea00e0c8ec99bf67a52d15bcdaa76e850b4eec6e7` |

**Scoring and transfer.** Verify both training counters and runtime config deltas, no non-finite training metrics, and no CUDA/solver capacity errors. Checksum and preserve the per-arm configs, logs, TensorBoard events, checkpoints, and final exports together. Re-export intermediate snapshots on CPU and pair each export with its checkpoint checksum and action-probe result. Score saves at matched counters on both the frozen [M4 walking gate](official-baseline.md#m4-forward-comparison) and [M5 standing gate](standing.md); repeat both gates on any passing candidate. A save must pass both gates to replace the M4 actor. If both arms pass, do not credit the higher standing fraction solely for the pass; if neither passes, record the paired result without extending the run. This is one parent and seed, not a robustness or transition test.

### M5 pilot run: November 27, 2026

The user approved both arms without the proposed wall-clock caps; the training cap remained 200 updates per arm. The pinned CUDA preflight and resolved config checksums passed on the RTX PRO 4500 Blackwell with driver `595.112.07`. Both trainers loaded the same verified `model_6250.pt`, logged the restored `1e-5` rate, and completed their 200 updates. The launcher took 9 min 37 s including dependency setup, CUDA preflight, and packaging, but excluding artifact download. The control and exposure training stages each took 3 min 16 s, including startup and the final save.

The remote bundle is under `/workspace/humanoid-locomotion-rl/g1-curriculum-u2v56qi7vqtj6n/m5-standing-v1/`. The local archive (`artifacts/g1-training/m5-standing-v1/result.tar.gz`), SHA-256 `4a22c8d3ff10d8556a632f3d8872dc516a7aad25498ae5425505876d30b7126d`, passed archive and per-file checks after transfer. It contains both sets of checkpoints, final ONNX exports, resolved configs, TensorBoard data, runtime provenance, and the executed launcher (`artifacts/g1-training/m5-standing-v1/run_pilot.sh`). No additional GPU training was launched.

Local validation verified the intended runtime config delta, finite training scalars and checkpoint state, matching optimizer and normalizer advances, and final counter 154,944 for both arms. Seven exposure saves passed standing; none of the 18 saves passed both gates. [Scored pilot results](standing.md#paired-standing-exposure-results)

### M5 fast-forward tracking pilot

The [CPU checkpoint interpolation](standing.md#cpu-checkpoint-interpolation) did not find a joint pass and needs no GPU follow-up of its own. It identified sustained underspeed at +0.75 m/s rather than higher speed variation. The next hypothesis is that a stronger forward tracking signal at the high end of the existing command distribution can correct that bias without sacrificing quiet standing.

- Resume both arms from the verified standing-exposure `model_6275.pt` at 6,282 cumulative updates, with the same optimizer state and restored adaptive rate. Keep seed 42, 512 worlds, 24-step rollouts, 20% zero commands, and the existing +0.20–0.80 m/s moving range with no lateral or yaw command. The control continues unchanged.
- In the treatment, replace only the upstream `track_linear_velocity` reward function through the task config. Inside its existing squared error, multiply the forward component by `1 + clip((command_x - 0.50) / 0.25, 0, 1)`. This leaves the reward unchanged at zero and through +0.50 m/s and doubles the forward-error coefficient at +0.75 m/s. Leave lateral and vertical error terms, overall reward weight, observation and action contracts, physics and PPO untouched. The change is a hypothesis, not a guarantee that standing survives shared-weight updates.
- Run 75 updates per arm. The pinned runner counts from the loaded iteration, so expect saves at iterations 6280, 6290, 6300, 6310, 6320, 6330, 6340 and 6349 and final environment counter 152,568. Score all matched saves with both frozen gates; re-run the gates and the additional commands and push headings from the interpolation protocol on any joint pass. Report fast-walk bias separately from RMSE. If neither passes, stop and diagnose the first failed metric rather than extending the run.

**CPU validation.** The control environment is byte-identical to the archived 20% environment. The treatment differs from the control only in the linear tracking callable and agent run name. Ten matched-state reward cases verified exact equality through +0.50 m/s and with zero forward error (including isolated lateral or vertical error); at +0.75 m/s with 0.10 m/s underspeed the reward decreased from 0.951610 to 0.914297. The checked parent has SHA-256 `84fa239b45e1e3a74c4f68a5050b5e47606aeb54726824ac2908959ef26b907e` and a saved adaptive rate of `3.375e-5`. A single one-world CPU update restored that rate, advanced the environment counter from 150,768 to 150,792 and Adam from 125,640 to 125,660, and saved a valid 98-to-29 ONNX export. The CPU smoke verifies wiring and resume, not training quality or CUDA.

From the local pinned Unitree checkout, with `root` pointing to this repo and `out` to a fresh directory under `artifacts/`:

```sh
PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled uv run --offline --no-project --python 3.12 \
  --with-requirements "$root/remote/requirements-reference-macos.txt" --with onnx==1.23.2 \
  python "$root/remote/check_g1_fast_forward.py" \
  "$root/artifacts/g1-training/m5-standing-v1/transfer/standing-exposure/model_6275.pt" "$out"
```

The local launch bundle (`artifacts/g1-training/m5-fast-forward-v1/launch.tar.gz`) (SHA-256 `929383c7c40a640848204b7bae954a7af5c46d4ff94cb8919f6b2e898f1f1139`) includes the launcher (`artifacts/g1-training/m5-fast-forward-v1/run_pilot.sh`) and four resolved config checksums (`artifacts/g1-training/m5-fast-forward-v1/planned.SHA256SUMS`). The launcher checks the previous pilot's pinned environment and resolves both arms with CUDA hidden before the CUDA smoke. The separate `--train` mode requires explicit GPU approval; `--preflight` does not launch a GPU job. Keep runtime YAML, optimizer/counter and finite TensorBoard checks, checkpoint/export parity, and archive verification from the paired standing pilot.

**Pod run: November 27, 2026.** After user approval, the staged `bash run_pilot.sh --train` ran on one RTX PRO 4500 Blackwell under `/workspace/humanoid-locomotion-rl/g1-curriculum-u2v56qi7vqtj6n/m5-fast-forward-v1/`. The CPU-only Linux preflight (`artifacts/g1-training/m5-fast-forward-v1/linux-preflight.log`) verified the parent and matched the previous dependency freeze and all four config hashes. The CUDA reset/step smoke passed. The launcher completed in 4 min 19 s excluding transfer; each arm took 1 min 32 s including startup and saves. Both reached all eight planned saves. No extra updates were launched.

The local archive (`artifacts/g1-training/m5-fast-forward-v1/result.tar.gz`), SHA-256 `f16d7a94faa2a48926b7b7686605f5bb1489ae2e84a619280a0017f0a8bdbdab`, passed archive and per-file verification and contains the executed launcher, locked runtime provenance, configs, checkpoints, final ONNX exports and training logs. No Pod access is needed to evaluate it.

The [CPU score and acceptance](standing.md#fast-forward-pilot-and-m5-acceptance) verified the intended config delta and the final counter of 152,568. The earliest save in both arms passed the unchanged M4/M5 gates and the extra commands and push headings. Use the control `model_6280.pt` as the M5 baseline; do not use either final save or extend this run. Further GPU experiments still require separate approval.

## M6 stop-settling follow-up

The [CPU stop gate](commands.md#cpu-result-november-27-2026) found that both archived M5-qualified exports still moved too much after some zero-command switches. Neither fell or missed a pre-stop tracking allowance. Keep the pinned Unitree actor as the passing reference and the accepted `model_6280.pt` as the fixed-command baseline.

**Paired plan.** Resume two seed-42 arms from the accepted M5 checkpoint with 512 worlds and the restored optimizer rate. The control keeps the M5 reward. The treatment doubles only the squared planar velocity error in the existing linear tracking reward exponent at exactly zero twist. Vertical tracking, nonzero commands, sampling, all other rewards and physics stay fixed. The hypothesis is that this helps the robot settle sooner after a stop. The same reward also acts when standing or recovering from a push, so neither is assumed to improve.

**Local CPU preflight: November 27, 2026.** Verified `model_6280.pt` against its M5 checksum, iteration 6,280 and counter 150,912. The resolved control matches the archived M5 plan, apart from run and parent IDs; the treatment changes only the linear tracking callable beyond those IDs. Both earlier M5 pilot configs also re-resolved byte-for-byte. In ten reward probes, the treatment did not change pure vertical error or any nonzero command, including tiny forward, lateral and yaw commands. At exactly zero twist and 0.10 m/s planar speed, the reward changed from 0.960789 to 0.923116. A one-world CPU smoke restored the saved `7.59375e-5` rate, advanced the counter to 150,936 and Adam from 125,760 to 125,780, and saved a valid 98-to-29 ONNX export. This checks reward and resume wiring, not training quality or CUDA. CPU log (`artifacts/g1-training/m6-stop-settling-v1/local-preflight.log`)

**Pod handoff.** Transfer the launch bundle (`artifacts/g1-training/m6-stop-settling-v1/launch.tar.gz`) with its SHA-256 file (`artifacts/g1-training/m6-stop-settling-v1/launch.tar.gz.sha256`). It includes the accepted parent, archived M5 plan, prior Linux dependency freeze and four resolved config checksums (`artifacts/g1-training/m6-stop-settling-v1/launch/m6-stop-settling-v1/planned.SHA256SUMS`). Provision one RTX PRO 4500 Blackwell and use the pinned Unitree checkout. Verify the archive with `sha256sum -c launch.tar.gz.sha256`, then unpack it with `tar --no-same-owner -xzf launch.tar.gz` so the network volume does not try to restore macOS ownership. Follow the [locked x86-64 Linux Python 3.11 setup](#preflight) through `uv pip check`, using the lock in the bundle. Then from the unpacked job directory:

```bash
job="$PWD"
bash "$job/remote/run_g1_stop_settling.sh" --preflight "$unitree_checkout" "$py"
```

**Pod CPU preflight: November 28, 2026 (CET).** The transferred archive and all payload files matched their checksums. On x86-64 Linux with Python 3.11.14 and `uv` 0.9.18, the installed dependency freeze matched the archived Linux environment, the pinned Unitree checkout and parent passed verification, and all four resolved config hashes matched the local plan. The ten reward probes passed with CUDA hidden. No CUDA probe or GPU training ran. Linux preflight log (`artifacts/g1-training/m6-stop-settling-v1/linux-preflight.log`), SHA-256 `c751dc6b7f0d0ffaaf0671a916afc1f12970afffc18ab7b35db7d7256ac82c2a`.

Only with explicit GPU approval, run the same launcher with `--train`. It repeats CPU preflight before probing CUDA and requires one idle RTX PRO 4500 Blackwell. Allow the CUDA check to complete cold kernel compilation before training. Each arm runs the same 75 updates for a matched comparison, without a wall-clock cutoff. The launcher archives the logs, resolved configs, nine saves per arm (including the first update and last save), and final exports. The expected final environment counter is 152,712 for either arm. The launcher does not stop the Pod or its billing.

Before accepting a save, verify runtime configs, counters, optimizer and normalizer advances, finite metrics and checkpoint/export parity. Require the frozen M4 and M5 gates, their extra-speed/shifted-push guard, and 9/9 M6 stops. If neither arm qualifies, keep the M5 baseline and do not extend the run. Reverse, lateral and turning training are out of scope for this pair.

**Approved Pod run: November 28, 2026 (CET).** The first attempt timed out after two minutes of cold CUDA kernel compilation (`artifacts/g1-training/m6-stop-settling-v1/cold-start-cuda-check.log`); it did not run any updates. The revised launcher bundle (`artifacts/g1-training/m6-stop-settling-v1/launch.tar.gz`), SHA-256 `7bd2de32116c10e835f8d97fd62d5be53409f8f38da13b4f624765b4aeee1d35`, let the reset/step check finish without changing the simulator, training settings or parent checkpoint. The retry completed in 7 min 51 s, including both preflights and packaging. The control and treatment took 2 min 52 s and 2 min 55 s respectively, including startup and saves. Both reached all nine planned saves on the single RTX PRO 4500 Blackwell.

The result archive (`artifacts/g1-training/m6-stop-settling-v1/result.tar.gz`), SHA-256 `106517c134f1ee1ac46d41da42c8a87f409ac1222b52e713cab35de7378b334c`, passed archive and per-file verification locally. It contains the executed launcher, environment freeze, GPU checks, resolved configs, checkpoints, final exports, TensorBoard events and training logs. The [CPU scoring](commands.md#paired-pilot-result-november-28-2026) verified runtime config differences against the archived M5 run, finite scalars, the environment/Adam/normalizer counters and export action parity. No new checkpoint qualified. No Pod access is needed for replay or diagnosis.

## M6 single-actor stop exposure

**Hypothesis.** Both the [shared-weight pilot](commands.md#paired-pilot-result-november-28-2026) and the [two-actor diagnostic](commands.md#trained-only-forward-stop-november-28-2026) leave work to do. Instead of training a separate zero actor, give the same M5-initialized actor more practice switching to zero from actual motion. Both arms use one MLP, one normalizer and stock PPO, with the archived M5 reward, physics and command/observation/actuator interfaces. No Unitree policy actions, teacher targets, replay of test states or runtime dispatch.

**Sampler.** The [training-only command term](../remote/g1_stop_exposure.py) keeps the +0.20 to +0.80 m/s range and existing 3–8 s command dwell. The control draws 20% standing as before. The treatment raises the probability to 50% only at a scheduled resample after a nonzero forward command with actual pelvis-frame forward speed at least 0.15 m/s. Resets, standing resamples and slower states retain the 20% draw; the policy carries on without a reset or extra step at a stop. It logs eligible resamples, actual moving-to-zero switches and standing starts separately. More stops can increase total zero-command time; this is an exposure experiment, not a matched-standing-time ablation.

**Local CPU preflight: November 28, 2026.** The [CPU script](../remote/check_g1_stop_exposure.py) verified the checksummed M5 parent and both plans. The CLI independently reproduced their resolved YAML byte-for-byte. With M5 weights fixed, 16 worlds per arm over 18 simulated seconds produced **11 → 17** moving-to-zero handoffs, spread across all thirds of the phase clock, with identical initial commands and three standing draws in each arm. Zero-command samples rose from 3,497 to 5,748 of 14,400. All measured handoffs showed exact zero command and phase, unchanged previous action, and no reset. These are coverage counts from one seed, not policy scores. Exposure trace (`artifacts/g1-training/m6-single-stop-exposure-v1/exposure.json`), SHA-256 `cd0a4b413dba75056a36254385ff48ba351b91c413b6f004e07d6d1db5e921ea`.

**Hold the GPU handoff.** The single-world resume restored the prior adaptive rate `7.59375e-5`, advanced the counter to `150936` and Adam to `125780`, and exported one normalized MLP. The 24-step smoke (0.48 s) cannot reach the first 3–8 s resample; it verifies resume/export and does not train on the new stop exposure. The exported actor passed M5 (20/20 pushes) but failed M4 walking (`artifacts/g1-training/m6-single-stop-exposure-v1/policy-eval.json`) on +0.50 and +0.75 m/s drift and +0.75 m/s tracking, and passed only 1/9 nominal stops. This repeats the walking-retention risk without implicating the new sampler. Preflight log (`artifacts/g1-training/m6-single-stop-exposure-preflight.log`), SHA-256 `10d00da498ae9a0acfc3340d161d61f600675be56701efb42a6a8ae51095a04e`.

**Follow-up.** Keep the sampler and address the first-update walking regression with the [training-only retention experiment](#m6-single-actor-walking-retention). The 7/9 diagnostic is not the single-actor baseline or a training target.

Reproduce the isolated CPU preflight from the repository root (use a fresh output directory):

```sh
root=$PWD
parent="$root/artifacts/g1-training/m5-fast-forward-v1/transfer/fast-forward-control/model_6280.pt"
archived="$root/artifacts/g1-training/m6-stop-settling-v1/launch/m6-stop-settling-v1/m5-baseline/env.yaml"
out="$root/artifacts/g1-training/m6-single-stop-exposure-v1-repeat"
cd "$root/third_party/unitree_rl_mjlab"
PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled uv run --offline --no-project --python 3.12 \
  --with-requirements "$root/remote/requirements-reference-macos.txt" --with onnx==1.23.2 --with imageio-ffmpeg==0.8.1 \
  python -u "$root/remote/check_g1_stop_exposure.py" "$parent" "$archived" "$out"
```

## M6 single-actor walking retention

**Training interface.** Start from the checksummed M5 `.pt` for both arms. Freeze the actor normalizer, the first three affine layers and the action distribution's learned standard deviation. Keep stock PPO and the adaptive optimizer, reward, critic and its normalization. A training-only Adam hook damps last-layer updates in directions that produce large changes on the M5 feature bank; after every step it bounds the total action RMS change from the initialization to `0.0015` on each of the walking and standing banks. The bank contains observations from our own M5 native rollouts only, using separately seeded +0.22–0.78 m/s draws, stop ticks outside both score suites, and perturbed stands at 4.5/94.5/184.5/274.5 degrees. Unitree is a separate benchmark. No bank, trust-region hook, teacher or dispatch enters the exported single normalizer/MLP. Source: [optimizer hook](../remote/g1_walk_retention.py) and [CPU pilot](../remote/check_g1_walk_retention.py). Bank (`artifacts/g1-training/m6-retained-ppo-bank-v1/m5-anchor.npz`) SHA-256 `ced78b99dfb8188080c304a2b825f3849c394efc12b46ab573aa49385fc2b69b`.

**CPU evidence, November 28, 2026.** Each arm trained 36 updates with eight worlds, 17.28 s simulated per world, on each of seeds 42 and 43. The first policy exports were byte-identical across arms within each seed. Only the final affine weights and bias changed in the final actor states; all 24 saved exports kept M4 and the extra-speed walks. The selected treatment saves kept M5 and both push guards (20/20 original and shifted). The first save on seed 42 also kept M5 and both push guards, unlike the unretained smoke's M4 failure. Stop counts below come from the live training command sampler, not native scoring.

| CPU seed | Actual walk-to-stop draws, control → treatment | Best nominal, control → treatment | Final nominal, control → treatment |
| --- | --- | --- | --- |
| 42 | 4 → 7 | 4/9 → 6/9 | 3/9 → 2/9 |
| 43 | 2 → 3 | 4/9 → 5/9 | 4/9 → 5/9 |

**Warm start.** Direct M5 resumes regress the shifted stop score. Initialize only the final weights/bias from our [offline 6/9 nominal, 8/9 shifted actor](commands.md#single-actor-retention-november-28-2026). Check all unchanged actor tensors against M5 before applying the checksummed layer. Retain the same imported layer as the trust-region center and use environment reward for all PPO updates. All 24 warm saves preserve the walking gates; the best controls clear the standing guards and reach 8/9 nominal and 8/9 shifted on seed 42, then 9/9 and 7/9 on seed 43. The stop-heavy arm did not beat the controls. The CPU signal supports trying the warm start at scale, not assuming more updates or more stops alone will help.

**Approved GPU pair, November 28, 2026.** On the existing RTX PRO 4500 Blackwell Pod, the x86-64 Linux lock and the M5, bank, warm-start and source checksums passed. Both resolved plans (`artifacts/g1-training/m6-warm-ppo-plans-v1/`) matched the archived configurations byte for byte. In the CPU-only Linux replay of the training preflight (`artifacts/g1-training/m6-warm-pod-v1/linux-audited/linux-preflight.log`), control and treatment completed 36 updates with eight worlds. Only the final actor layer changed; control drew 5 stops from 14 eligible resamples and treatment drew 7 from 12. These counts verify training exposure, not the stop evaluation. Native CPU scoring of all 12 Linux pilot exports confirmed M4 and both extra walking speeds on each. The control reached 9/9 nominal and 7/9 shifted in the same save; the treatment's final save reached 9/9 nominal and 6/9 shifted. None cleared both stop suites. Linux CPU scores (`artifacts/g1-training/m6-warm-pod-v1/linux-audited/scores/`).

The CUDA preflight (`artifacts/g1-training/m6-warm-pod-v1/cuda-check.log`) passed before the control started at 10:17:10 UTC. The first launcher stopped **after** the control finished: its exact YAML check compared MJLab's pre-construction `scene.terrain.num_envs: 1` with the `512` propagated from `scene.num_envs` at startup. The approved second run started at 10:33:57 UTC and finished at 10:36:56 UTC without repeating the control. Both runs used the same parent, warm start, seed 42, 512 worlds and 75 updates; only the eligible stop probability (20% versus 50%) and run name differed.

**Config fix.** `--resolve-only` and the CPU exposure preflight now serialize the two terrain fields copied by pinned MJLab (`num_envs` and `env_spacing`) without modifying the training configuration. Re-resolving both plans on locked Linux with CUDA hidden matched each runtime `params/env.yaml` byte for byte. The CPU exposure check still accepts the exact historical M5 plan. Do not skip runtime config comparison when regenerating a launch bundle. Compare the two runtime agent YAMLs apart from `run_name`: upstream normalizes some agent keys while instantiating the runner, so the pre-run agent YAML remains an intent record.

**GPU result: M6 still open.** The training audit (`artifacts/g1-training/m6-warm-pod-v1/snapshot-fix/gpu-training-audit.json`) verified native checkpoint hashes and counters, retention bounds and finite TensorBoard scalars. Both final shared counters were 152,712. The control drew 421 stops from 1,908 eligible resamples; the treatment drew 859 from 1,711. Both ended at the walking action-RMS bound of 0.0015. Native CPU scoring of all 40 checksummed exports found **no export with 9/9 on both stop suites**. The best joint saves were control `model_6320` and treatment `model_6304`, both 8/9 nominal, 8/9 shifted and 9/15 off-grid; both passed M4, M5, extra walking and both sets of pushes (20/20 each). The treatment's later `model_6348` tied the 8/9 + 8/9 stop scores. The final saves regressed to 6/9 + 8/9 and 6/9 + 5/9, respectively. Native scores (`artifacts/g1-training/m6-warm-pod-v1/native-scores/`) · Standing and push checks (`artifacts/g1-training/m6-warm-pod-v1/native-gates/`) · Matched replay (`artifacts/g1-training/m6-warm-pod-v1/matched-gpu-025-460.mp4`).

The checksummed local bundles are `exposure-control.tar.gz` (`artifacts/g1-training/m6-warm-pod-v1/exposure-control.tar.gz`) (`9f22d0db602b38135b1d053b4e2282f2caf9fd016e122752cda826b78e1b699d`) and `exposure-stops.tar.gz` (`artifacts/g1-training/m6-warm-pod-v1/exposure-stops.tar.gz`) (`c365d7ff1428b36035b03b85684b1a1dca71b14e24397ebed65897412cf1ef16`). They contain all ONNX exports, TensorBoard events, runtime configs and manifests pointing to the native saves on the persistent volume. The best native checkpoints were also copied locally; the control (`artifacts/g1-training/m6-warm-pod-v1/snapshot-fix/exposure-control-model_6320-parity.json`) and treatment (`artifacts/g1-training/m6-warm-pod-v1/snapshot-fix/exposure-stops-model_6304-parity.json`) export parity checks passed with maximum action errors below `1.7e-6`.

**Next: CPU only.** The [native crossover](commands.md#stop-crossover-diagnosis) isolates late planar motion and shows why neither changing the incoming gait nor choosing a different fixed stop response is sufficient. Do not repeat the stop-frequency pair. Use the [CPU gate below](#m6-next-cpu-gate) before requesting another GPU job.

Reproduce the bank and one CPU arm from the repository root (fresh outputs):

```sh
root=$PWD
run="$root/artifacts/g1-training"
parent="$run/m5-fast-forward-v1/transfer/fast-forward-control/model_6280.pt"
bank="$run/m6-retention-repeat/m5-anchor.npz"
uv run --locked --extra policy --with onnx==1.23.2 python experiments/g1_m6_retention.py \
  --parent "$run/m5-fast-forward-v1/cpu-eval/fast-forward-control/policy-6288.onnx" \
  6cbffc0cb64ec68918966eb9c0c1494e6c45356f270e1ca2e9a0e9aec21e186b --output "$(dirname "$bank")"
digest=$(shasum -a 256 "$bank" | cut -d' ' -f1)
cd "$root/third_party/unitree_rl_mjlab"
PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled uv run --offline --no-project --python 3.12 \
  --with-requirements "$root/remote/requirements-reference-macos.txt" --with onnx==1.23.2 --with imageio-ffmpeg==0.8.1 \
  python -u "$root/remote/check_g1_walk_retention.py" exposure-stops "$parent" "$bank" "$digest" \
  "$run/m6-retained-ppo-repeat" --seed 42
cd "$root"
uv run --locked --extra policy --with onnx==1.23.2 python experiments/g1_m6_retention.py \
  --score-runs "$run/m6-retained-ppo-repeat/pilot" --output "$run/m6-retained-ppo-repeat-scores"
```

To reproduce the warm CPU pilot, add `--warm-start ONNX SHA256` with `artifacts/g1-training/m6-retention-v1/settling-anchor-1.0.onnx` and `1bbf3ca00cd2545e98bacfb0412a0e67d4bdd0b9ded0d1f86fdd5f7341d6ffa8`. To rebuild that ONNX, add `--update settling PATH SHA256` to the bank command, pointing to `m6-stop-settling-v1/transfer/stop-settling/policy.onnx` under the run root, SHA-256 `83a7dc60b88d290559a0a456df9a70ee5c40afb6e33a3599a422a84a129a9cb5`. The Linux entry point is `remote/train_g1_curriculum.py` with `--retention-bank BANK SHA256 --retention-start ONNX SHA256` for both `exposure-control` and `exposure-stops`. Use `--resolve-only DIR` to validate without launching and `--shifted` when scoring runs to include both stop suites. The native evaluator and the raw preview are unchanged.

### M6 next CPU gate

**GPU no-go.** The paired CPU experiment below was completed on November 28, 2026. It did not justify scaling. No Pod, GPU job, or locked Linux run was started for this follow-up.

1. **Change one term.** In both arms use the checksummed M5 native parent and retention bank, the GPU control `model_6320` ONNX final layer as the warm start, and the 20% eligible-stop sampler. This imports the single final layer; it is not an optimizer resume from `model_6320`. Freeze the same 98 inputs, normalizer, hidden layers, retention limit and physics. The treatment alone adds `-0.20 * clip((world_xy_pelvis_speed_mps - 0.08) / 0.04, 0, 1)^2` through the zero hold following a moving-to-zero event. The native limit stays at `0.10 m/s`; the proposed training term has a margin and saturates at `0.12 m/s`, leaving stock tracking to penalize larger speeds. Keep the yaw tracker unchanged. Log planar violations, last violation time, completed 2 s/4 s stop exposures by speed band and switch phase, and action retention. A CPU probe must show identical rewards for moving commands and stand-from-reset (including pushes), and test reset/resample clearing and next-tick timing in the pinned task. Stop-age/event state is training-only and never enters ONNX.
2. **Use CPU evidence, not the best-looking frozen score.** Run the matched pair at 32 worlds for 36 updates per seed (`42`, `43`), saving every four updates. Score all saves on the frozen suites and use the existing 15 off-grid cases to select one save per arm and seed by passes, then fewer late planar violations, then earliest save. Before fitting, freeze a separate 27-case native validation bank: use NumPy seed `632027`, three speed bands on `[0.20, 0.80]`, and the three phase bins `(tick % 30) // 10`. Sample three speeds uniformly per speed/phase cell and nine distinct integer ticks per phase from `160..340` (3.2–6.8 s), excluding the ticks in the frozen and development suites. Keep these pairs out of development and any scripted training schedule. Score only the selected saves and the warm start on that bank. Compare late violations, final-window peak speed, tracking and falls, not just return. If training exposure has poor speed/phase coverage, fix the common CPU sampling before drawing a reward conclusion.
3. **GPU go/no-go.** Request approval only if the CPU treatment passes M4/M5 and both extra walk/push guards on both seeds, keeps at least 8/9 on each stop suite, and gains at least 3/27 validation passes over both the matched control and warm start on one seed without a validation regression on the other. These are spend criteria, not acceptance thresholds. If one export clears all frozen gates, keep the GPU off and test restart. With no holdout gain, do not scale. Diagnose common exposure coverage first; if adequate, compare final-layer-only learning against a single capacity change under the same walking/standing action checks on CPU, not a blanket loosening of the trust region.
4. **If approved, run one bounded GPU pair.** Prepare and verify a fresh checksummed launch bundle, source/lock/parent, allowed runtime YAML diff and locked Linux CPU smoke before asking the user to start the existing Pod. After CUDA and export parity checks, cap the same pair at 512 worlds and 75 updates per arm, exporting immutable saves every four updates. Score every save natively; preserve a qualifying save and record matched replays for an intermediate and the final export. No automatic extension or repeats. The forward gate remains 9/9 nominal and 9/9 shifted in the same single actor, with all earlier gates preserved; passing it is not the end of M6.

**CPU preflight and pair.** The live probe (`artifacts/g1-training/m6-stop-response-v1/probe.json`) checked 16 worlds for 900 policy ticks, with the pinned Unitree revision and macOS reference dependencies (CUDA hidden). It verified 10 first post-stop samples, no added cost on 10,674 moving ticks or 1,483 non-transition stand ticks, and no cost in a perturbed stand-from-reset at 0.214 m/s. The handoff observation masks phase and retains the actual action; the proposal first charges the next integrated tick. Six command resamples and four partial resets cleared the stop state. For the reward, named free-joint XY velocity addresses expose the integrated world-frame pelvis velocity before the upstream interval push event; there is no extra physics step. The checkpoint metadata counts completed 2 s and 4 s uninterrupted zero holds and planar violations by incoming speed band and phase; reset-ending ticks are not counted as completed holds.

The training audit (`artifacts/g1-training/m6-stop-response-v1/training-audit.json`) verifies all 40 checkpoints (final shared counter `151776` in every arm), unchanged normalizer and hidden weights, the `0.0015` anchor limit, finite TensorBoard scalars, and matching native and ONNX weights. The runtime YAML differs only by the reward term and run name within each pair. The first saves were byte-identical within each seed. Raw action parity (`artifacts/g1-training/m6-stop-response-v1/action-parity.json`) on the six selected and final checkpoints found maximum error `1.67e-6` across 196 walking, standing and post-stop observations per export. The 512-world intent configs (`artifacts/g1-training/m6-stop-response-v1/gpu-intent/SHA256SUMS`) resolve locally and have the same allowed diff. They are not a launch bundle and were not tested on locked Linux.

**Decision.** The frozen holdout (`artifacts/g1-training/m6-stop-response-v1/validation.json`) was created before fitting (SHA-256 `1c748f5035f1c5810e55a63a86d2af3968cf10c7c2d03a4a66024de874908492`). The native decision report (`artifacts/g1-training/m6-stop-response-v1/scores/decision.json`), SHA-256 `d08de22073c49a2b5a999d501d2a5e522f8880c584bfb06c1aae85301a96b629`, records treatment gains of `−1` and `+2` versus the stronger baseline in seeds 42 and 43. Both selected treatment exports miss the 8/9 floor on at least one frozen suite. No export clears both 9/9 gates. The penalty can help some unseen cases but has not earned a GPU run; see the [scores and exposure limits](commands.md#stop-margin-cpu-result).

**Wider CPU experiment.** Both original arms in each seed completed 2 s in only six of the nine speed/phase cells. In the lowest speed band they completed only one four-second hold per arm per seed, all in the same phase third. Try increasing the CPU world count from 32 to 192 in both arms before changing the sampler or actor capacity. With the same commands, 36 updates and matched reward pair, the hypothesis is that more worlds per update will cover the missing states. Require two seconds of uninterrupted zero command in all nine cells and four seconds in all three low-speed phase cells in each fixed-actor probe and in each finished fit. Keep the native gates and save selection unchanged. More worlds also increase PPO's batch size; a change in score cannot be attributed solely to coverage. The new 27-case bank (`artifacts/g1-training/m6-stop-coverage-v1/validation.json`) (seed `632192`, SHA-256 `3c01caf32c472c577f0a2c45b85c97d9eae11ef9b7b391c7548eefe49f02e61c`) was frozen before fitting and excludes even the original holdout's switch ticks.

The 192-world fixed-actor probes passed coverage in both seed 42 (`artifacts/g1-training/m6-stop-coverage-v1/probe-seed42.json`) and seed 43 (`artifacts/g1-training/m6-stop-coverage-v1/probe-seed43.json`). In the low-speed band their four-second hold counts were `6/8/4` and `1/8/4` in phase order. The reward checks still pass on moving inputs, stand-from-reset, the handoff and the following integration tick. The six 512-world config files also re-resolved byte-for-byte against the archived intent on macOS. Neither check is evidence of learned improvement or a locked Linux run.

### M6 wider CPU result

The four 192-world fits completed 36 updates each in about 5½ minutes when run together on macOS. The training audit (`artifacts/g1-training/m6-stop-coverage-v1/training-audit.json`), SHA-256 `7f2d1d5cacd6db82d01557e5099441fae54c5079db141385f29b5b4ee8ccb0f2`, verifies all 40 exports and the matched YAMLs. Each fit saw 64–70 real moving-to-zero events. Three fits covered every two-second speed/phase cell; seed 43 treatment missed the middle-speed, middle-phase cell. Seed 42 control missed one low-speed phase cell at four seconds. The successful fixed-actor probes did not guarantee coverage under PPO exploration.

The eight selected and final exports (`artifacts/g1-training/m6-stop-coverage-v1/action-parity.json`) match their checkpoint's raw actions within `1.44e-6` on 196 observations per save.

**GPU no-go.** The decision report (`artifacts/g1-training/m6-stop-coverage-v1/scores/decision.json`), SHA-256 `5aefce05d0a315f5590f71e9bb6c9bfaa22695aa3a9131abd604124911855b9f`, finds no export that clears both frozen suites and treatment gains of `0` and `−3` over the stronger baseline on the fresh holdout. Seed 42 selected the same export in both arms, before either saw any stop. Seed 43 treatment `model_6312` reached 9/9 nominal and 8/9 shifted but only 18/27 on the fresh holdout, versus 21/27 for the matched control. Do not repeat the wider pair or launch it on a GPU.

**Next test.** Use a small, shared training cohort that samples incoming speeds and switch phases by cell and holds eligible stops at zero for at least four seconds. Use newly seeded training durations, not any evaluation timing table, and leave the remaining worlds on the stock sampler. Audit actual PPO coverage, not just fixed-actor exposure. Require a save to have seen at least one completed two-second hold in every cell before applying the same development ranking; do not choose it on the frozen or held-out scores. Keep the earlier native gates and freeze a new holdout before fitting. If that controlled pair still shows no repeatable gain after adequate exposure, test additional actor capacity under the same action-retention limits instead of another coverage sweep.

Reproduce the CPU experiment from the repository root (fresh output):

```sh
root=$PWD
run="$root/artifacts/g1-training"
out="$run/m6-stop-response-repeat"
parent="$run/m5-fast-forward-v1/transfer/fast-forward-control/model_6280.pt"
bank="$run/m6-retained-ppo-bank-v1/m5-anchor.npz"
bank_sha=ced78b99dfb8188080c304a2b825f3849c394efc12b46ab573aa49385fc2b69b
warm="$run/m6-warm-pod-v1/native-scoring/exposure-control/pilot/model_6320.onnx"
warm_sha=a80696c9c34ba1238226479f82670748d5478b31f725fdc1ceb1e5813952c0b5
uv run --locked python experiments/g1_m6_stop_validation.py "$out/validation.json"
cpu() {
  CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled OMP_NUM_THREADS=1 \
    uv run --offline --no-project --python 3.12 --with-requirements "$root/remote/requirements-reference-macos.txt" \
    --with onnx==1.23.2 --with imageio-ffmpeg==0.8.1 python -u "$@"
}
(
  cd third_party/unitree_rl_mjlab
  cpu "$root/remote/check_g1_stop_response.py" "$parent" "$warm" "$warm_sha" "$out/probe.json"
  for seed in 42 43; do
    for arm in stop-response-control stop-response-penalty; do
      cpu "$root/remote/check_g1_walk_retention.py" "$arm" "$parent" "$bank" "$bank_sha" \
        "$out/$arm-seed$seed" --seed "$seed" --warm-start "$warm" "$warm_sha"
    done
  done
)
cpu remote/audit_g1_stop_response.py "$out" "$parent" --bank-sha256 "$bank_sha" --warm "$warm" "$warm_sha"
uv run --locked --extra policy --with onnx==1.23.2 python experiments/g1_m6_score_stop_response.py \
  "$out" "$out/scores" --warm "$warm" "$warm_sha"
```

To reproduce the 192-world run, use a fresh `out` and add `--wide` to the bank builder, probe, fitter, audit and scorer above. Run the probes with `--seed 42` and `--seed 43`, writing `probe-seed42.json` and `probe-seed43.json` in `out`. The fixed-actor probes and fits can run in parallel after the validation bank is frozen. The decision report requires positive counts for all `completed_2s` entries and the first three `completed_4s` entries in both probes and all four fits before considering the GPU gate.

### M6 scheduled stop cohort

The wider run exposed two problems: collecting more random samples still missed some cells, and development ranking could select a checkpoint saved before any stop. The scheduled CPU experiment tests whether the same near-threshold reward helps once both arms have seen comparable stop practice. Both arms resume the same warm actor, use the same anchors and 36 PPO updates, and differ only by the planar quiet-margin reward. Only the final actor layer can change.

Of 90 worlds per fit, 45 follow the balanced `phase-grid-v1` schedule (five per speed/phase cell); the rest keep the previous sampler. Scheduled walks last 3–5 s plus up to one phase cycle to match a seeded clock tick in the assigned phase third. The command then stays zero for 4.25–5.25 s before the next walk, unless the environment resets. Command attempts and real moving-to-zero starts are tracked separately: only an incoming body-frame forward speed of at least 0.15 m/s counts as a start. The live 54-world probes check the clock, phase mask, action history, hold timer, reward and reset semantics, not how much the actor learns.

The 27 unseen cases (`artifacts/g1-training/m6-stop-cohort-v1/validation.json`) were frozen before training (SHA-256 `d980ab2bda8493cc12b2e6c9bde7a8ed3b9dce3bc793d63e287212ccffb8c802`). Development selection excludes saves before the assigned cohort has completed a two-second stop in each cell. The GPU decision also requires a completed four-second cohort stop in each low-speed phase cell in all four fits. Neither check changes any native acceptance score: one actor must still pass 9/9 nominal and 9/9 shifted with the walking, standing and push gates.

**Coverage passed.** All four fits finished within 2m47s of training. The training audit (`artifacts/g1-training/m6-stop-cohort-v1/training-audit.json`), SHA-256 `836dbc4eb8bab3f6562af18ab231fed375fdb23d874b9695237918d4d2b7219c`, verifies all 40 exports and links the two probes. Each fit recorded 85–90 genuine scheduled moving-to-zero starts, plus ordinary stops outside the cohort. Each completed at least six two-second holds per cell and at least three four-second holds per low-speed phase. The first eligible save was `model_6296` in all four arms (17 updates in), not the first identical export.

**GPU no-go.** The decision report (`artifacts/g1-training/m6-stop-cohort-v1/scores/decision.json`), SHA-256 `0d865a6068c273be82320de0527fa41cbba0bea7f701a8c246908de69eb71a21`, finds no common 9/9 + 9/9 checkpoint. Both arms scored 20/27 on the new holdout in both seeds (warm start 19/27), with no gains attributable to the stop-margin term. All four selected saves met the previous walking, standing and push gates. The eight selected and final exports (`artifacts/g1-training/m6-stop-cohort-v1/action-parity.json`) match their checkpoint's raw actions within `1.431e-6` on 196 observations per export. [Scores and replays](commands.md#scheduled-stop-cohort-result) show that settling, not falling, remains the problem. This rules out missing speed/phase cells in this pilot, not insufficient training duration or limits in the current observation set.

**Next CPU comparison.** Keep the cohort, warm actor, seeds 42/43, 90 worlds and 36 updates. Use the no-penalty arm as control. Let the treatment update the final hidden affine layer as well as the output layer, without adding observations or changing inference. Measure raw-action drift against the warm actor directly on the same walking and standing banks and keep the `0.0015` RMS limit per regime. Freeze another holdout before fitting, then use the same coverage-qualified selection and native gates. Ask for GPU approval only if the new capacity meets the two-seed spend criteria above; if a CPU save already passes, run restart trials with that save instead.

To reproduce, use a fresh `out` with the same inputs and commands above. Use `--cohort` instead of `--wide` for the bank builder, both per-seed probes, audit and scorer, and train `stop-cohort-control` and `stop-cohort-penalty` with neither flag. The arm name selects the fitter's 90-world config. No GPU is needed for these checks.

### M6 actor capacity on CPU

**Hypothesis.** Let the actor adapt its last hidden affine layer as well as its output layer so it can distinguish post-stop states that the current hidden features conflate. Use stock rewards in both 90-world arms, the same scheduled stop cohort, seeds 42/43, and 36 updates from the same warm start. Keep the first two hidden layers, normalizer, action distribution, physics, and 98-input/29-output contract frozen. The treatment projects the same feature-damped optimizer steps toward the warm weights until the measured raw-action RMS is at most `0.0015` on each original full bank (8,255 walking and 1,800 standing observations). Independently recompute this bound for every export. The control keeps its original output-only projection. No Unitree actions are used in training.

The 27-case holdout (`artifacts/g1-training/m6-stop-capacity-v1/validation.json`) uses seed `632091` and excludes all switch ticks from the three earlier validation banks and the frozen and development suites. It was written before fitting, SHA-256 `4af068eab6702328c3fef0022dbc1e2a6e6e46b7c91a3e32709e7b17ab803b3b`. Keep the same development ranking, cohort coverage, and GPU spend rules as the scheduled stop experiment. The scores are not reward targets.

**Training and export audit.** On November 28, 2026, the four fits finished in up to 2m49s of training on macOS CPU. They recorded 83–90 genuine cohort stops, at least five two-second holds in each cell, and at least three four-second holds in each low-speed phase. The training audit (`artifacts/g1-training/m6-stop-capacity-v1/training-audit.json`) verifies exact paired runtime environment YAMLs, the declared trainable tensors, finite scalars and all 40 checkpoint/export pairs; SHA-256 `f5d7fa1109e65089b7806c771a19f1acdcc5e51cf58362df6f8e838a29bcd620`. The 20 control exports are byte-identical to the earlier scheduled cohort controls. Independently measured peak raw-action RMS was `0.001500002` walking (within float32 tolerance) and `0.0010881` standing.

**Decision: forward gate passed on CPU; do not scale.** The decision report (`artifacts/g1-training/m6-stop-capacity-v1/scores/decision.json`), SHA-256 `6d4532d8d649441464d0dda85f4551159e710f61c4eb70a7b24723693aa2ae72`, found one save clearing all frozen forward gates. It is earlier than the cohort cutoff for development selection (23 scheduled starts, no completed two-second hold yet). In the separate coverage-qualified comparison, both treatments improved by just one holdout pass (20/27 vs 19/27 controls; warm start 16/27), below the three-pass spend threshold. The earlier qualifying save scores 21/27 on the same bank. The nine selected, final and qualifying saves (`artifacts/g1-training/m6-stop-capacity-v1/action-parity.json`) match native ONNX and checkpoint raw actions within `1.431e-6` on 196 observations each. [Forward stop and restart results](commands.md#forward-stops-and-restarts-pass) do not imply a full M6 pass. No GPU job or paid instance was started.

To reproduce, use the [CPU recipe](#m6-wider-cpu-result) with a fresh `out`. Pass `--capacity` to the bank builder and scorer, and `--capacity --bank "$bank"` to the audit. Run both probes with `--cohort`. Fit `stop-cohort-control` and `stop-cohort-penultimate` with neither flag for each seed. The fitter's `--smoke` option verifies a single update on CPU before the full fits.

### M6 reverse stop follow-up

**Hypothesis.** The [reverse CPU probe](commands.md#reverse-tracking-passes-settling-does-not) finds full tracking and no falls, but two late planar stops. Test whether practicing actual reverse-to-zero transitions improves settling without giving up any forward gate. Resume the exact forward-qualified `model_6288.pt` in both arms. Of the 90 worlds, change only the sign of the command in the 15 low-speed practice lanes (five per phase bin); both arms sample the same absolute range of 0.21–0.32 m/s. Leave the other lanes, rewards, actor inputs, schedule lengths and physics unchanged. Each fit runs 36 CPU updates with seed 42 or 43. Only the last hidden affine and output layers can move, with the existing `0.0015` raw-action RMS cap per walking and standing bank measured from the resumed parent.

Freeze 9 development and 18 holdout cases with disjoint off-grid switch ticks before fitting (bank (`artifacts/g1-training/m6-reverse-practice-v1/reverse-bank.json`), SHA-256 `ae78e3fe2ea33af27fd6418845096d31caf6d4e716067662a7bbcd464c7c7181`). The training schedule uses shorter, independently drawn walking holds and does not use any evaluation cases or Unitree actions. Track genuine direction-specific starts and uninterrupted two- and four-second holds separately from passing the native settling test. Rank saves only after a completed two-second hold in each phase bin, by development passes, fewer late planar ticks and earlier iteration. The holdout is diagnostic; a replacement must pass all three frozen reverse trials and re-pass all frozen forward stops, restarts, standing, walking and pushes in the same export.

**Coverage and export checks.** On November 28, 2026, all four macOS CPU fits finished within 2m43s. The reverse arms recorded 26 and 28 genuine reverse stops. They completed at least three two-second holds and two four-second holds in each phase bin. The audit (`artifacts/g1-training/m6-reverse-practice-v1/training-audit.json`), SHA-256 `c1a827b7ed40d759ed3c0042eae77895e41fe6a1739fa723b79855db1a0abd97`, verifies all 40 exports, paired runtime configs and independent maximum RMS drift of `0.0015000` walking and `0.0011259` standing. The seven distinct selected and final exports (`artifacts/g1-training/m6-reverse-practice-v1/action-parity.json`) matched checkpoint actions within `1.08e-6` on 236 observations per export, including reverse and post-switch states.

**Decision: no replacement and no GPU follow-up.** The [scores and replays](commands.md#reverse-practice-does-not-clear-the-gate) show no improvement over the parent's 1/3 frozen reverse stops. The decision report (`artifacts/g1-training/m6-reverse-practice-v1/scores/decision.json`) has SHA-256 `43b7594e24645ba3be5d1a5defb860d5325f7390e90bc138489bcc7eb21f69f1`. The two reverse selections score 7/18 and 4/18 on the holdout versus 8/18 and 7/18 for their controls, and each drops two forward stops and two restarts despite meeting the walk/stand action cap. A settling-only probe (`artifacts/g1-training/m6-reverse-practice-v1/hold-length-probe.json`) also reproduced the two hard phases at shorter, phase-matched 3.4–5.4 s approaches: the parent failed all eight of those stops, while Unitree passed all eight. This does not rule out longer training, but neither a missing phase bin nor a long evaluation approach alone explains the failure.

For the braking follow-up, see [targeted reverse braking on CPU](#m6-targeted-reverse-braking-on-cpu).

Reproduce on CPU from the repository root with the `cpu()` wrapper above and fresh output:

```sh
root=$PWD
run="$root/artifacts/g1-training"
out="$run/m6-reverse-practice-repeat"
parent="$run/m6-stop-capacity-v1/stop-cohort-penultimate-seed43/pilot/model_6288.pt"
parent_onnx="${parent%.pt}.onnx"
bank="$run/m6-retained-ppo-bank-v1/m5-anchor.npz"
uv run --locked --extra policy python experiments/g1_m6_reverse_bank.py "$out/reverse-bank.json"
(
  cd third_party/unitree_rl_mjlab
  for seed in 42 43; do
    for arm in control reverse; do
      cpu "$root/remote/check_g1_reverse_practice.py" "$arm" "$parent" "$bank" \
        "$out/$arm-seed$seed" --seed "$seed" --reverse-bank "$out/reverse-bank.json"
    done
  done
)
cpu remote/audit_g1_reverse_practice.py "$out" "$parent" "$parent_onnx" "$bank"
uv run --locked --extra policy --with onnx==1.23.2 python experiments/g1_m6_score_reverse.py \
  "$out" "$out/scores" --parent-onnx "$parent_onnx"
```

### M6 targeted reverse braking on CPU

**Hypothesis.** Preserve forward stop and restart behavior directly instead of relying on the walk/stand anchor as a proxy. The transition bank (`artifacts/g1-training/m6-reverse-braking-v1/forward-transitions.json`) records 150 policy ticks after each handoff across 12 off-grid forward stop/restart cases from the forward-qualified parent. Both new arms retain the same `0.0015` action-RMS cap separately on all four regimes, with 1,800 observations per new regime. The reverse exposure, start checkpoint, 90 worlds, seeds 42/43, update cap and policies' 98 inputs/29 actions stay unchanged across the pair.

The treatment alone incurs a planar-speed cost for the first four seconds after a genuine reverse-to-zero start. The weight is `-2.0`, scaled by upstream `dt`. The cost uses `speed² / (speed² + 0.10²)` and linearly decays to zero so there is more incentive to brake early than late. Use the training-only signed trigger, not an extra observation or an inference branch. The fresh reverse bank (`artifacts/g1-training/m6-reverse-braking-v1/reverse-bank.json`) is disjoint from both earlier banks and the frozen reverse switch ticks (SHA-256 `223dfa2a09630d7c06323fc32053960164f33438a660e25114719e6c02fd009e`).

**Coverage and checks.** The audit (`artifacts/g1-training/m6-reverse-braking-v1/training-audit.json`) (SHA-256 `1cc2039360fd0eb487e44505bb861180fa532aeffbd1d6988233c26d6ca7335b`) verifies all 40 exports, paired configs and bit-identical actor tensors before exposure. The two treatment runs logged a negative braking contribution and completed a genuine two-second hold in each bin. Both seed-43 arms missed a four-second hold in one phase; the short fits do not rule out longer training. The four per-regime maximum action RMS differences from the parent were `0.001338` walking, `0.000713` standing, `0.001500` stopping and `0.001499` restarting. Seven selected and final exports (`artifacts/g1-training/m6-reverse-braking-v1/action-parity.json`) matched their checkpoints within `1.32e-6` on 236 observations each.

**Decision: reverse remains open on CPU.** The [native scores](commands.md#targeted-braking-preserves-forward-but-not-reverse) show that one braking save retained all prior gates, but neither seed improved the frozen reverse pass count and the off-grid holdout showed no consistent gain. The decision report (`artifacts/g1-training/m6-reverse-braking-v1/scores/decision.json`) is SHA-256 `f9cfadf5f4f2f3b5c0807395b12c3b8c9a1c0aca20d127275a7893f0d7af9b10`.

**Check whether the action cap hid a gain.** In a separate diagnostic, apply `parent + scale × (braking − matched control)` on the four trainable tensors at iterations 6312 and 6323 for each seed. Score scales 1, 2, 4, 8 and 16 on development, then run a seed's best export on the frozen and fresh holdout gates only if it beats the parent on development. Once the rollouts diverge, this difference includes downstream training effects; it is not an isolated braking gradient. The scale report (`artifacts/g1-training/m6-reverse-braking-v1/scale-probe-native/decision.json`) (SHA-256 `319ef2cb8dacb64a417c4013e3a07c3d4f10a748b511ac46112005a025ee7cb8`) confirms the seed-42 8× direction improves the fresh reverse holdout from 5/18 to 9/18 but still passes only 1/3 frozen reverse, and drops to 9/18 forward stops and 6/18 restarts. Seed 43 has no comparable gain. The scale probe produces diagnostic ONNX exports, not resumable training checkpoints.

**No GPU recommendation yet.** All four fits took less than three minutes of CPU training each. More of the same update, or globally increasing the cap, is not justified by this result. The [follow-up](#m6-denser-reverse-practice-on-cpu) concentrates actual zero-hold samples around reverse transitions with complete phase coverage while holding the validated forward handoff bank fixed.

To reproduce, use the preceding recipe with fresh output, add `--braking` to the reverse bank builder, and replace the arms with `control` and `braking`. Generate the transition bank before fitting:

```sh
uv run --locked --extra policy --with onnx==1.23.2 python experiments/g1_m6_forward_transition_bank.py \
  "$parent_onnx" "$out/forward-transitions.npz"
transition_sha=$(shasum -a 256 "$out/forward-transitions.npz" | cut -d ' ' -f 1)
```

Pass `--transition-bank "$out/forward-transitions.npz" "$transition_sha"` to each fit and to the audit. The scorer verifies the protocol and uses the same native gates. The fixed forward-transition bank produced SHA-256 `fc5cfd7934f5fb552ebd08e2746e0d9e147d7184555a662cc256f2627bf02a21` in this run.

Run the diagnostic with `uv run --locked --extra policy --with onnx==1.23.2 python experiments/g1_m6_braking_scale_probe.py "$out" "$out/scale-probe" --parent-onnx "$parent_onnx"`.

### M6 denser reverse practice on CPU

**Hypothesis.** A higher share of uninterrupted reverse-to-zero holds may produce a better brake than increasing reward weight or optimizer step size. Re-run the earlier braking arm as the control. In the treatment, convert 30 otherwise unscheduled worlds to the same reverse schedule (15 → 45 reverse worlds, 5 → 15 per phase). Leave all 30 scheduled forward worlds in place and keep 15 unscheduled worlds. Incoming commands still span −0.32 to −0.21 m/s, and the new worlds use the same phase timing, move/hold durations and training-only braking cost. Keep the parent, all four action-retention banks, seeds 42/43, 90 worlds, and 36 updates fixed. The audit checks that each seed adds genuine *completed* four-second holds in every phase, not just more scheduled starts.

**Scoring.** Freeze a fresh nine-case development bank and 18-case holdout before fitting. The bank (`artifacts/g1-training/m6-reverse-density-v1/reverse-bank.json`) uses seed `632331`, the same speed/phase strata and a pool of 10.00–11.58 s switch times (SHA-256 `e8929a04ad3f5b25c6c65e8b4427e150408e34525d286bfb76dc9ab5cdb25bef`). Development and holdout have distinct switch times; neither uses an isolated-axis or cross-mode time. Earlier off-grid banks may share a switch time, but not a speed/time pair. Rank only saves with a genuine two-second hold in all phases on development passes, then fewer late planar ticks, then earliest save. Report holdout on the selection and test any frozen qualifier against the full set of prior gates. A gain on development alone does not justify scaling.

**Exposure and audit, November 28, 2026.** All four 90-world fits finished in under three minutes each on macOS CPU. Four-second reverse holds per phase increased from `[4, 5, 3]` to `[14, 10, 9]` on seed 42 and from `[4, 3, 0]` to `[10, 14, 9]` on seed 43. The audit (`artifacts/g1-training/m6-reverse-density-v1/training-audit.json`) verifies 40 checkpoint/export pairs, the exact paired YAMLs, signed coverage, finite training scalars and the braking signal in both arms (SHA-256 `dada802986c1ae244b23cc659cec5109ad6413b8d1fbba4bfec7026ed2a44c20`). All 20 control exports are byte-identical to the earlier braking exports. The peak raw-action RMS deviations were `0.001338` walking, `0.000734` standing, `0.001500` stopping and `0.001499` restarting. These are action differences on the four fixed banks, not guarantees about closed-loop performance.

**Decision: no replacement and no GPU follow-up.** The native decision report (`artifacts/g1-training/m6-reverse-density-v1/scores/decision.json`) has SHA-256 `64ea82c8e747652603d902449a8a120e8c5dda2f44979ef8e1f7615b1a50c34c`. The [scores and matched replays](commands.md#denser-practice-does-not-clear-reverse) show no qualifying export and no repeatable holdout gain. Eight selected and final exports (`artifacts/g1-training/m6-reverse-density-v1/action-parity.json`) matched checkpoint raw actions on 236 observations apiece, within `1.79e-6` (report SHA-256 `46d586e6bb3162161d889fc5c398e8d949c7ed7ab70d2ff7371d8da07e9ec127`). Increasing the share of reverse holds was not enough in these short fits. The [handoff diagnostic](commands.md#reverse-handoff-diagnosis) found that three of five native development misses entered below the training reward's speed cutoff. Test that cutoff separately from the command schedule.

To reproduce, use the [reverse CPU recipe](#m6-reverse-stop-follow-up) with a fresh `out`, the original forward parent and anchor bank, and the following changes:

```sh
transition="$run/m6-reverse-braking-v1/forward-transitions.npz"
transition_sha=fc5cfd7934f5fb552ebd08e2746e0d9e147d7184555a662cc256f2627bf02a21
uv run --locked python experiments/g1_m6_reverse_bank.py "$out/reverse-bank.json" --density
(
  cd third_party/unitree_rl_mjlab
  for seed in 42 43; do
    for arm in density-control dense; do
      cpu "$root/remote/check_g1_reverse_practice.py" "$arm" "$parent" "$bank" \
        "$out/$arm-seed$seed" --seed "$seed" --reverse-bank "$out/reverse-bank.json" \
        --transition-bank "$transition" "$transition_sha"
    done
  done
)
cpu remote/audit_g1_reverse_practice.py "$out" "$parent" "$parent_onnx" "$bank" \
  --density --transition-bank "$transition" "$transition_sha"
uv run --locked --extra policy --with onnx==1.23.2 python experiments/g1_m6_score_reverse.py \
  "$out" "$out/scores" --parent-onnx "$parent_onnx"
```

### M6 low-entry reverse braking on CPU

**Hypothesis:** keep the dense schedule and cost, but extend training-only braking eligibility to genuine reverse handoffs with signed incoming speed in `[0.05, 0.15)` m/s. The [handoff diagnostic](commands.md#reverse-handoff-diagnosis) motivated that interval. Both arms use the dense 45 reverse worlds, same 36 updates, four retention banks and original forward parent. Reuse the archived dense runs as controls after checking the exact paired runtime YAMLs. The sole runtime treatment field is `practice_speed_floor_mps`; reset, command and observation timing, and native thresholds stay fixed.

Use seed `632337` for the frozen off-grid bank (`artifacts/g1-training/m6-reverse-low-entry-v1/reverse-bank.json`) (SHA-256 `612a461bdc2d74d99da16983b8d6e6e8e451485410e9357f8b22b0af55d1163b`). The audit (`artifacts/g1-training/m6-reverse-low-entry-v1/training-audit.json`), SHA-256 `b77fdeab38d800cb5c7a4d17df37cc61a96e72a868e6efd81df1ca6999b3cb8d`, verifies 40 exports and counts newly eligible starts of `[4, 6, 6]` and `[6, 5, 5]` by phase on seeds 42 and 43. Both CPU fits took under 2m40s. The training smoke (`artifacts/g1-training/m6-reverse-low-entry-v1/smoke-low-entry.log`) also passed before fitting.

**Decision:** no repeatable holdout gain or frozen reverse improvement. The decision report (`artifacts/g1-training/m6-reverse-low-entry-v1/scores/decision.json`) (SHA-256 `6ce4c4b724c7174b0e162d300c32785989d9a1e9fff0b4a29ebb75129b8c499b`) has no qualifying export. Checkpoint parity (`artifacts/g1-training/m6-reverse-low-entry-v1/action-parity.json`) on eight selected and final exports stayed within `1.79e-6` across 236 observations per export. No GPU job was run. See the [native scores](commands.md#a-lower-braking-cutoff-is-not-enough).

To reproduce, use the [dense reverse CPU recipe](#m6-denser-reverse-practice-on-cpu) and a fresh output directory. Use `--low-entry` instead of `--density` for the bank builder and audit. Use `dense` and `low-entry` as the two arms, passing `--low-entry` to the fitter for both. Use the same transition bank checksum and scorer. The archived `dense-seed42` and `dense-seed43` outputs can substitute for fresh control fits.

### M6 project-policy transfer on CPU

Hypothesis: earlier project actors already have isolated motion and braking behavior that can transfer to one actor without losing forward stops. Use the [accepted forward actor](commands.md#forward-stops-and-restarts-pass) for protected forward and standing actions, the archived `delayed-5103` for reverse and lateral, and the archived `model_5400` for both turn directions. Unitree provides contract metadata and benchmark scores only. Training manifests (`artifacts/g1-training/m6-unified-distillation-v1/`) identify full artifact paths, actor and bank hashes, seeds, widths, save intervals and action errors; keep the checkpoint and ONNX out of Git.

Generate banks with `uv run --locked --extra policy --with onnx==1.23.2 python experiments/g1_m6_distillation_data.py BANK --actor ONNX SHA256 --seed SEED --modes MODES`. Use `--teacher ONNX SHA256` to label the learner's observations with the forward parent. `--successful-only` for new-mode teachers keeps complete motions with measured tracking and quiet recovery; optional offline handoffs carry the existing state and clock while changing the teacher that supplies the next action. Short forward training excludes both published stop schedules; long forward and non-forward training switch at ticks 750–814, outside the frozen isolated and cross-mode schedules.

Run `remote/fit_g1_command_transfer.py OUTPUT --parent ONNX SHA256 --bank BANK MODES` (repeat `--bank` as needed) from the isolated macOS CPU environment above, adding `--with onnx==1.23.2` and `PYTHONPATH="$PWD/src:$PWD/experiments"`. One balanced supervised loss updates one dense ELU actor. The forward parent's normalizer is frozen. `--initial` can rebase an archived source into that normalizer; check its actions against the source before fitting. Each checkpoint checks raw-observation actions against native ONNX before scoring. Run `uv run --locked --extra policy --with onnx==1.23.2 python experiments/g1_m6_score_transfer.py REPORT --manifest TRAINING_JSON` to apply the unchanged gates in order. Do not score the 100-episode cross-mode bank until one exact export passes every isolated gate.

See the [native transfer results](commands.md#transfer-from-earlier-project-actors). The first fit report (`artifacts/g1-training/m6-unified-distillation-v1/unified-scores.json`) SHA-256 is `9f5d0cf1e87f793956426a91b96ff00153f5aaaad327e54e2e14b88477a521a5`; the shared-standing report (`artifacts/g1-training/m6-unified-distillation-v1/shared-scores.json`) SHA-256 is `5e1b7de497fade34e26bf55133d24982b308f3448eae9af220fd24cdd22fd455`. No GPU job was run.

The reverse-qualified `model_3780` is from the earlier-initialized correction fit (`artifacts/g1-training/m6-unified-distillation-v1/corrected-early/training.json`), SHA-256 `5fcdaa68a0a15269caa37a583387af75dc999da428fcda1bbab56cac8deeb795`. Its gate report (`artifacts/g1-training/m6-unified-distillation-v1/corrected-scores.json`) SHA-256 is `40bb1154843d69339bc00e8756350036478c3c397e0d89a93183127c74e8ec54`. It uses the same native scene and adds exact −0.25 m/s training at independently seeded headings and switch times. A second bank copies only successful braking from the learner's states on a fresh schedule, using the archived `model_5100` before handing back to the forward parent. The training export does not contain either teacher as a separate actor.

### M6 lateral retention on CPU

The first signed-lateral fit trained on 24 successful exact-speed trajectories per sign, using the archived `model_4800` and `model_4900`. It preserved 3/3 reverse in 23/24 saves, but the only save retaining all earlier gates scored 0/6 lateral. Query the same teachers on independent learner states (`--teacher`, `--segment move`); add intermediate forward retention states with `--intermediate-forward`, still excluding both frozen forward stop schedules. The two follow-up arms kept the same simulator and evaluated 24 saves, with five passing all gates through lateral. No frozen cases generated training labels.

Use the retained fit manifest (`artifacts/g1-training/m6-unified-distillation-v1/lateral-dagger-retained/training.json`), SHA-256 `a75e1e5556e8e67424f291b1e9d1fc4b51dee192fd2babfcad05b33f03caa030`, and the native gate report (`artifacts/g1-training/m6-unified-distillation-v1/lateral-dagger-scores.json`), SHA-256 `020f3a488ba121809b92d597c9d22a0ca744c50332a75fbdbd98a9e78e7dafce`. The lateral-qualified `model_5400` ONNX SHA-256 is `1d80e0ebe8b99fb537046f8277be1ee0db8a870e4e2f71f2d7f024853d1a952f`, and supervised checkpoint SHA-256 is `43f1f16fae55383891666775f3521539fb0c3d68d1e419c6a551ca3ce948d0cc`. Checkpoint/ONNX action error is at most `3.10e-6` on the sampled observations. No GPU job was run.

### M6 turn feedback on CPU

Hypothesis: the positive-turn gate is limited by yaw-rate variation, not the ability to stop. Fit one internal feedback coefficient using 12 independently seeded, off-grid 20 s turns (seed `368421`, balanced signs, two-second settling limit). Among candidates with 12/12 development passes and exact zero-yaw action retention, the accepted `k = 1.9` from `lateral-dagger-retained/model_5400` had the lowest worst positive-yaw RMSE, 0.15335 rad/s. Only then run the unchanged isolated gates and open the frozen cross-mode bank for that exact hashed export. Nothing is fitted on the frozen episodes.

To reproduce the CPU fit, run `uv run --locked --extra policy --with onnx==1.23.2 python experiments/g1_m6_turn_feedback.py OUTPUT --actor PARENT_ONNX PARENT_SHA256`. For the paired weights-only checkpoint and action comparison, run `remote/package_g1_turn_feedback.py --actor ONNX SHA256 --parent PARENT_ONNX PARENT_SHA256 --checkpoint CHECKPOINT --report REPORT` in the same isolated CPU environment as the distillation fit. The packaging check reproduces the ONNX bytes and compares the checkpoint on 500 native observations across all five modes (max action error `1.43e-6`, zero-yaw difference `0`). This is not a PPO-resume checkpoint. See the [acceptance manifest](../experiments/g1_m6_acceptance.json) for source and artifact checksums and the [final native scores](commands.md#unified-policy-passes-the-frozen-m6-gate). No GPU or paid compute was used for this final fit or acceptance.

## M7 robustness on CPU

The [paired sweep](robustness.md) verifies the accepted M6 ONNX and nominal reference, then measures seven perturbed conditions against a fresh nominal bank. No policy was retrained and no Pod was started. Use the reverse/lateral failures under mass, gain and calibration variation to motivate a separate future training proposal, not to retune against this holdout.

## Artifacts and observability

The public [playback release](local-inference.md#release-contents) ships only the accepted ONNX and the files needed to replay it. The training archive, optimizer checkpoints and logs stay local.

- The [M8 offline playback bundle](local-inference.md) transports verified inference files only; it is not a trainer-resume artifact. No Pod, account or network access is needed after installing the locked CPU environment and obtaining the bundle. Preserve upstream notices; keep the archive out of Git.
- The [official actor check, upstream reference and native playback](official-baseline.md) ran on CPU without a Pod. The reference bundle includes resolved configs and explicit evaluation overrides. The two-second parity check and longer exploratory playback are not a trained reproduction. GPU runs still need separate approval.
- Only consider 2048 and 4096 after lower counts pass and a budget is approved. Hold rollout lengths, scene, solver and logging fixed; don't infer throughput from upstream benchmark charts.
- Record resolved `params/env.yaml` and `params/agent.yaml`, run/parent IDs, seed, repo/framework commits, model and asset hashes, image and GPU details, lock, simulator settings, flags, duration and versioned metrics. Use TensorBoard for decomposed rewards, episode stats, losses, throughput and eval numbers; GPU sampling with `nvidia-smi` or equivalent. Keep W&B optional.
- Preserve the exact `.pt` for resuming, `policy.onnx` and any external data for CPU inference, plus scene MJCF/meshes and a manifest. Unitree's velocity runner writes the same ONNX name on saves; copy it alongside the corresponding checkpoint under an immutable ID rather than assuming a later export matches an old `.pt`. Start with MJLab's `Scene.write` export mechanism; check that the exported model includes resolved simulator/actuator settings and serialize any remaining overrides explicitly.
- Transfer an artifact bundle over SSH with `rsync` or via persistent object storage, verify SHA-256 checksums locally, then run schema, native-physics and parity tests before playback. The manifest needs phase clock, bounds, gravity and frame conventions, normalization, actions and command definitions in addition to hashes. Never load an untrusted PyTorch checkpoint (the upstream Python loader is not a sandbox). No credentials or binary run outputs in Git.
