# Official G1 baseline

## CPU actor contract

**Hypothesis.** The exact bundled 29-actuator velocity ONNX loads with CPU ONNX Runtime, matches the declared ordered I/O, and returns finite and repeatable actions that respond to a change in each input term. This is the first gate of Milestone 4, not a locomotion test.

**Provenance.** Unitree RL MJLab revision `1425b15f73bd4095f0df53709d7c389c3eb9e790`, `deploy/robots/g1/config/policy/velocity/v0/exported/policy.onnx`, SHA-256 `2a66ca6336eadb3c0b34b557763f3e06d01ff8fcf6260dd4cedbd69d6093fc28`. Retain the checkout's upstream license. No project checkpoint or vendor weights are checked into this repo.

After the [pinned model checkout](g1-model.md#raw-preview-setup), fetch and probe the official actor independently of the simulator:

```sh
git -C third_party/unitree_rl_mjlab sparse-checkout add \
  /deploy/robots/g1/config/policy/velocity/v0/exported/policy.onnx
uv run --locked --extra policy humanoid policy-check
```

**Protocol.** `humanoid policy-check` reads the pinned file once and verifies its checksum before creating a CPU-only session. It asserts float32 `obs[1,98]` and `actions[1,29]`, seven metadata terms in order, the `twist` command and all 29 ordered joint names. The two synthetic references are upright zero-command (`gravity = [0, 0, -1]`, zero phase) and upright forward (`command = [0.5, 0, 0]`, `phase = [0, 1]`). Other inputs are zero. Seven probes each replace a single term of the forward vector. Each input is evaluated twice within the same session; each single-term probe must change at least one action by more than `1e-5` relative to forward. No extra normalization or action scale is applied.

**Evidence (November 25, 2026).** On macOS ARM64, CPU ONNX Runtime 1.32.0 returned finite, exactly repeatable actions for all nine vectors. The maximum absolute action change by term was:

| Gyro | Gravity | Command | Phase | Joint position | Joint velocity | Previous action |
| --- | --- | --- | --- | --- | --- | --- |
| 0.157988 | 0.899491 | 1.074202 | 0.954461 | 0.888524 | 0.065566 | 0.305142 |

**Limits.** These synthetic vectors verify a callable actor, not observation assembly, actuator mapping in a compiled scene, normalization parity against Torch, or gait quality. Do not apply these outputs to the raw torque preview.

## Upstream flat-task reference

**Hypothesis.** The pinned bundled actor and pinned `Unitree-G1-Flat` task agree on ordering and actuation, and a single nominal run at +0.5 m/s forward yields 100 finite policy steps without a task reset. This establishes a comparison case for native MuJoCo, not a velocity-tracking benchmark.

From the repo root after [fetching the official policy](#cpu-actor-contract), capture a new bundle on Apple Silicon:

```sh
git -C third_party/unitree_rl_mjlab sparse-checkout add '/src/**' '!/src/assets/motions/**'
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  uv run --no-project --python 3.12 --with-requirements remote/requirements-reference-macos.txt \
  python remote/reference_g1.py --output artifacts/g1-reference/nominal-v1
```

This uses a separate CPU MJLab/Warp environment, not the local `uv.lock` or the Linux CUDA lock. The reference requirements pin the core packages; `manifest.json` records the full resolved package versions and file hashes. Use a fresh output directory for each run.

**Protocol.** Start from the upstream training task, not its play preset. Use one world and seed 42. Disable startup foot-friction, CoM and encoder-bias randomization, actor noise, pushes and curriculum. Fix reset x/y/yaw to zero, leave the free pelvis and nominal joint reset untouched, and fix the body-frame twist to `[0.5, 0, 0]` with no heading control, standing overrides or command-driven initial velocity. The original resampling interval exceeds the two-second window. Retain nominal contacts, solver, reward/termination settings, gains, limits and the 0.005 s physics / 0.020 s policy clocks.

The bundle includes unmodified training env/agent configs, the reference env config, upstream license, compiled `scene.mjb`, and a `trace.jsonl` of pre-step observations, actor actions, resolved position targets, rewards, flags and post-step state. The manifest records reset state, action scales/offsets, phase period, observation slices and name-to-address mapping; the scene preserves the compiled nominal physics. Use the matching MuJoCo version for the binary scene. If a step terminates, capture stops and omits post-step state for that row because this upstream version resets automatically.

**Evidence (November 25, 2026).** Both runs on macOS ARM64 completed 100 policy steps (400 physics steps) without reset. Their trace and scene files matched byte-for-byte. The pelvis moved +0.8314 m in world X; post-step height ranged from 0.7723 to 0.7977 m. The recorded controls matched `q_default + scale * action` within `1e-6` rad. The local MuJoCo 3.5.0 runtime loaded the exported scene; applying the first recorded target for four native physics steps from the saved reset state gave max absolute `qpos` and `qvel` coordinate errors of `5.4e-8` and `1.2e-6` respectively (rounded up). This first-step check replays a target rather than rebuilding observations or invoking the actor in native MuJoCo.

Local bundle: `artifacts/g1-reference/nominal-v1/`. SHA-256: `scene.mjb` = `05f6f0845bc62d8564c20556d9791de3ded994ef2e68bde0cac70a08c82c7b5f`; `trace.jsonl` = `c7acdb3f7c4491c6c343ccd1dc67d789afb1300b6e0b72a5611a8bc8da2f3e4e`.

**Limits.** One command and nominal reset do not establish tracking quality, robustness, or equivalence to a Torch checkpoint.

## Native MuJoCo playback

**Hypothesis and gate.** Native MuJoCo should reproduce the upstream observations, actions, and position targets on all 100 recorded states within `1e-5` per component. Starting from the saved reset state, a fresh closed-loop run must stay within 0.01 m per pelvis position component and 0.03 rad per hinge across the trajectory, include foot contact, and stay below 70° tilt. These are tolerances for the one nominal playback case, not a general parity guarantee.

`uv run --locked --extra policy humanoid policy-run` validates the policy and reference bundle, rebuilds observations on matched states, then runs the actor live for 100 steps with four physics substeps each. It prints the measured errors and fails before opening a viewer if checks do not pass. The native observation uses the exported IMU gyro, gravity in the pelvis frame, the fixed twist, the episode clock for phase, ordered joint position error and velocity, and the previous raw action. The exported position servos apply PD once; native passes them the full-precision position targets.

**Evidence (November 25, 2026).** The largest matched-state observation, action, and target errors were `1.67e-6`, `2.27e-6`, and `8.95e-7` rad for targets. The live native run moved 0.8314 m forward in two seconds. Maximum pelvis position and hinge errors were `7.21e-6` m and `2.46e-5` rad, peak tilt was 3.17°, and foot contact was present at 99 sampled steps. A macOS `mjpython` smoke opened the actual viewer, started the actor using its Space handler, verified the two-second stop, and reset to the initial state via R.

**Exploratory duration.** The hypothesis is that the same local policy and nominal scene can sustain a longer forward walk without crossing the 70° tilt limit. Use `policy-run --viewer --seconds 10` with `mjpython`, or omit `--viewer` to get a separate `exploratory_rollout` report. The original two-second parity check still runs first; only the playback duration changes. The viewer pauses without resetting at the time or tilt limit so the final pose remains visible. **6** restores the saved reset state and preserves the requested duration.

On macOS ARM64, 10 and 20 seconds both finished at the requested duration. World-frame pelvis displacement was +4.92 m forward and +0.24 m lateral at 10 s, and +9.91 m forward and +1.36 m lateral at 20 s; peak tilt was 3.17° in both runs. The lateral drift is visible despite a zero lateral command. This is one fixed-command native walk, not evidence of longer-horizon parity, perturbation recovery, or accurate tracking across commands.

## Replay the benchmarks

With the [downloaded playback bundle](local-inference.md#prepare-the-bundle), run the original Unitree policy at the GIF's +0.75 m/s command on macOS:

```sh
uv run --offline --locked --extra policy mjpython -m humanoid_learning policy-run \
  --bundle "$bundle/reference" --policy "$bundle/unitree-reference.onnx" \
  --viewer --seconds 10 --forward-mps 0.75
```

The viewer opens paused after its two-second parity check. Press **Space** to run/pause and **6** to reset. To replay the historical M4 walking checkpoint, add `--candidate PATH --candidate-sha256 fefb76dbcf341a98bd3445e2ae9397f1a83e8d93e8ed0ed5d3d45a1873149ad7` using the local export at `artifacts/g1-training/g1-curriculum-u2v56qi7vqtj6n/adaptive-resume-6205/transfer/policy.onnx`.

For matched headless scoring, use `humanoid policy-eval`, `humanoid policy-stand-eval` or `humanoid policy-stop-eval` with the same `--bundle`, `--policy` and optional candidate arguments. See the [walking](#m4-forward-comparison), [standing](standing.md) and [stopping](commands.md) protocols.

## M4 forward comparison

**Hypothesis.** A fresh run of the unchanged upstream task can reproduce the supplied actor's nominal forward walking within fixed tolerances. Change only the actor between matched trials; do not tune the evaluation scene or drop failed cases.

**Protocol (`policy-eval`, schema 1).** First verify the pinned official actor and run its two-second parity gate. Then run one deterministic 10-second trial at each forward command: +0.25, +0.50 and +0.75 m/s, with zero lateral and yaw commands. Every trial uses the same free-pelvis reset, zero previous action, phase clock starting at zero, and nominal flat scene from the CPU reference bundle. No randomization, observation noise, command changes, or pushes. No automatic trial reset; stop at 70° from upright checked every 5 ms. A numerical error or unexpected simulation reset invalidates the evaluation rather than counting as a completed walk.

- **Forward error:** At each 50 Hz boundary with `2 s < t ≤ 10 s`, project the pelvis-origin linear velocity onto the current pelvis +X axis and compute RMSE against the forward command (400 samples on completion). Report partial sample counts and RMSE, or `null` if a trial falls before its first sample.
- **Sideways drift:** Report signed final world-Y pelvis displacement and peak absolute world-Y displacement from reset, sampled every 5 ms over the entire trial. The peak catches excursions even when the final displacement is small.
- **Pass:** Both actors must finish all three trials without a fall. At each speed, require candidate RMSE no more than official +0.05 m/s and peak drift no more than official +0.10 m. These one-sided engineering margins allow improvement. Compare against the official actor rerun on the same machine and bundle, not rounded table entries. The CLI emits JSON and exits 1 on a failed comparison.

**Evidence (November 26, 2026; macOS ARM64).** The pinned official actor had **0/3 falls** with 400 speed samples per trial. Results use MuJoCo 3.5.0 and CPU ONNX Runtime 1.32.0:

| Command (m/s) | Forward RMSE (m/s) | Final lateral displacement (m) | Peak lateral drift (m) |
| ---: | ---: | ---: | ---: |
| +0.25 | 0.0313 | +0.531 | 0.531 |
| +0.50 | 0.0337 | +0.238 | 0.240 |
| +0.75 | 0.0292 | +0.382 | 0.382 |

The official report is `artifacts/g1-reference/m4-official-forward-v1.json` (SHA-256 `e671fb4980da9c53ded5be57f50d1c7292355fff8afeaebb16da35d26d580790`); it records the reference manifest and actor checksums. An identical-actor control repeated all scores. The already-transferred four-update 512-world profiling export also loaded and ran, but fell in all three trials at about 1.38 s, before the scoring window. That negative control is `artifacts/g1-reference/m4-profile-smoke-v1.json` (SHA-256 `3ec05b80403d205cf1386beef8544b10336504c217d6ee50017e11f3dc2ff6fb`), not a reproduction run.

### First trained candidate: November 26, 2026

Run [`g1-512-seed42-CdRNg3`](runpod.md#m4-training-result-november-26-2026) finished all 3,000 updates. Its final ONNX passed the format and metadata checks. In the frozen comparison on macOS ARM64, both actors completed all three 10-second trials without a fall. The candidate met the drift allowance at each speed, but missed all three forward RMSE allowances:

| Command (m/s) | Official RMSE (m/s) | Candidate RMSE (m/s) | Candidate mean forward speed (m/s) | Candidate peak lateral drift (m) |
| ---: | ---: | ---: | ---: | ---: |
| +0.25 | 0.0313 | 0.2516 | −0.0016 | 0.044 |
| +0.50 | 0.0337 | 0.4990 | +0.0011 | 0.094 |
| +0.75 | 0.0292 | 0.7370 | +0.0133 | 0.146 |

Mean forward speeds are diagnostic, measured over the same post-warmup samples as RMSE. At +0.50 m/s, the candidate moved −0.002 m in world X versus +4.919 m for Unitree. A separate CPU re-export of the final checkpoint repeated these results to the displayed precision. The 501- and 1,501-update snapshots also stayed upright but averaged below 0.004 m/s forward at all three commands; a completed preview is not a completed walk.

The frozen comparison is `artifacts/g1-training/g1-512-seed42-CdRNg3/comparison.json` (SHA-256 `14110e1b511d8598c1c975e91533b49db770293eea65b46396d8ec6bf759422b`). The headless native rerun reproduced that report byte-for-byte. **M4 remains open.**

**Limits.** This compares nominal native forward behavior, not exact trajectories or parity with upstream beyond the first two seconds at +0.5 m/s. One seed and training duration do not explain why the actor barely moved or predict the result of a longer run. The test does not measure fall probability, zero-command standing, or push recovery. The rounded ONNX metadata is only a compatibility check; full-precision actuator settings come from the verified reference scene. M5 remains out of scope.

### Upstream checkpoint diagnosis

**Hypothesis.** If native inference introduced the stall, the deterministic Torch checkpoint should walk in the upstream task or produce different actions from the shipped export on the same observations. The bundled actor is the positive control.

**Protocol.** `remote/compare_g1_checkpoint.py` uses the isolated CPU environment and pinned checkout from the [reference recipe](#upstream-flat-task-reference). It loads verified, trusted checkpoint weights, checks the reference reset and task contract, then runs both actors at all three fixed speeds for 10 s. Command resampling is delayed past the trial; no scene, actuator, reward or reset parameters change relative to the nominal reference. For each checkpoint step, it runs the packaged ONNX on the very same pre-step observation but applies the Torch action. Speed uses the same `(2 s, 10 s]` window; returns sum the upstream task rewards over the entire trial. This is a diagnostic, not a replacement for the native M4 gate.

```sh
run=artifacts/g1-training/g1-512-seed42-CdRNg3
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  uv run --no-project --python 3.12 --with-requirements remote/requirements-reference-macos.txt \
  python remote/compare_g1_checkpoint.py \
  --checkpoint "$run/final/model_2999.pt" \
  --checkpoint-sha256 9ce00fde8624a5f1e7c1b44528fba6c47d674e50d1f08edfa4c1c1d6797330b2 \
  --policy "$run/final/policy.onnx" \
  --policy-sha256 505e01375bbdd301560d3dd760e35cea617ef06fe0176daeb8a0c3cfe3d94566 \
  --output "$run/upstream-checkpoint-repeat.json"
```

**Evidence (November 26, 2026; macOS ARM64).** Both actors completed all three trials with 400 speed samples each. The checkpoint and its export agreed within a maximum absolute action error of `7.16e-7` over 1,500 candidate observations. The Torch actor still stalled and its speed RMSE matched the native result within `0.0003 m/s` at every speed.

| Command (m/s) | Unitree / checkpoint mean forward speed (m/s) | Unitree / checkpoint 10 s return |
| ---: | ---: | ---: |
| +0.25 | +0.266 / −0.002 | 32.31 / 28.98 |
| +0.50 | +0.514 / +0.001 | 31.44 / 25.31 |
| +0.75 | +0.759 / +0.013 | 30.78 / 22.88 |

At +0.50 m/s, the checkpoint moved −0.002 m in world X; Unitree moved +4.919 m. Unitree earned more from linear tracking (`9.50` vs `3.51`) and the gait term (`4.75` vs `3.05`), outweighing the stationary controller's smaller motion penalties. The reward already favors this known walk in the nominal task; the evidence does not justify changing rewards, gains or the evaluator first.

The report with per-term returns, runtime versions and input hashes is `artifacts/g1-training/g1-512-seed42-CdRNg3/upstream-checkpoint-v1.json` (SHA-256 `b9dd64220ff4d3247ecfcc53717ca0a2e6ced1c06e938c7bbefc2171a7952813`).

**Limits.** This identifies a learned behavior on the frozen nominal task rather than a native-only or export-only failure. It does not identify why PPO settled there. Nominal undiscounted returns are not the randomized training objective, and neither the paired action check nor these trials test CUDA dynamics. See the [training evidence and next decision](runpod.md#m4-continuation-proposal).

### CPU sweep across the command-range expansion

**Hypothesis.** The wider training commands may coincide with weaker tracking on the fixed M4 forward trials. Nearby saves test where tracking dropped and whether it recovered by the end of the run. Upstream Torch playback checks whether an export or native simulation difference explains that drop.

**Protocol.** Verified and transferred the continuation checkpoints from the original RunPod run directory. Evaluated every 100-update save from 4,502 to 5,902 and the final 6,000-update save on macOS ARM64. The saved shared step counter divided by 24 gives the cumulative update count. The pinned task applies the wider ranges on the first reset after the counter exceeds 120,000. Forward bounds change from [−0.5, +1.0] to [−1.0, +2.0] m/s and lateral bounds from [−0.5, +0.5] to [−1.0, +1.0] m/s. The first save above the threshold, at 5,002 updates, is only 48 policy steps past it.

Each verified ONNX ran through the [frozen native M4 protocol](#m4-forward-comparison), including Unitree's parity check and same-scene reference trials. Twelve additional ONNX graphs were exported locally from the CPU-loaded checkpoint actors with their learned observation normalization. Four existing export scores reproduced exactly. The largest difference between Torch and ONNX across the synthetic action probes for all 16 exports was `4.30e-6`.

**Evidence (November 26, 2026).** All 48 candidate trials finished with 400 scoring samples and zero falls. Every checkpoint exceeded the forward RMSE allowance at all three speeds. Drift misses count the speeds where peak lateral drift exceeded Unitree's value plus 0.10 m.

| PPO updates | Shared step counter | +0.25 m/s RMSE | +0.50 m/s RMSE | +0.75 m/s RMSE | Drift misses |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,502 | 108,048 | 0.1803 | 0.3676 | 0.5637 | 2/3 |
| 4,602 | 110,448 | 0.1500 | 0.3183 | 0.4999 | 3/3 |
| 4,702 | 112,848 | 0.1375 | 0.3073 | 0.4937 | 3/3 |
| 4,802 | 115,248 | 0.1094 | 0.2639 | 0.4389 | 3/3 |
| 4,902 | 117,648 | 0.1323 | 0.2695 | 0.4366 | 0/3 |
| 5,002 | 120,048 | 0.1477 | 0.2747 | 0.4153 | 0/3 |
| 5,102 | 122,448 | 0.2387 | 0.4249 | 0.6224 | 0/3 |
| 5,202 | 124,848 | 0.2309 | 0.4300 | 0.6316 | 2/3 |
| 5,302 | 127,248 | 0.2302 | 0.4316 | 0.6330 | 2/3 |
| 5,402 | 129,648 | 0.2017 | 0.3960 | 0.5988 | 3/3 |
| 5,502 | 132,048 | 0.1786 | 0.3651 | 0.5622 | 1/3 |
| 5,602 | 134,448 | 0.2268 | 0.4284 | 0.6354 | 0/3 |
| 5,702 | 136,848 | 0.2276 | 0.4293 | 0.6380 | 0/3 |
| 5,802 | 139,248 | 0.1534 | 0.3422 | 0.5416 | 0/3 |
| 5,902 | 141,648 | 0.1342 | 0.3338 | 0.5487 | 0/3 |
| 6,000 | 144,000 | 0.2032 | 0.3921 | 0.5886 | 1/3 |
| M4 allowance | | 0.0813 | 0.0837 | 0.0792 | 0/3 |

The 4,802-update save had the lowest RMSE at +0.25 and +0.50 m/s, with excessive lateral drift at all speeds. The 4,902- and 5,002-update saves met all drift allowances. From 5,002 to 5,102 updates, +0.50 m/s RMSE rose by 0.1502 m/s. Every save from 5,102 through 6,000 had higher RMSE at all three speeds than the 4,902-update save, including the partial recovery at 5,902.

Upstream MJLab CPU playback of the 4,902-, 5,002- and 5,102-update Torch actors reproduced the native RMSEs within `0.00011 m/s`. The exports agreed with their Torch actors within `7.16e-7` in maximum absolute action error across 4,500 matched observations. At the +0.50 m/s command, upstream mean forward speed was 0.232, 0.227 and 0.076 m/s respectively.

**Limits.** This is one seed and three nominal forward commands. The checkpoint counter locates the threshold, while actual wide-range exposure begins on resets and resamples. Tracking before and after the threshold can also vary with the training trajectory. The sweep leaves the effect of the wider command distribution on randomized training and performance on wider commands unresolved. See the [decision on further training](runpod.md#m4-training-decision-after-the-cpu-sweep).

The local reports, source hashes and reproduction script are under `artifacts/g1-training/g1-512-seed42-resume-CdRNg3/command-range-v1/`. The `manifest.json` records the checkpoint counters, checkpoint and ONNX hashes, native report hashes and package versions. Its SHA-256 is `01b316636ab45114dc9120136a0dff758ff6217b729a2e3d2c699e0ae78acd3e`. Each `upstream-*.json` records the input hashes and matched-action results.

### Paired test of expansion timing

**Hypothesis.** Holding the first-stage command ranges for 300 more updates from the 4,902-update checkpoint improves nominal tracking relative to a matched run that widens on the original schedule.

**Protocol.** Both seed-42 arms resumed the same actor, critic, optimizer, normalizers and shared counter on one RTX PRO 4500 with 512 worlds. At startup both used the first-stage forward and lateral bounds. The control widened after counter 120,000 and the delayed arm held those bounds through the final counter of 124,848. The upstream runner numbered the first update from the parent's saved iteration. The table pairs saves by cumulative updates and counter. Final ONNX graphs came from the trainer. Earlier actors were re-exported on CPU and scored with the same native gate. Across all eight graphs, the maximum synthetic Torch/ONNX action probe error was `3.82e-6`. See the [RunPod validation and artifacts](runpod.md#m4-paired-curriculum-result).

**Evidence (November 26, 2026).** All 24 candidate trials finished without falls. The forward RMSE columns below are in m/s, in command order +0.25, +0.50, +0.75 m/s. The M4 allowances were 0.0813, 0.0837 and 0.0792 m/s.

| PPO updates | Counter | Control RMSE | Delayed RMSE | Drift misses (control / delayed) |
| ---: | ---: | --- | --- | --- |
| 4,903 | 117,672 | 0.0553 / 0.1658 / 0.3154 | 0.0558 / 0.1701 / 0.3189 | 1 / 2 |
| 5,003 | 120,072 | 0.0941 / 0.2232 / 0.3872 | 0.1376 / 0.2747 / 0.4312 | 2 / 1 |
| 5,103 | 122,472 | 0.2208 / 0.4137 / 0.6157 | 0.0601 / 0.1665 / 0.2977 | 3 / 2 |
| 5,202 | 124,848 | 0.2384 / 0.4396 / 0.6471 | 0.1016 / 0.2072 / 0.3397 | 2 / 2 |

The control led on forward RMSE at the first save past the threshold. The delayed arm led at both later saves and ended with lower RMSE than the parent at all three speeds. At +0.50 m/s it improved from the parent's 0.2695 m/s to 0.2072 m/s, compared with 0.4396 m/s for the control. The delayed final save still missed all three forward allowances. Its drift was 0.3742 m at +0.50 m/s and 0.6854 m at +0.75 m/s, against allowances of 0.3399 and 0.4818 m. Every scored save missed the overall gate.

**Limits.** The result favors the delayed schedule within this short matched test. The two first saves already differed slightly in RMSE, even before expansion, and the delayed arm's drift varied across saves. This is one parent, one seed and three nominal forward commands. M4 remains open.

### Delayed curriculum extension

**Hypothesis.** Another 300 PPO updates in the first-stage command ranges improve nominal forward tracking and reduce sideways drift. The [extension](runpod.md#m4-delayed-extension) resumed the 5,202-update delayed checkpoint and held the narrow ranges through the final counter. The final ONNX came from the upstream trainer. Earlier saves were re-exported on CPU. The largest synthetic Torch/ONNX action difference was `3.82e-6`. All 12 candidate walks finished without a fall.

| PPO updates | Shared counter | Forward RMSE at +0.25 / +0.50 / +0.75 (m/s) | Peak drift at +0.25 / +0.50 / +0.75 (m) | Trials passed |
| ---: | ---: | --- | --- | ---: |
| 5,202 (parent) | 124,848 | 0.1016 / 0.2072 / 0.3397 | 0.2588 / 0.3742 / 0.6854 | 0/3 |
| 5,204 | 124,896 | 0.0836 / 0.1786 / 0.2934 | 0.3203 / 0.2722 / 0.2551 | 0/3 |
| 5,304 | 127,296 | 0.0739 / 0.1616 / 0.2806 | 0.4532 / 0.5337 / 0.7236 | 1/3 |
| 5,404 | 129,696 | 0.1186 / 0.1724 / 0.2678 | 0.1586 / 0.6531 / 1.1668 | 0/3 |
| 5,502 | 132,048 | 0.0926 / 0.1485 / 0.2478 | 1.0055 / 1.6077 / 2.0544 | 0/3 |
| M4 allowance | | 0.0813 / 0.0837 / 0.0792 | 0.6307 / 0.3399 / 0.4818 | 3/3 required |

The 5,204-update save met all three drift limits. The 5,304-update save passed the +0.25 m/s trial. The final save tracked forward speed better than the parent at all three commands and exceeded every drift limit. **M4 remains open.**

The +0.75 m/s replay of the final save ended at −43.8° pelvis yaw and −2.054 m world-Y displacement. Integrating the pelvis-frame velocity components after projecting them onto world Y over the 10 s trial attributes −1.931 m of that displacement to forward motion along the turned pelvis axis. This measures how the drift accumulated for one seed in a nominal scene. It leaves the training cause unresolved.

### Forward-focused training result

The approved [forward-focused run](runpod.md#m4-forward-focused-run) resumed the 5,204-update policy and sampled +0.20 to +0.80 m/s forward with zero lateral and yaw-rate commands. Each saved actor was exported from its checksummed checkpoint and evaluated on the same native M4 scene. All 39 candidate walks finished without falls. The largest difference in the Torch/ONNX probe actions was `4.06e-6`. The archive's final trainer export reproduced its local export's scores.

| PPO updates | Shared counter | Forward RMSE at +0.25 / +0.50 / +0.75 (m/s) | Peak drift at +0.25 / +0.50 / +0.75 (m) | Trials passed |
| ---: | ---: | --- | --- | ---: |
| 5,205 | 124,920 | 0.0790 / 0.0821 / 0.1377 | 1.5247 / 2.3120 / 3.8513 | 0/3 |
| 5,305 | 127,320 | 0.0258 / 0.0963 / 0.1783 | 0.6098 / 1.2967 / 1.6560 | 1/3 |
| 5,405 | 129,720 | 0.0267 / 0.0941 / 0.1837 | 0.4781 / 0.1551 / 0.5920 | 1/3 |
| 5,505 | 132,120 | 0.0230 / 0.0934 / 0.1815 | 0.2647 / 0.3957 / 0.3398 | 1/3 |
| 5,605 | 134,520 | 0.0367 / 0.0866 / 0.1426 | 0.7830 / 1.2003 / 0.7894 | 0/3 |
| 5,705 | 136,920 | 0.0455 / 0.0847 / 0.1316 | 0.5811 / 0.2955 / 0.2571 | 1/3 |
| 5,805 | 139,320 | 0.0401 / 0.0764 / 0.1072 | 0.5002 / 0.7734 / 0.6516 | 1/3 |
| 5,905 | 141,720 | 0.0550 / 0.0967 / 0.1434 | 0.7927 / 1.2106 / 1.1936 | 0/3 |
| 6,005 | 144,120 | 0.0478 / 0.0975 / 0.1506 | 0.5940 / 1.0086 / 1.3303 | 1/3 |
| 6,105 | 146,520 | 0.0461 / 0.0492 / 0.0700 | 0.2008 / 0.6292 / 1.6169 | 1/3 |
| 6,205 | 148,920 | 0.0217 / 0.0552 / 0.0909 | 0.2040 / 0.1962 / 0.2087 | 2/3 |
| 6,305 | 151,320 | 0.0708 / 0.1042 / 0.1436 | 0.2325 / 0.2706 / 0.3860 | 1/3 |
| 6,404 | 153,696 | 0.0400 / 0.0874 / 0.1348 | 0.2236 / 0.2159 / 0.4010 | 1/3 |
| M4 allowance | | 0.0813 / 0.0837 / 0.0792 | 0.6307 / 0.3399 / 0.4818 | 3/3 required |

The best save was at 6,205 updates. It met all three drift limits and missed only the +0.75 m/s forward RMSE allowance by 0.0116 m/s. The identical CPU rerun reproduced all scores. Mean forward speed in that trial was 0.6644 m/s after warmup, with 0.2087 m peak sideways drift. The 6,105-update save had met all three forward error limits, with drift misses at the two faster speeds. The speed and drift results apply to this seed and these nominal commands.

### Adaptive-resume M4 result

**M4 passed on November 27, 2026.** Training resumed from the 6,205-update checkpoint at `1e-5` and reached the first passing save after 51 additional updates. The first two saves, at 6,206 and 6,231 cumulative updates, passed two and one trials respectively. At 6,256 updates, both actors completed all three 10-second walks without a fall. The candidate met every forward-error and peak-drift allowance on two runs of the frozen gate. [Training run](runpod.md#m4-continuation-with-the-restored-rate)

| Forward command (m/s) | Candidate RMSE (m/s) | RMSE limit (m/s) | Candidate peak drift (m) | Drift limit (m) |
| ---: | ---: | ---: | ---: | ---: |
| +0.25 | 0.01840 | 0.08135 | 0.33357 | 0.63072 |
| +0.50 | 0.05168 | 0.08368 | 0.25307 | 0.33994 |
| +0.75 | 0.07866 | 0.07923 | 0.46151 | 0.48183 |

At +0.75 m/s, RMSE improved by 0.0122 m/s from the parent and cleared the limit by 0.00057 m/s. This pass covers one seed, three fixed forward commands and the nominal flat scene. Mixed commands, standing, pushes and robustness remain separate evaluations.

The accepted save is `model_6250.pt` at counter 150,144. Its export differed from the checkpoint actor by at most `1.55e-6` on the action probes. Full comparison report (`artifacts/g1-training/g1-curriculum-u2v56qi7vqtj6n/adaptive-resume-6205/cpu-eval/native-6256.json`) · Matched +0.75 m/s replay (`artifacts/g1-training/g1-curriculum-u2v56qi7vqtj6n/adaptive-resume-6205/previews/m4-adaptive-6256-75.mp4`)

#### Learning-progress replay

The README GIF shows nine training snapshots and the original Unitree policy. Each gets the same +0.75 m/s forward command for up to 10 seconds in the nominal flat scene. The first two panels freeze at the 70° tilt cutoff, before the speed scoring window begins. The camera follows each robot. Forward distance is world X displacement from reset, and forward RMSE measures speed error along the pelvis axis over the scored window. [Walking test protocol](#m4-forward-comparison)

| Stage | Checkpoint | Trial duration (s) | Forward distance (m) | Forward RMSE (m/s) |
| --- | --- | ---: | ---: | ---: |
| 1 update | `model_0.pt` | 1.35 | 0.762 | n/a |
| 201 updates | `model_200.pt` | 0.51 | 0.019 | n/a |
| 501 updates | `model_500.pt` | 10.00 | 0.007 | 0.7568 |
| 1,501 updates | `model_1500.pt` | 10.00 | 0.022 | 0.7477 |
| 3,000 updates | `model_2999.pt` | 10.00 | 0.116 | 0.7370 |
| 4,902 updates | `model_4900.pt` | 10.00 | 2.917 | 0.4366 |
| 5,505 updates | `model_5500.pt` | 10.00 | 5.367 | 0.1815 |
| 6,205 updates | `model_6200.pt` | 10.00 | 6.197 | 0.0909 |
| 6,256 updates, final trained policy | `model_6250.pt` | 10.00 | 6.292 | 0.0787 |
| Original Unitree | Bundled `policy.onnx` | 10.00 | 7.228 | 0.0292 |

The first four snapshots use local ONNX exports from the initial training run. Their checkpoint hashes come from the export records.

The README GIF has SHA-256 `fe3b05b1186fa3366b9bd4db3ac167918ba03ecfab5e53d6f2cb5d91e9a36d1d`. The local render manifest records the actor, checkpoint, scene, report and clip checksums. The scene uses G1 assets from the pinned Unitree checkout. [README GIF](media/g1-learning-progress.gif) · Render manifest (`artifacts/g1-training/m4-learning-gif/manifest.json`) · Original Unitree GIF (`artifacts/g1-training/m4-learning-gif/g1-original-unitree.gif`) · [Unitree asset license](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/1425b15f73bd4095f0df53709d7c389c3eb9e790/LICENCE)
