# Official G1 baseline

## CPU actor contract

**Hypothesis.** The exact bundled 29-actuator velocity ONNX loads with CPU ONNX Runtime, matches the declared ordered I/O, and returns finite and repeatable actions that respond to a change in each input term. This is the first gate of Milestone 4, not a locomotion test.

**Provenance.** Unitree RL MJLab revision `1425b15f73bd4095f0df53709d7c389c3eb9e790`, `deploy/robots/g1/config/policy/velocity/v0/exported/policy.onnx`, SHA-256 `2a66ca6336eadb3c0b34b557763f3e06d01ff8fcf6260dd4cedbd69d6093fc28`. Retain the checkout's upstream license. No project checkpoint or vendor weights are checked into this repo.

**Protocol.** `humanoid policy-check` reads the pinned file once and verifies its checksum before creating a CPU-only session. It asserts float32 `obs[1,98]` and `actions[1,29]`, seven metadata terms in order, the `twist` command and all 29 ordered joint names. The two synthetic references are upright zero-command (`gravity = [0, 0, -1]`, zero phase) and upright forward (`command = [0.5, 0, 0]`, `phase = [0, 1]`). Other inputs are zero. Seven probes each replace a single term of the forward vector. Each input is evaluated twice within the same session; each single-term probe must change at least one action by more than `1e-5` relative to forward. No extra normalization or action scale is applied.

**Evidence (November 25, 2026).** On macOS ARM64, CPU ONNX Runtime 1.32.0 returned finite, exactly repeatable actions for all nine vectors. The maximum absolute action change by term was:

| Gyro | Gravity | Command | Phase | Joint position | Joint velocity | Previous action |
| --- | --- | --- | --- | --- | --- | --- |
| 0.157988 | 0.899491 | 1.074202 | 0.954461 | 0.888524 | 0.065566 | 0.305142 |

**Limits.** These synthetic vectors verify a callable actor, not observation assembly, actuator mapping in a compiled scene, normalization parity against Torch, or gait quality. Do not apply these outputs to the raw torque preview.

## Upstream flat-task reference

**Hypothesis.** The pinned bundled actor and pinned `Unitree-G1-Flat` task agree on ordering and actuation, and a single nominal run at +0.5 m/s forward yields 100 finite policy steps without a task reset. This establishes a comparison case for native MuJoCo, not a velocity-tracking benchmark.

From the repo root after fetching the policy as in the README, capture a new bundle on Apple Silicon:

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

**Exploratory duration.** The hypothesis is that the same local policy and nominal scene can sustain a longer forward walk without crossing the 70° tilt limit. Use `policy-run --viewer --seconds 10` with `mjpython`, or omit `--viewer` to get a separate `exploratory_rollout` report. The original two-second parity check still runs first; only the playback duration changes. The viewer pauses without resetting at the time or tilt limit so the final pose remains visible. **R** restores the saved reset state and preserves the requested duration.

On macOS ARM64, 10 and 20 seconds both finished at the requested duration. World-frame pelvis displacement was +4.92 m forward and +0.24 m lateral at 10 s, and +9.91 m forward and +1.36 m lateral at 20 s; peak tilt was 3.17° in both runs. The lateral drift is visible despite a zero lateral command. This is one fixed-command native walk, not evidence of longer-horizon parity, perturbation recovery, or accurate tracking across commands.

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
