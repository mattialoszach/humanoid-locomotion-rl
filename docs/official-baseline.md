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

**Limits and next gate.** One command and nominal reset do not establish tracking quality, robustness, parity on contact trajectories, or equivalence to a Torch checkpoint. Next, assemble the native observations against the recorded states and compare actor outputs and short contact trajectories before enabling live policy viewing. GPU execution or paid provisioning still requires explicit approval.
