# Milestone 5: Zero-command standing

**Hypothesis.** The accepted M4 actor already stands and handles small pushes without a separate policy or further training. Its archived training configuration assigns 5% of command resamples to standing environments. Use the bundled Unitree actor as a reference, not as a relative scoring threshold. Both actors must be tested before changing training.

## Frozen CPU protocol: `m5-standing-v1`

Use the checksummed [resolved flat scene and reset](official-baseline.md#native-mujoco-playback) after the official forward parity check. No raw preview, automatic resets, randomization, or changes to the model, actuator settings, solver or clocks. Hold `(forward, lateral, yaw rate) = (0, 0, 0)` for each trial. The actor phase inputs are `(0, 0)` as in Unitree's pinned `src/tasks/velocity/mdp/observations.py` when the command norm is below `0.1`.

| Trials per actor | Duration | Perturbation | Pass rule |
| --- | ---: | --- | --- |
| 1 nominal | 60 s | None | Complete upright and quiet over the final 2 s. |
| 4 reset tilts | 20 s each | One pelvis rotation of −3° or +3° about world X or world Y at reset; translation, joint coordinates and all velocities unchanged. | All four complete upright and quiet over the final 2 s. |
| 20 pushes | 20 s each | 30 N for 0.10 s starting at 5.00 s; headings 0°, 18°, …, 342° counterclockwise from world +X. Force is applied at the pelvis link CoM, not the whole-robot CoM, for exactly 20 physics steps with zero applied torque. | At least 18/20 complete upright, are quiet before and at the end of the trial, and recover within 2 s of release. |

- Stop a trial at the first 5 ms sample with pelvis height below 0.50 m or tilt at least 70°. A clock reset, numerical warning, or non-finite state invalidates the evaluation rather than counting as a completed trial. Report peak tilt, minimum height and peak displacement in world XY from the nominal reset, separately from the gate.
- Quiet means planar pelvis speed strictly below 0.10 m/s and absolute angular velocity about world Z strictly below 0.15 rad/s at every 20 ms sample in the window. Rotate the free-joint angular velocity from pelvis to world. Use `(duration − 2 s, duration]` for the final window and `(3 s, 5 s]` before the push. Recovery means 100 consecutive quiet samples, with the first **after** release and no later than 2.00 s after release; the 5.10 s release sample itself is excluded. Log pre-push status separately so an already-moving trial cannot count as a recovery pass.
- The gate requires all three rows. Without a candidate, the CLI exit code reflects the Unitree result; with a candidate, it reflects the candidate result. The JSON includes both when present. An exit code of 1 with a report is a failed gate, not necessarily a fall.

```sh
run=artifacts/g1-training/g1-curriculum-u2v56qi7vqtj6n/adaptive-resume-6205
uv run --locked --extra policy humanoid policy-stand-eval \
  --candidate "$run/transfer/policy.onnx" \
  --candidate-sha256 fefb76dbcf341a98bd3445e2ae9397f1a83e8d93e8ed0ed5d3d45a1873149ad7
```

## CPU baseline: November 27, 2026

| Actor | Upright trials | Nominal final peak speed (m/s) | Reset tilt passes | Initial push recoveries | Push passes | M5 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Unitree reference | 25/25 | 0.00008 | 4/4 | 20/20 | 20/20 | Pass |
| M4 `model_6250.pt` (6,256 updates) | 25/25 | 0.10167 | 0/4 | 9/20 | 0/20 | Fail |

The trained actor was quiet before every push and stayed upright throughout, but exceeded the planar speed threshold in every final window. After pushes, its final-window speed peaks were 0.128–0.160 m/s; yaw stayed below its limit. Nine pushes met the initial recovery timing rule, but that quiet period did not last to the end. Keep the M4 checkpoint as the walking baseline, not as an accepted standing controller. M4 still passes: its CLI report was unchanged byte-for-byte.

Two native M5 runs on macOS ARM64 with MuJoCo 3.5.0 and ONNX Runtime 1.32.0 produced identical reports (SHA-256 `3247d68cfbf171baa40608d2b3dbb56fbc24e9cf44d697807ebd6ff7ec08ee87`). The inputs are the published [M4 checkpoint and export](runpod.md#m4-continuation-with-the-restored-rate) and the pinned Unitree ONNX. [Scored JSON](../artifacts/g1-training/m5-standing-v1/standing.json) · [20 s matched backward-push replay](../artifacts/g1-training/m5-standing-v1/m5-standing-push-180.mp4) · [Replay manifest](../artifacts/g1-training/m5-standing-v1/m5-standing-push-180.json)

The replay uses the same zero command and 180° push as the scored trial. The render command from the repository root is `uv run --offline --locked --extra policy --with imageio-ffmpeg==0.8.1 --with pillow==12.3.0 python artifacts/g1-training/m5-standing-v1/render_standing.py`. It verifies both replays against the scored JSON before encoding.

**Limits.** These are deterministic trials in one nominal scene. Push headings span the circle but share the same force, onset and reset. This is not a fall-rate estimate or a substitute for moving-to-stop tests and held-out V1 robustness evaluation.

### Upstream CPU diagnosis

The same 60 s nominal trial in the pinned upstream CPU task isolated training behavior from native playback. The checksummed M4 Torch checkpoint and its ONNX were fed the same pre-step observations, with the Torch actor controlling the trial. All 3,000 observations kept the zero command and masked phase. The maximum Torch/ONNX action difference was `7.15e-7`. Both actors completed the trial; the trained actor's final planar speed peak was 0.10161 m/s and Unitree's was 0.00008 m/s. The failure reproduces without the native wrapper or ONNX export controlling the trained rollout. This test did not reproduce the perturbation trials in Warp.

Run `PYTHONPATH=src:remote PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' uv run --offline --no-project --python 3.12 --with-requirements remote/requirements-reference-macos.txt python artifacts/g1-training/m5-standing-v1/diagnose_standing.py` from the repo root. [Diagnostic report](../artifacts/g1-training/m5-standing-v1/upstream-nominal.json), SHA-256 `865599fd5bd59ff1c05327bcc1fde91e81f58e96a4b7dcf5e3de5838539b5b20`. See the [bounded follow-up](runpod.md#m5-standing-exposure-pilot) before using a Pod.

## Paired standing-exposure results

On November 27, 2026, the [approved pilot](runpod.md#m5-pilot-run-november-27-2026) resumed the M4 checkpoint for 200 updates per arm. Only the zero-command sampling probability changed between arms. All 18 archived saves were scored on both frozen CPU gates. All 54 candidate walks and 450 candidate standing trials finished without a fall. The largest observed Torch/ONNX action difference on the export probes was `3.34e-6`.

| Arm | M5 standing passes / saves | M4 walking passes / saves | Best push score | Final push score |
| --- | ---: | ---: | ---: | ---: |
| 5% control | 0/9 | 0/9 | 7/20 | 0/20 |
| 20% exposure | 7/9 | 0/9 | 20/20 | 18/20 |

The first standing pass came from the 20% `model_6275.pt` after 26 additional updates (6,282 cumulative). It stood for 60 s, passed all four reset tilts and all 20 pushes, and met every M4 limit except +0.75 m/s forward RMSE: **0.1090 m/s vs. the 0.0792 m/s allowance**. Its three peak lateral drifts were 0.2692, 0.2758 and 0.2434 m, all within the M4 limits. The final exposure save still passed standing at 18/20 pushes, but missed both speed and drift at +0.75 m/s. Independent CLI runs reproduced the early exposure and both final reports byte-for-byte.

**Decision at this stage.** More standing exposure helped in this matched pilot, but neither arm yielded a single actor that preserves M4 walking and passes M5 standing. Preserve `model_6250.pt` as the M4 walking baseline and the 6,282-update exposure actor as a standing reference. The comparison covers one seed and parent and does not isolate which part of PPO continuation caused the walking regression; the 5% control also lost M4.

[5% score manifest](../artifacts/g1-training/m5-standing-v1/pilot-cpu-eval/standing-control/manifest.json) (SHA-256 `d0035896bb3b7d95913fc8a112d6745fc5ae8a3681bfeeb5afe8b292608cdb0a`) · [20% score manifest](../artifacts/g1-training/m5-standing-v1/pilot-cpu-eval/standing-exposure/manifest.json) (SHA-256 `85d093461d270d5491d75953cf7fb26819fb05e26414401bd977b4febc1656b9`). Each manifest pairs checkpoint and actor hashes with the two scored reports.

[Early save replay](../artifacts/g1-training/m5-standing-v1/pilot-previews/m5-paired-push-180-6282.mp4) · [Final save replay](../artifacts/g1-training/m5-standing-v1/pilot-previews/m5-paired-push-180-6456.mp4). Both clips compare the M4 parent and matched saves from the two arms for the same 20 s zero-command trial with the 180° push. The render command is `uv run --offline --locked --extra policy --with imageio-ffmpeg==0.8.1 --with pillow==12.3.0 python artifacts/g1-training/m5-standing-v1/render_pilot.py 6282` (replace `6282` with `6456` for the final saves). The [early](../artifacts/g1-training/m5-standing-v1/pilot-previews/m5-paired-push-180-6282.json) and [final](../artifacts/g1-training/m5-standing-v1/pilot-previews/m5-paired-push-180-6456.json) manifests record checkpoint, scene, report and clip checksums.

## CPU checkpoint interpolation

**Hypothesis.** An actor between the M4 walking checkpoint and its 26-update standing descendant may settle at zero command before its fast walking exceeds the M4 tracking allowance. Test exactly 25%, 50% and 75% of the descendant's change alongside the unmodified exports. Keep the scene, commands, clocks, actuators and M4/M5 thresholds fixed. Choose the smallest descendant fraction that passes both gates plus a guard: matched 10 s walks at +0.375 and +0.625 m/s with M4 margins, and at least 18/20 M5 pushes with headings shifted by 9° and no falls. These are same-scene checks, not transition or domain-robustness tests.

Both checksummed ONNX actors use `(obs − mean) / scale` followed by the same four-layer MLP. With `p` for the parent and `c` for the descendant, re-express the child's first weight as `W_c * (scale_p / scale_c)` column-wise and its first bias as `b_c + W_c @ ((mean_p − mean_c) / scale_c)`. Then interpolate the four affine layers' weights and biases in float64, cast back to float32, and retain the parent's normalizer. This creates one deterministic inference actor, not a command switch or a resumable checkpoint. A separate sum-based calculation reproduced every stored coefficient exactly. The transformed endpoints' largest action differences were 0 and `7.15e-7` over 3,009 synthetic and native observations against a `5e-5` tolerance.

| Descendant fraction | Mean at +0.75 (m/s) | RMSE at +0.75 (m/s), max 0.0792 | Nominal stand | Reset tilts | Push passes | M4 / M5 |
| ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| 0% (M4 parent) | 0.6792 | 0.0787 | Fail | 0/4 | 0/20 | Pass / Fail |
| 25% | 0.6721 | 0.0850 | Pass | 0/4 | 10/20 | Fail / Fail |
| 50% | 0.6650 | 0.0915 | Pass | 4/4 | 15/20 | Fail / Fail |
| 75% | 0.6543 | 0.1010 | Pass | 4/4 | 17/20 | Fail / Fail |
| 100% (standing descendant) | 0.6459 | 0.1090 | Pass | 4/4 | 20/20 | Fail / Pass |

**Result.** All actors stayed upright and met every other walking margin. No blend passed both gates, so the guard was not run; no further fractions were tested. The original exports and the 75% blend reproduced both frozen reports byte-for-byte. In the standing descendant, mean underspeed accounts for 91% of the squared fast-walk error, while the speed standard deviation is slightly **lower** than the M4 parent's (0.0323 vs. 0.0342 m/s). This motivates recovering average forward speed without losing standing rather than damping step-to-step speed variation. None of the blends replaced the M4 actor or served as a training parent. This result covers one parent–descendant pair and three fractions, not all possible actors.

[Scorer](../artifacts/g1-training/m5-actor-blend-v1/score_blend.py) · [Score manifest](../artifacts/g1-training/m5-actor-blend-v1/manifest.json) (SHA-256 `e932cf3bcd9e345ad6f6ee0250c5495a41b7d95066aae7a4f9882505ce259659`) · [Fast-walk error decomposition](../artifacts/g1-training/m5-actor-blend-v1/fast-walk-decomposition.json) · [20 s push replay](../artifacts/g1-training/m5-actor-blend-v1/blend-push-180.mp4) ([checksums and trial settings](../artifacts/g1-training/m5-actor-blend-v1/blend-push-180.json)). The clip compares the parent, 75% blend and descendant under the same zero command and 180° push; the blend ended quiet but did not recover by the deadline for that heading.

The scorer runs with `uv run --offline --locked --extra policy --with onnx==1.23.2 python artifacts/g1-training/m5-actor-blend-v1/score_blend.py` in a fresh run directory alongside the two archived sources. The decomposition and video use the same command with `--with imageio-ffmpeg==0.8.1 --with pillow==12.3.0` added and `replay_blend.py` in place of `score_blend.py`. Neither script launches training or modifies the reference bundle.

## Fast-forward pilot and M5 acceptance

On November 27, 2026, [both arms](runpod.md#m5-fast-forward-tracking-pilot) resumed the early 20% standing-exposure checkpoint for 75 updates. The treatment only increased the forward tracking penalty at fast commands. Training counters, Adam and normalizer advances, runtime configs and finite TensorBoard scalars matched their contracts. All 48 candidate walks and 400 candidate standing trials finished without falls; the largest Torch/ONNX action difference on the export probes was `2.98e-6`.

| Arm | M5 passes | M4 passes | Both gates and guard | First save mean / RMSE at +0.75 (m/s) | Final save RMSE / lateral drift at +0.75 (m/s / m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged tracking reward | 4/8 | 1/8 | 1/8 | 0.7137 / 0.0561 | 0.1623 / 0.2690 |
| Stronger fast tracking | 8/8 | 1/8 | 1/8 | 0.7358 / 0.0429 | 0.0604 / 0.7359 |

The starting actor averaged 0.6459 m/s at +0.75 m/s, with 0.1090 m/s RMSE. Both arms passed at their first save, after just **six additional updates** (6,288 cumulative). Each stood quietly for 60 s, passed all four reset tilts, all 20 primary pushes and all 20 shifted-heading pushes, and met the tracking and drift limits at the three frozen forward commands and both extra speeds (+0.375 and +0.625 m/s). Both frozen reports reproduced byte-for-byte for each actor through the public CLI. No later save passed walking: the final treatment passed the speed limits, but drifted beyond the lateral limit at all three speeds. The stronger reward was associated with more M5 passes in this one matched run, but it was not necessary for a joint pass and did not make that pass persist.

**Decision: M5 complete for the fixed flat-ground protocols.** Keep the first passing control save, `model_6280.pt` (6,288 cumulative updates; environment counter 150,912), as the M5 baseline. Both first saves passed; prefer the unchanged reward in the tie and retain the treatment as a measured alternative. Keep the earlier M4 checkpoint for historical comparisons. These resets, fixed commands and push trials do not establish walk-to-stop transitions, lateral/reverse commands, unseen dynamics or hardware performance. The next milestone should start with a CPU walk-to-stop test, not more training by default.

Use the accepted actor from the repo root:

```sh
policy=artifacts/g1-training/m5-fast-forward-v1/cpu-eval/fast-forward-control/policy-6288.onnx
sha=6cbffc0cb64ec68918966eb9c0c1494e6c45356f270e1ca2e9a0e9aec21e186b
uv run --locked --extra policy humanoid policy-eval --candidate "$policy" --candidate-sha256 "$sha"
uv run --locked --extra policy humanoid policy-stand-eval --candidate "$policy" --candidate-sha256 "$sha"
```

[Score manifest](../artifacts/g1-training/m5-fast-forward-v1/cpu-eval/manifest.json) (SHA-256 `53bd6e1d6bfa942edb12f7e4df8a4f7a7fa8ab93e5d2555be58c57fafee59d22`) · [CPU scorer](../artifacts/g1-training/m5-fast-forward-v1/score_job.py) · [Accepted checkpoint](../artifacts/g1-training/m5-fast-forward-v1/transfer/fast-forward-control/model_6280.pt) (SHA-256 `043e45d273986ad48f8fe19ecf67f91548f2f37f36692acfe7b13d2034318068`).

[First save replay](../artifacts/g1-training/m5-fast-forward-v1/previews/fast-forward-push-180-6288.mp4) · [Final save replay](../artifacts/g1-training/m5-fast-forward-v1/previews/fast-forward-push-180-6357.mp4). Each clip compares the starting actor with matched saves of both arms in the 20 s zero-command trial with a 180° push. The [first](../artifacts/g1-training/m5-fast-forward-v1/previews/fast-forward-push-180-6288.json) and [final](../artifacts/g1-training/m5-fast-forward-v1/previews/fast-forward-push-180-6357.json) sidecars record policy and checkpoint hashes, perturbation settings and duration.

The subsequent [M6 stop test](commands.md#cpu-result-november-27-2026) found that neither first save reliably settled after walking. The fixed-command M5 acceptance is unchanged.
