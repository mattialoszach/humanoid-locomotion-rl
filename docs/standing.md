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

**Decision.** More standing exposure helped in this matched pilot, but neither arm yielded a single actor that preserves M4 walking and passes M5 standing. **M5 remains open.** Keep `model_6250.pt` as the accepted walking checkpoint and preserve the 6,282-update exposure actor as a standing reference. The comparison covers one seed and parent and does not isolate which part of PPO continuation caused the walking regression; the 5% control also lost M4.

[5% score manifest](../artifacts/g1-training/m5-standing-v1/pilot-cpu-eval/standing-control/manifest.json) (SHA-256 `d0035896bb3b7d95913fc8a112d6745fc5ae8a3681bfeeb5afe8b292608cdb0a`) · [20% score manifest](../artifacts/g1-training/m5-standing-v1/pilot-cpu-eval/standing-exposure/manifest.json) (SHA-256 `85d093461d270d5491d75953cf7fb26819fb05e26414401bd977b4febc1656b9`). Each manifest pairs checkpoint and actor hashes with the two scored reports.

[Early save replay](../artifacts/g1-training/m5-standing-v1/pilot-previews/m5-paired-push-180-6282.mp4) · [Final save replay](../artifacts/g1-training/m5-standing-v1/pilot-previews/m5-paired-push-180-6456.mp4). Both clips compare the M4 parent and matched saves from the two arms for the same 20 s zero-command trial with the 180° push. The render command is `uv run --offline --locked --extra policy --with imageio-ffmpeg==0.8.1 --with pillow==12.3.0 python artifacts/g1-training/m5-standing-v1/render_pilot.py 6282` (replace `6282` with `6456` for the final saves). The [early](../artifacts/g1-training/m5-standing-v1/pilot-previews/m5-paired-push-180-6282.json) and [final](../artifacts/g1-training/m5-standing-v1/pilot-previews/m5-paired-push-180-6456.json) manifests record checkpoint, scene, report and clip checksums.
