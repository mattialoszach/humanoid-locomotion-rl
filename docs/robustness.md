# M7: Flat-ground robustness

**Hypothesis.** The accepted M6 actor retains nominal tracking and quiet stopping on new seeds and recovers from at least 18 of 20 held-out standing pushes. Small changes to the reset state, friction, mass, actuator gains and sensor calibration can erode that margin. Keep the actor frozen; measure the loss rather than tuning against these trials.

## Frozen protocol

`m7-paired-flat-v1` uses the exact [accepted M6 ONNX and reference manifest](../experiments/g1_m6_acceptance.json). Unitree runs only the nominal two-second parity check. Each of eight conditions runs the same 100 new 20-second episodes (20 per stand, forward, reverse, lateral and turn), with the same heading, command sign, and switch tick within each pair. The M6 scoring windows, command magnitudes and tracking/quiet thresholds are unchanged. The 70° tilt or 0.50 m pelvis-height fall rule is unchanged; non-foot ground contacts are logged separately. Falls remain in the denominator, and RMSE is pooled over whatever samples were actually observed.

| Condition | Change from matched nominal |
| --- | --- |
| Nominal | New heading and command dwell schedule (seed `762026`); pinned flat physics and reset. |
| Push | 30 N world-horizontal pelvis CoM force from 5.00 to 5.10 s at a seeded heading. Standing also requires a quiet two seconds before the push and recovery within two seconds of release. |
| State | Uniform local reset roll and pitch offsets within ±3° per axis, plus uniform world XY velocity offsets within ±0.10 m/s per axis. |
| Friction | Scale the 14 named foot colliders' sliding coefficient by 0.70 or 1.30 (nominal 0.60 → 0.42 or 0.78). Foot priority selects this coefficient against terrain; torsional/rolling friction are unchanged. |
| Mass | Scale all robot link masses and diagonal inertias together by 0.90 or 1.10; terrain and centers of mass unchanged. |
| Actuator | Scale resolved position-servo stiffness and damping together by 0.90 or 1.10; keep effort limits, action scale, gear, home and timing. |
| Sensor | Episode-constant uniform per-channel biases: gyro ±0.05 rad/s, joint position ±0.01 rad, joint velocity ±0.10 rad/s. No perturbation to gravity, twist, phase or previous action. |
| Combined | All six variations on the same trial, with the same perturbation seed/scale selection as each isolated condition. Not a full factorial sweep. |

Per-episode perturbation seeds come from `762027`. No noise is applied to nominal. Force violations use a 1 µN·m tolerance against the resolved actuator limits; the nominal position controls are not clipped or treated as torques. Report hinge soft-limit excursions and saturation rates at 200 Hz. Work is the time integral of the sum of absolute actuator power, not electrical consumption. Slip is mean planar speed of the deepest active terrain contact per supporting foot sampled at 50 Hz, computed at the contact point just before integration.

The milestone gate is nominal M6 scoring on this new bank, ≥18/20 valid isolated standing-push recoveries, and zero invalid trials (numerical failure or force violation) across all conditions. The table reports M6 criteria for each perturbation separately; a failed stress condition identifies a limit, not a passed robustness claim.

```sh
out=artifacts/g1-training/m7-flat-v1
uv run --locked --extra policy python experiments/g1_m7_robustness.py "$out/bank.json" --freeze
uv run --locked --extra policy python experiments/g1_m7_robustness.py "$out/bank.json" --workers 8 --output "$out/report.json"
```

The bank SHA-256 is `6d4faf92e2b81addddf82ed909505e8e78bfe1d1cad43188b4802dadaf98faef`. Freeze and report commands refuse to overwrite an existing bank or report.

## Results

**November 28, 2026 (Apple M5 Pro, macOS ARM64).** Nominal passed 100/100, all 20 isolated standing pushes recovered within 0.68 s of release, and none of the 800 trials had a numerical failure or force-limit violation. This passes M7's evaluation gate, not the nominal performance gate under every perturbation.

| Condition | Survival / 100 | Passes / 20: stand / forward / reverse / lateral / turn | Pooled RMSE change: forward / reverse / lateral / yaw¹ | M6 gate |
| --- | ---: | --- | --- | --- |
| Nominal | 100 | 20 / 20 / 20 / 20 / 20 | 0.0363 / 0.1216 / 0.1385 / 0.1476 (absolute) | Pass |
| Push | 100 | 20 / 20 / 20 / 19 / 20 | +0.0026 / +0.0015 / −0.0001 / +0.0011 | Pass |
| State | 100 | 20 / 20 / 19 / 20 / 20 | −0.0001 / +0.0003 / +0.0002 / +0.0024 | Pass |
| Friction | 100 | 20 / 20 / 20 / 20 / 20 | +0.0023 / −0.0032 / +0.0003 / +0.0030 | Pass |
| Mass | 99 | 20 / 20 / 9 / 15 / 20 | +0.0020 / +0.0086 / +0.0028 / +0.0062 | Fail |
| Actuator | 98 | 20 / 20 / 6 / 13 / 20 | +0.0046 / +0.0127 / +0.0029 / +0.0075 | Fail |
| Sensor | 96 | 19 / 20 / 16 / 14 / 20 | +0.0020 / +0.0013 / +0.0028 / +0.0051 | Fail |
| Combined | 94 | 18 / 20 / 11 / 8 / 20 | +0.0142 / +0.0151 / +0.0118 / +0.0171 | Fail |

¹ Linear RMSE is in m/s; yaw RMSE is in rad/s. Changes are paired by condition against the new nominal bank. A pooled RMSE within bounds does not override per-trial tracking, quiet stops or falls.

Nominal had no saturated actuator samples or hinge-limit excursions, with mean work magnitude of 453.4 J per trial and mean contact-point slip of 0.0145 m/s. Combined stress reached the force clamp in 273/11,410,804 actuator samples and exceeded a hinge soft limit in 1,523 joint samples (at most 0.259 rad, including falls); mean work and slip rose to 519.4 J and 0.0176 m/s. No active non-foot ground contact was recorded at the 50 Hz diagnostic cadence before stopping the trials. The [full local report](../artifacts/g1-training/m7-flat-v1/report.json), SHA-256 `9eec12aefcc5a3bb7f419be2b4675db736921a9c5e8c55f603dadd44d1962bed`, keeps every trial, its paired seed, tracking samples, minimum height, peak tilt and physics counts.

**Limits.** These are particular synthetic variations at fixed levels, not a distribution estimate for a physical G1. The sensitivity of reverse and lateral stops is more informative than overall survival alone. No estimators, delay, rough terrain, hardware, or training intervention were tested. Keep the M6 checkpoint as the nominal policy; use a fresh holdout for any future training changes.

### Matched replay

The [20 s standing replay](../artifacts/g1-training/m7-flat-v1/matched-stand-push.mp4) compares bank case 0 with and without the 5.00 s push. Both panels use the same [M6 actor and checkpoint](../experiments/g1_m6_acceptance.json), zero twist, the same initial heading and the same flat scene. Playback is 25 fps. Video SHA-256: `ffc7198fa5b6a3f3d8ac0a4237d15a4ef76f9436249c67aa9eef4da2cabc9434`. Generated locally under ignored `artifacts/`:

```sh
PYTHONPATH=experiments uv run --locked --extra policy python "$out/matched_replay.py" \
  0 push "$out/matched-stand-push.mp4" --ffmpeg "$(command -v ffmpeg)"
```

The [20 s lateral replay](../artifacts/g1-training/m7-flat-v1/matched-lateral-combined.mp4) uses the same command line with `69 combined` and the lateral output path. Both panels command +0.25 m/s left until 14.38 s; the combined condition crosses the height limit at 16.355 s and freezes. SHA-256: `644884c167cea06c68629bbaaddf04d3cbc5468290be53e25e88902a0389c8f7`.
