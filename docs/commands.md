# Milestone 6: Unified commands

## Forward walk to stop

**Hypothesis.** The [accepted M5 checkpoint](standing.md#fast-forward-pilot-and-m5-acceptance) can settle after a forward walk, not just stand quietly from reset. Test the existing actor first; change only the command during the run. No Pod is needed for this test.

**Protocol: `m6-walk-to-stop-v1`.** Compare the pinned Unitree ONNX and the accepted M5 ONNX on the verified nominal flat scene, using the same saved reset and heading. Run each of the three M4 commands (+0.25, +0.50, +0.75 m/s) to an abrupt zero command at 4.60, 4.80 and 5.00 s (nine matched 10 s trials per actor). These three times sample thirds of the 0.60 s phase clock, not specific foot contacts. Switch before the next 50 Hz actor call without resetting the floating base, episode clock, joints, previous action or actuator targets. The zero command masks the phase features; physics continues at 200 Hz. No pushes, scene edits or parameter changes.

- **Walk:** Score pelvis-frame forward-speed RMSE at 50 Hz in `(2 s, switch]`, including the state integrated up to the switch under the old command. Each trial must have all expected samples and stay within its matched Unitree RMSE plus 0.05 m/s. This prevents passing the test by already standing still.
- **Stop:** Reuse the M5 thresholds: world-XY pelvis speed strictly below 0.10 m/s and absolute world yaw rate strictly below 0.15 rad/s. The first of 100 consecutive quiet samples must occur no later than 2 s after the switch; the switch sample does not count. The final 100 samples must also be quiet.
- **Complete:** Finish all 10 seconds without pelvis height below 0.50 m or tilt at least 70°, checked at every 5 ms step. Numerical errors or a reset invalidate the evaluation. Report peak displacement from the switch position in world XY, minimum pelvis height and peak tilt as diagnostics, not additional gates.

All nine trials must pass. Unitree's pre-stop scores set the tracking allowances even if it fails the stop itself. With a candidate, the CLI exits according to the candidate gate; without one, it exits according to Unitree's gate. Exit 1 with a JSON report is a failed gate, not necessarily a fall.

If the accepted M5 actor misses the gate, also test the first stronger-tracking save from the same pilot. It is the other archived actor that passed both fixed walking/standing gates and the extra-speed/shifted-push guard. Do not select an actor that regresses those tests.

```sh
policy=artifacts/g1-training/m5-fast-forward-v1/cpu-eval/fast-forward-control/policy-6288.onnx
sha=6cbffc0cb64ec68918966eb9c0c1494e6c45356f270e1ca2e9a0e9aec21e186b
uv run --locked --extra policy humanoid policy-stop-eval --candidate "$policy" --candidate-sha256 "$sha"
```

### CPU result: November 27, 2026

Entries show the start of the first two-second quiet window, in seconds after switching at 4.60 / 4.80 / 5.00 s respectively. A dash means there was no full quiet window before the trial ended.

| Actor | +0.25 m/s | +0.50 m/s | +0.75 m/s | Gate passes |
| --- | --- | --- | --- | --- |
| Pinned Unitree | 0.78 / 0.30 / 0.28 | 1.08 / 0.76 / 0.46 | 1.20 / 1.12 / 1.08 | 9/9 |
| M5 accepted (unchanged tracking, 6,288 updates) | 3.14 / — / 2.62 | 1.00 / 0.80 / 1.72 | 2.48 / 1.44 / — | 4/9 |
| M5 alternate (stronger fast tracking, 6,288 updates) | — / — / 2.06 | 1.20 / 1.30 / 2.28 | 3.10 / 2.86 / — | 2/9 |

All 27 trials stayed upright and met the pre-stop tracking allowance. Both trained actors missed all three +0.25 m/s stops. When their final windows failed, peak planar speed was 0.101–0.123 m/s, above the 0.10 m/s limit; yaw was within its limit. At +0.75 m/s the accepted actor traveled up to 0.400 m from the switch point, compared with 0.251 m for Unitree. Both candidate reports reproduced byte-for-byte on macOS ARM64 with MuJoCo 3.5.0 and ONNX Runtime 1.32.0. Both actors' frozen M4 and M5 reports also matched their archived results byte-for-byte.

**Decision at baseline.** Keep the accepted M5 checkpoint for fixed commands; neither trained export passes the transition gate. The pinned Unitree actor is a passing forward-stop reference. The [targeted continuation](runpod.md#m6-stop-settling-follow-up) tests whether to replace the M5 actor. These trials cover one reset and one nominal flat scene; restarts, reverse, lateral, turning and robustness remain untested by this protocol.

[Accepted actor report](../artifacts/g1-training/m6-walk-to-stop-v1/evaluation.json), SHA-256 `41c3888f34cba5ff7a081703f69de24563b239d0b04461c1eeae15ec14fddf13` · [Alternate report](../artifacts/g1-training/m6-walk-to-stop-v1/alternate.json), SHA-256 `af1b4a19e2dc591b150af52032ba380bec59f704f2e9275b3fc633fe05ee9592`. The alternate is `cpu-eval/fast-forward-tracking/policy-6288.onnx` in the [M5 pilot](standing.md#fast-forward-pilot-and-m5-acceptance), SHA-256 `ad453501e95baf61d4b94eef1dbc4f05586956c053700403dbf40fc232e39156`.

[10 s matched replay](../artifacts/g1-training/m6-walk-to-stop-v1/walk-to-stop-075.mp4) · [Replay provenance](../artifacts/g1-training/m6-walk-to-stop-v1/walk-to-stop-075.json). All three actors walk at +0.75 m/s, then switch to zero at 5.00 s. The recording verifies each run against its scored trial and records the policy and checkpoint hashes. Render from the repo root:

```sh
uv run --offline --locked --extra policy --with imageio-ffmpeg==0.8.1 --with pillow==12.3.0 \
  python artifacts/g1-training/m6-walk-to-stop-v1/replay.py
```

### Paired pilot result: November 28, 2026

The [approved Pod run](runpod.md#m6-stop-settling-follow-up) completed 75 matched updates per arm. All 18 saved actors were scored against the unmodified M4, M5 and M6 gates. No candidate fell in any of the three suites. Both arms reached counter 152,712; the maximum Torch/ONNX action-probe difference across exports was `2.86e-6` against a `5e-5` tolerance. Independent CPU evaluations reproduced all three reports byte-for-byte for the intermediate and final replay saves in both arms.

| Arm | M4 passes / saves | M5 passes / saves | Best M6 stop score | Final M6 stop score |
| --- | ---: | ---: | ---: | ---: |
| Unchanged reward | 0/9 | 7/9 | 3/9 | 1/9 |
| Stronger zero-twist reward | 0/9 | 6/9 | 4/9 | 4/9 |

The treatment passed all three +0.50 m/s stops at its final save, plus one at +0.25 m/s, but none at +0.75 m/s. It beat the final control on stops but did not exceed the accepted M5 actor's 4/9. Both arms already missed the +0.50 m/s lateral-drift allowance after the first update. Eight of nine saves in each arm missed the +0.75 m/s forward RMSE allowance; the final treatment scored 0.1095 m/s against a 0.0792 m/s limit. No save qualified for the extra-speed/shifted-push guard.

**Decision.** Keep the existing M5 checkpoint for fixed commands. Use the pinned Unitree actor when a passing forward-to-zero policy is needed: it passed 9/9 stops and the [extra-speed/shifted-push guard](../artifacts/g1-training/m6-stop-settling-v1/official-guard.json), including 20/20 pushes. One matched seed and parent do not show that longer training would help. Before another GPU experiment, diagnose the first-update walking drift on CPU; do not extend this pair or relax the gates.

[Score manifest](../artifacts/g1-training/m6-stop-settling-v1/cpu-eval/manifest.json), SHA-256 `eb98d8b9f6aaeeccd9355da0ab32e9f31c725b128102e5ffff6a6ca5de40c192` · [CPU scorer](../artifacts/g1-training/m6-stop-settling-v1/score_job.py) · [Intermediate replay](../artifacts/g1-training/m6-stop-settling-v1/walk-to-stop-6349.mp4) ([provenance](../artifacts/g1-training/m6-stop-settling-v1/walk-to-stop-6349.json)) · [Final replay](../artifacts/g1-training/m6-stop-settling-v1/walk-to-stop-6363.mp4) ([provenance](../artifacts/g1-training/m6-stop-settling-v1/walk-to-stop-6363.json)). Both 10 s clips compare Unitree, M5 and the matched control/treatment saves, walking at +0.25 m/s and switching to zero at 4.80 s. The treatment passes this one trial; the clips do not represent its suite score.

```sh
pilot=artifacts/g1-training/m6-stop-settling-v1
PYTHONPATH="$PWD/remote" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  uv run --offline --locked --extra policy --with-requirements remote/requirements-reference-macos.txt \
  --with onnx==1.23.2 python "$pilot/score_job.py"
for updates in 6349 6363; do
  uv run --offline --locked --extra policy --with imageio-ffmpeg==0.8.1 --with pillow==12.3.0 \
    python "$pilot/replay.py" --updates "$updates" --forward 0.25 --switch 4.8
done
```
