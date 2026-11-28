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

### First-update drift diagnosis

**Hypothesis.** The first PPO update changed M5's moving actor enough to break its path, even with the unchanged reward. On the same +0.50 m/s walk, swap the first-update MLP tensors and the exported observation mean/scale separately into the accepted M5 ONNX. Keep the other tensors and native runner fixed. The four diagnostic swaps are inference only.

| Actor tensors | Peak world-Y drift, limit 0.3399 m | Forward RMSE, m/s |
| --- | ---: | ---: |
| Accepted M5 | 0.2931 | 0.0344 |
| Control, full first update | 0.3541 | 0.0354 |
| Control, new normalizer only | 0.2932 | 0.0344 |
| Control, new MLP only | 0.3802 | 0.0361 |
| Treatment, full first update | 0.3825 | 0.0353 |
| Treatment, new normalizer only | 0.2932 | 0.0344 |
| Treatment, new MLP only | 0.3835 | 0.0355 |

On 500 observations from the original M5 walk, the full first-update actors changed the same-input actions by up to 0.0588; the normalizer-only swaps changed them by less than `8e-5`. The MLP-only swaps reproduced the drift failure. At 10 s, the M5 pelvis headed about +19° off its initial direction, versus about +5° for both first updates. Projecting each planar displacement into and across the instantaneous heading shows why a straighter heading did not help: M5's +0.689 m world-Y component from forward motion partly offset −0.790 m from sideways motion. After the updates the positive component shrank to +0.167–0.181 m, so the net negative-Y displacement grew despite less sideways motion. This attributes the failure to changed moving actions in this seed and scene, not to a particular joint, loss term or universally bad learning rate.

[Ablation script](../experiments/g1_m6_drift.py) · [Checksummed inputs and scored traces](../artifacts/g1-training/m6-zero-branch-v1/drift-checked/diagnosis.json), SHA-256 `521e802c8d1f1d630ab044b58641f389e8de91460f9572df7af61d1f595e918b`.

### Trained-only forward stop: November 28, 2026

**Diagnostic hypothesis.** Keeping M5's moving actions exact and changing only the zero-command behavior can improve stops without regressing the gait. The [CPU builder](../experiments/g1_m6_zero_twist.py) packages M5 at nonzero twist and our 6,363-update stop-settling treatment at exactly zero twist. Both branches retain their original normalizers and receive the real previous action. This is one export with two trained actors, so it does not qualify as the final policy at any score. The builder rejects the pinned Unitree actor as a source; Unitree runs independently for comparison only.

**Result.** M4 scores and all nominal pre-stop RMSEs exactly match accepted M5. M5 still passes, including 20/20 original pushes, and the candidate passes both extra walk speeds and 20/20 shifted-heading pushes. Dispatch matches the selected source bit-for-bit on 30,018 observations, including real switch observations, signed zero and tiny nonzero commands. It passes **7/9 nominal stops** (M5 alone and the full treatment each scored 4/9) and **7/9 shifted stops** (+0.375/+0.50/+0.625 m/s at 4.70/4.90/5.10 s). No stop trial falls. Neither stop gate passes.

| Miss (m/s → zero) | Quiet onset after switch (limit 2 s) | Peak final-window planar speed (limit <0.10 m/s) |
| --- | --- | --- |
| +0.25 at 4.80 s, nominal | 3.12 s | 0.0977 m/s |
| +0.50 at 5.00 s, nominal | No full quiet window | 0.1061 m/s |
| +0.375 at 4.70 s, shifted | No full quiet window | 0.1013 m/s |
| +0.50 at 4.90 s, shifted | No full quiet window | 0.1157 m/s |

**Diagnosis.** Matched traces reproduce each miss with the same state and previous action at the handoff. All four have planar-speed violations after 2 s and no late yaw violations. At +0.50 m/s, M5 already passes at both 4.90 and 5.00 s. The trained zero branch shortens the longest quiet stretches there to 0.44 and 0.52 s and still exceeds the speed limit 4.68 and 4.48 s after the switch. This is recurring motion after braking, not just a late first step. The slow nominal stop does eventually settle; across switch times, one standing controller is not equally reliable on every incoming state. The traces localize the gap to post-switch behavior; they do not establish which training change will fix it. Do not route by the failing speeds or timestamps or relax the gate.

[Scored manifest](../artifacts/g1-training/m6-zero-branch-v1/trained-only/manifest.json) · [50 Hz motion traces](../artifacts/g1-training/m6-zero-branch-v1/trained-only/diagnosis.json), SHA-256 `ca1104ed8ea9486d0b8a34475cd932d933db026c1b24c79c7def3e2b9a358d31` · Matched 10 s replays: [+0.25 at 4.80 s](../artifacts/g1-training/m6-zero-branch-v1/trained-only/matched-stop-025-480.mp4) ([provenance](../artifacts/g1-training/m6-zero-branch-v1/trained-only/matched-stop-025-480.json)), [+0.50 at 5.00 s](../artifacts/g1-training/m6-zero-branch-v1/trained-only/matched-stop-050-500.mp4) ([provenance](../artifacts/g1-training/m6-zero-branch-v1/trained-only/matched-stop-050-500.json)).

**Diagnostic only.** An [archived hybrid](../artifacts/g1-training/m6-zero-branch-v1/composite/manifest.json) with M5 at nonzero commands and the pinned Unitree actor at zero scored 9/9 nominal and 9/9 shifted. It shows the same moving gait can lead to a passing stop with a different zero policy, not that our actor learned the behavior. It does not count toward M6 acceptance. Three fixed blends of our own two actors at zero also failed the nominal gate.

Reproduce the trained-only export and score from the repository root with the pinned assets and archived exports. The builder writes all reports and exits 1 because the stop gates fail:

```sh
base=artifacts/g1-training/m5-fast-forward-v1/cpu-eval/fast-forward-control/policy-6288.onnx
zero=artifacts/g1-training/m6-stop-settling-v1/transfer/stop-settling/policy.onnx
uv run --locked --extra policy --with onnx==1.23.2 python experiments/g1_m6_zero_twist.py \
  --moving "$base" --moving-sha256 6cbffc0cb64ec68918966eb9c0c1494e6c45356f270e1ca2e9a0e9aec21e186b \
  --zero "$zero" --zero-sha256 83a7dc60b88d290559a0a456df9a70ee5c40afb6e33a3599a422a84a129a9cb5 \
  --output artifacts/g1-training/m6-zero-branch-v1/rebuild-trained
```

Expected export SHA-256: `b94e427124ac35f59a22a2861cb9b4e12c45c7a2db2947df33e067bae57db84b`.

### Plan for the remaining M6 commands

1. **Finish forward stops with one actor.** Resume the accepted M5 checkpoint and increase walk-to-stop opportunities during training without switching actors. See the [single-actor exposure plan](runpod.md#m6-single-actor-stop-exposure). Require the frozen M4/M5 gates, both existing walking/standing guards and 9/9 on both stop suites. The learned moving actions need not be identical to M5, but the gates cannot regress. Then add held-out forward → zero → forward trials without resetting at either handoff.
2. **Extend on CPU, one axis at a time.** Freeze matched active and stop windows for reverse −0.25 m/s, lateral ±0.25 m/s and turning ±0.50 rad/s. Score the pinned Unitree policy first, then the single learned actor. Check signed pelvis-axis velocity or yaw tracking during the active window, upright completion, and the same final quiet thresholds after zero. Keep the same resolved scene, observation order and phase/action history.
3. **Accept one command-conditioned actor after cross-mode regression.** One set of learned weights and one normalizer handle all commands. Multiple actors in a single export, including the 7/9 diagnostic, do not qualify. Require all previous gates, all new nominal transition gates, then the [100 held-out V1 episodes](architecture.md#v1-definition-of-done) with the original survival and tracking requirements. Unitree stays a separate benchmark; it supplies no training targets or candidate actions.
