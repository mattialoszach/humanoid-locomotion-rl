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

**Decision.** Keep the existing M5 checkpoint for fixed commands. The pinned Unitree actor remains an independent benchmark: it passed 9/9 stops and the [extra-speed/shifted-push guard](../artifacts/g1-training/m6-stop-settling-v1/official-guard.json), including 20/20 pushes. One matched seed and parent do not show that longer training would help. Before another GPU experiment, diagnose the first-update walking drift on CPU; do not extend this pair or relax the gates.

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

### Single-actor retention: November 28, 2026

**Hypothesis.** The accepted M5 features already distinguish a dynamic stop from steady walking or standing. Update just the final affine layer and measure the change in actions across our own M5 walking and standing observations. Preserve the original normalization and hidden layers; no runtime switch, teacher, or vendor targets.

| Single actor | M4/M5 and extra walk/push guards | Nominal stops | Shifted stops |
| --- | --- | --- | --- |
| Accepted M5 | Pass | 4/9 | 7/9 |
| Offline projection of our archived stop-settling update | Pass | 6/9 | 8/9 |
| Stop-heavy retained PPO, seed 42, `model_6288` | Pass | 6/9 | 5/9 |
| Stop-heavy retained PPO, seed 43, `model_6315` | Pass | 5/9 | 5/9 |
| Warm-start retained PPO, seed 42 control, `model_6288` | Pass | 8/9 | 8/9 |
| Warm-start retained PPO, seed 43 control, `model_6312` | Pass | 9/9 | 7/9 |

The offline fit used our two directly trained exports on separate randomized observations, not the runtime-dispatch diagnostic. It preserves a useful stop action change (held-out observation RMS `0.0682` vs M5) while limiting the walking change (`0.00710`). The unmodified stop-settling checkpoint failed M4 and scored 4/9 nominal. The offline actor establishes that the architecture can retain these skills. [Fit sweep](../artifacts/g1-training/m6-retention-v1/results.json) · [offline guard](../artifacts/g1-training/m6-retention-v1/settling-anchor-1.0-standing-and-guard.json) · [M5 guard](../artifacts/g1-training/m6-retained-ppo-seed43-scores-v1/cpu-eval-policy-6288-standing-and-guard.json).

The [matched PPO pilot](runpod.md#m6-single-actor-walking-retention) resumed from M5 and used environment reward, not the offline fit, for stop learning. Both selected treatment actors passed all 20 original and all 20 shifted pushes. On seed 42, all three +0.75 m/s stops passed, versus one for M5; all three +0.25 m/s stops still missed the deadline. The effect does not persist to the last save on seed 42, and both PPO picks regress shifted stops relative to M5 (7/9 → 5/9). Still no M6 pass: improve stops across speeds and phases before testing restart. [Seed 42 scores](../artifacts/g1-training/m6-retained-ppo-exposure-stops-v1/native-scores.json) · [seed 42 guard](../artifacts/g1-training/m6-retained-ppo-exposure-stops-v1/model_6288-standing-and-guard.json) · [seed 43 scores](../artifacts/g1-training/m6-retained-ppo-seed43-scores-v1/m6-retained-ppo-exposure-stops-seed43-v1.json) · [seed 43 guard](../artifacts/g1-training/m6-retained-ppo-seed43-scores-v1/m6-retained-ppo-exposure-stops-seed43-v1-model_6315-standing-and-guard.json).

**Warm-start result.** Initialize both PPO arms from the offline actor's final affine layer and retain one actor throughout. Seed 42's control reaches **8/9 nominal and 8/9 shifted** in the same save (9 PPO updates); seed 43's control reaches **9/9 nominal and 7/9 shifted** in the same save (33 updates). Both clear M4, M5, both extra walk speeds and 20/20 pushes at both sets of headings. For seed 42, the +0.25 m/s stop at 4.60 s settles at 2.52 s (deadline 2.00 s) and the +0.50 m/s stop at 4.90 s misses the final planar speed limit (0.10114 vs 0.10 m/s). An additional 15 off-grid trials yield 8/15 for the offline initialization and the seed-42 PPO pick, vs 7/15 for M5; the frozen suites are not evidence of reliable stops under arbitrary commands. [Seed 42 scores](../artifacts/g1-training/m6-warm-ppo-scores-v1/m6-warm-ppo-exposure-control-v1.json) · [seed 42 standing/shifted guard](../artifacts/g1-training/m6-warm-ppo-exposure-control-v1/model_6288-standing-and-guard.json) · [seed 43 scores](../artifacts/g1-training/m6-warm-ppo-seed43-scores-v1/m6-warm-ppo-exposure-control-seed43-v1.json) · [seed 43 standing/shifted guard](../artifacts/g1-training/m6-warm-ppo-exposure-control-seed43-v1/model_6312-standing-and-guard.json) · [off-grid crosscheck](../artifacts/g1-training/m6-warm-ppo-scores-v1/off-grid-crosscheck.json).

**Stop timing diagnostic.** Shift each of those two missed switch times by up to five 20 ms policy ticks in either direction. At +0.25 m/s the warm initializer passes 3/11 and the seed-42 CPU control passes 5/11; at +0.50 m/s they pass 4/11 and 6/11 respectively. These are diagnostic trials, not new acceptance criteria. On the nominal scene, both the M5 actor and the warm initializer exceed the sampler's +0.15 m/s eligibility cutoff at every tick from 3 to 8 s across ten walking commands spanning +0.20 to +0.80 m/s. The cutoff does not explain these nominal timing failures; the probe does not test randomized training states. [Neighboring stops](../artifacts/g1-training/m6-warm-pod-v1/stop-tick-sensitivity.json) · [sampler eligibility](../artifacts/g1-training/m6-warm-pod-v1/eligibility.json).

[Linux CPU replay](../artifacts/g1-training/m6-warm-pod-v1/linux-audited/matched-025-460.mp4) and [provenance](../artifacts/g1-training/m6-warm-pod-v1/linux-audited/matched-025-460.json): all panels run for 10 s at +0.25 m/s with a switch at 4.60 s. Linux control save 6312 and treatment save 6315 each clear both sets of push headings (20/20 each), but neither clears the shifted stop suite.

**GPU stop failures.** The [GPU pair](runpod.md#m6-single-actor-walking-retention) did not pass M6. The best control settles in 2.50 s at +0.25 m/s (switch 4.60 s) and in 2.86 s at +0.50 m/s (switch 4.90 s), both past the 2.00 s deadline. The best stop-heavy save settles in 3.04 s at +0.25 m/s (switch 4.80 s) and still exceeds the 0.10 m/s final planar limit at +0.50 m/s (switch 4.70 s, 0.126 m/s). [Matched GPU replay](../artifacts/g1-training/m6-warm-pod-v1/matched-gpu-025-460.mp4) and [provenance](../artifacts/g1-training/m6-warm-pod-v1/matched-gpu-025-460.json) show the best and final saves of both runs on the same +0.25 m/s command, switching to zero at 4.60 s for a 10 s trial. Each panel uses one actor throughout; Unitree and M5 are separate references.

[Warm-start replay](../artifacts/g1-training/m6-retention-v1/matched-warm-ppo-025-480.mp4) and [provenance](../artifacts/g1-training/m6-retention-v1/matched-warm-ppo-025-480.json): all panels use +0.25 m/s with a switch at 4.80 s for 10 s. Reuse the command below with `--forward 0.25 --switch 4.80 --warm-ppo`.

[Matched PPO replay](../artifacts/g1-training/m6-retention-v1/matched-ppo-075-460.mp4) and [provenance](../artifacts/g1-training/m6-retention-v1/matched-ppo-075-460.json); [offline-fit replay](../artifacts/g1-training/m6-retention-v1/matched-stop-075-460.mp4) and [provenance](../artifacts/g1-training/m6-retention-v1/matched-stop-075-460.json). All panels use +0.75 m/s with a switch at 4.60 s and the same 10 s scene. Render the PPO intermediate from the repo root:

```sh
uv run --locked --extra policy --with pillow --with imageio-ffmpeg==0.8.1 mjpython \
  artifacts/g1-training/m6-retention-v1/replay.py --forward 0.75 --switch 4.60 --ppo
```

### Stop crossover diagnosis

**Question.** Are the misses already baked into the incoming gait, or can a different learned response recover the exact same state? Run the [native crossover](../experiments/g1_m6_stop_crossover.py) using five checksummed actors: M5, the offline warm initializer, CPU control `model_6288`, GPU control `model_6320`, and GPU stop-heavy `model_6304`. Each actor supplies the moving actions for one row; each column uses a fixed actor after the switch. The integration state, previous action, held targets and clock match byte for byte at each switch within a row. The diagonal uses one actor throughout and exactly reproduces all 165 archived trial scores. The remaining 660 trials are counterfactuals, not eligible policies. Unitree supplies only the separately run tracking reference.

| Moving actor → stop actor | M5 | Warm initializer | CPU control | GPU control | GPU stop-heavy |
| --- | --- | --- | --- | --- | --- |
| M5 | **4/7/7** | 6/7/7 | 8/6/9 | 7/7/9 | 6/7/9 |
| Warm initializer | 2/3/6 | **6/8/8** | 8/6/9 | 7/6/9 | 7/7/9 |
| CPU control | 5/4/5 | 7/7/9 | **8/8/8** | 8/7/10 | 6/7/9 |
| GPU control | 4/4/6 | 7/7/8 | 8/8/10 | **8/8/9** | 7/7/9 |
| GPU stop-heavy | 2/5/6 | 7/7/8 | 8/8/8 | 9/7/8 | **8/8/9** |

Counts are nominal `/9`, shifted `/9`, and the earlier off-grid diagnostic `/15`.

- **The stop response matters.** All four frozen misses across the two GPU actors pass with a different learned stop response on the exact same incoming state. On the GPU control gait, the CPU stop response rescues +0.25 m/s at 4.60 s, but it takes M5's response to rescue +0.50 m/s at 4.90 s. No fixed pair clears both suites; selecting responses by speed or timestamp would fit the tests, not solve the task.
- **The incoming gait matters too.** The GPU control response fails both of its frozen misses on four of the five gaits tested, but passes both when fed the stop-heavy gait (quiet onsets 1.94 s and 1.30 s, respectively). That crossover introduces other misses (9/9 nominal, 7/9 shifted). The changed closed-loop trajectories matter even when the retained action change is small. Three of 15 off-grid cases fail for *every* combination; the frozen cases alone understate the gap.
- **The symptom is planar motion, not yaw or falling.** Of 51 misses on the diagonal, 50 exceed the planar threshold after 2.00 s, and the other exceeds it at 2.00 s and reaches quiet at 2.02 s. None falls or violates the yaw threshold after the deadline. The GPU control's two misses eventually stay quiet; the stop-heavy +0.50 m/s miss exceeds the planar threshold as late as 5.24 s after the switch. Faster initial braking alone may not eliminate these later corrections.
- **Why more of the same did not help.** Increasing actual GPU stop exposure from 421 to 859 did not improve the best scores; none of the 40 exports passed both suites. The retained actors reached their action bound, but neither the bound nor the reward has been isolated as the causal bottleneck. The pinned linear reward scores body-frame tracking independently at each tick: for an upright pelvis with no vertical error it pays about 0.962 at 0.099 m/s and 0.960 at 0.101 m/s, even though those speeds straddle the native planar cutoff. It does not directly distinguish an uninterrupted two-second quiet window from intermittent motion. The earlier all-zero reward change also failed walking without retention. Test a transition-only, near-threshold penalty before changing network capacity, sampler frequency or observations.

[Trial scores and state fingerprints](../artifacts/g1-training/m6-stop-crossover-v1/scores.json), SHA-256 `b87b504e7cfb4323db721aa0d91e179ad6fc67464e7baa3dd3297c54884c6639`. Reproduce with a fresh output from the repo root:

```sh
root=artifacts/g1-training
pod=$root/m6-warm-pod-v1/native-scoring
uv run --locked --extra policy --with onnx==1.23.2 python experiments/g1_m6_stop_crossover.py \
  --actor m5 "$root/m5-fast-forward-v1/cpu-eval/fast-forward-control/policy-6288.onnx" 6cbffc0cb64ec68918966eb9c0c1494e6c45356f270e1ca2e9a0e9aec21e186b \
  --actor warm "$root/m6-retention-v1/settling-anchor-1.0.onnx" 1bbf3ca00cd2545e98bacfb0412a0e67d4bdd0b9ded0d1f86fdd5f7341d6ffa8 \
  --actor cpu "$root/m6-warm-ppo-exposure-control-v1/pilot/model_6288.onnx" 464fedfe1f031bf11d3f418591e1609840e8c346a171caa7b1c5595e503a6d67 \
  --actor gpu-control "$pod/exposure-control/pilot/model_6320.onnx" a80696c9c34ba1238226479f82670748d5478b31f725fdc1ceb1e5813952c0b5 \
  --actor gpu-stops "$pod/exposure-stops/pilot/model_6304.onnx" 3a4d61c10abad7979eb4457613ae34d879e57804955fd85c608c74d0081d6c24 \
  --output "$root/m6-stop-crossover-repeat/scores.json"
```

### Stop-margin CPU result

The [paired CPU experiment](runpod.md#m6-next-cpu-gate) adds only the training penalty near the planar speed cutoff. The [decision report](../artifacts/g1-training/m6-stop-response-v1/scores/decision.json) selects saves by the 15 older development cases, then fewer late planar ticks, then earliest save. All four selected saves keep M4, M5, both extra walking speeds, and 20/20 on both sets of push headings. No export passes both stop suites.

| Seed / arm | Selected save | Development | Nominal stops | Shifted stops | Fresh validation | Validation late planar ticks |
| --- | --- | --- | --- | --- | --- | --- |
| Warm start | `model_6320` | 9/15 | 8/9 | 8/9 | 17/27 | 139 |
| 42 / control | `model_6288` | 11/15 | 7/9 | 8/9 | 20/27 | 97 |
| 42 / penalty | `model_6288` | 11/15 | 7/9 | 7/9 | 19/27 | 79 |
| 43 / control | `model_6315` | 10/15 | 8/9 | 7/9 | 18/27 | 71 |
| 43 / penalty | `model_6315` | 9/15 | 5/9 | 7/9 | 20/27 | 94 |

**What this rules out.** The treatment did not give a repeatable improvement, and neither selected treatment met the frozen-score floor needed to scale. At +0.25 m/s switching to zero at 4.60 s, all four selected saves still need 2.50–2.54 s to settle (limit 2.00 s). The training sample is thin: seed 42 selects a save that had seen one stop and no completed two-second post-stop holds in either arm. By the end, both seeds cover only six of nine speed/phase cells with completed two-second holds. This supports fixing common coverage on CPU. It does not show that the reward is useful once coverage improves, or that actor capacity is the cause.

**Matched replays.** Unitree, M5 and seed 42's selected (`6288`) and final (`6315`) saves run the same 10 s trials: [+0.25 m/s, stop at 4.60 s](../artifacts/g1-training/m6-stop-response-v1/matched-seed42-025-460.mp4) ([provenance](../artifacts/g1-training/m6-stop-response-v1/matched-seed42-025-460.json)) and [+0.75 m/s, stop at 5.00 s](../artifacts/g1-training/m6-stop-response-v1/matched-seed42-075-500.mp4) ([provenance](../artifacts/g1-training/m6-stop-response-v1/matched-seed42-075-500.json)). The slow case misses for all four candidates. In the fast case both control saves pass, while the penalty save goes from late settling to a final-window speed violation. Each panel uses one actor throughout.

### Wider stop coverage result

Increasing from 32 to 192 CPU worlds improved actual stop coverage without changing the commands, rewards within each arm, or the actor architecture. It did not make the penalty reliably improve unseen stops. All four selected saves kept M4, M5 and the extra walk and push guards. The old warm start passed 18/27 on the new holdout.

| Seed | Control nominal / shifted | Penalty nominal / shifted | Fresh holdout, control → penalty |
| --- | --- | --- | --- |
| 42 | 9/9 · 7/9 | 9/9 · 7/9 | 21/27 → 21/27 |
| 43 | 9/9 · 6/9 | 9/9 · 8/9 | 21/27 → 18/27 |

Seed 43's selected penalty save fixes the earlier +0.25 m/s, 4.60 s handoff (settles in 1.94 s versus 2.50 s for the warm start), but misses +0.625 m/s at 4.70 s: final-window peak planar speed is 0.1015 m/s against the strict 0.10 m/s limit. Its final save drops to 6/9 shifted. Seed 42's final penalty save reaches 9/9 shifted but only 7/9 nominal. An exploratory [interpolation](../artifacts/g1-training/m6-stop-coverage-v1/head-interpolation/scores.json) of those complementary final layers at three fixed coefficients also did not pass both suites. No runtime actor switching was used.

The [10 s matched slow-stop replay](../artifacts/g1-training/m6-stop-coverage-v1/matched-seed43-0.25-4.60.mp4) and [shifted miss replay](../artifacts/g1-training/m6-stop-coverage-v1/matched-seed43-0.62-4.70.mp4) compare the prior best with selected and final seed 43 saves. [Slow provenance](../artifacts/g1-training/m6-stop-coverage-v1/matched-seed43-0.25-4.60.json) · [Shifted provenance](../artifacts/g1-training/m6-stop-coverage-v1/matched-seed43-0.62-4.70.json) · [Full decision and next CPU test](runpod.md#m6-wider-cpu-result).

### Scheduled stop cohort result

The [scheduled CPU fits](runpod.md#m6-scheduled-stop-cohort) all reached the two-second and four-second exposure requirements. All four selected checkpoints kept the walking, standing and push gates, but none of the 40 saves passed both stop suites. The warm actor scored 19/27 on the new holdout; the selected snapshots all scored 20/27. Each one's seven misses were late stops, not falls.

| Seed / arm | Selected save | Nominal | Shifted | Holdout |
| --- | --- | --- | --- | --- |
| 42 control | `6304` | 6/9 | 7/9 | 20/27 |
| 42 penalty | `6300` | 7/9 | 7/9 | 20/27 |
| 43 control | `6308` | 8/9 | 8/9 | 20/27 |
| 43 penalty | `6312` | 9/9 | 7/9 | 20/27 |

On the +0.25 m/s stop at 4.60 s, the selected seed 43 actors settle in 1.94 s and 1.92 s, versus 2.50 s for the warm actor. That did not generalize to every mid-stride stop: the penalty actor settles in 2.30 s from +0.50 m/s at 4.90 s (limit 2.00 s), and its +0.625 m/s stop at 4.70 s peaks at 0.1049 m/s in the final window (strictly below 0.10 m/s required). The [slow-stop replay](../artifacts/g1-training/m6-stop-cohort-v1/matched-seed43-0.25-4.60.mp4) and [shifted-stop replay](../artifacts/g1-training/m6-stop-cohort-v1/matched-seed43-0.62-4.70.mp4) each show the warm actor and both selected and final seed 43 saves in the same 10 s trial. [Slow provenance](../artifacts/g1-training/m6-stop-cohort-v1/matched-seed43-0.25-4.60.json) · [Shifted provenance](../artifacts/g1-training/m6-stop-cohort-v1/matched-seed43-0.62-4.70.json).

### Forward stops and restarts pass

The [CPU capacity test](runpod.md#m6-actor-capacity-on-cpu) produced one qualifying save among 40: seed 43 `stop-cohort-penultimate/model_6288`. It passes **9/9 nominal and 9/9 shifted** stops and preserves M4, 60 s standing, both extra walking speeds, and 20/20 pushes under each heading schedule. This is one trained actor throughout, not a zero-command switch to another policy. Preserve it as the M6 forward baseline; the accepted M5 checkpoint remains archived separately.

The [ONNX](../artifacts/g1-training/m6-stop-capacity-v1/stop-cohort-penultimate-seed43/pilot/model_6288.onnx) has SHA-256 `bbadbacd59d7f23ddd96c39f0098cf024a3293a1a05dc3b4143513697c9e680a` and the matching [checkpoint](../artifacts/g1-training/m6-stop-capacity-v1/stop-cohort-penultimate-seed43/pilot/model_6288.pt) has SHA-256 `9127e0980adfda7905f7e78ec4d47e8da5b76eb6cd91d00f265b39c22de35ea7` (environment counter 151,128 after nine updates). The [frozen gate report](../artifacts/g1-training/m6-stop-capacity-v1/scores/stop-cohort-penultimate-seed43.json) and [standing/push guard](../artifacts/g1-training/m6-stop-capacity-v1/scores/stop-cohort-penultimate-seed43-model_6288-guards.json) establish the pass. The save still misses six of 27 fresh [off-grid stops](../artifacts/g1-training/m6-stop-capacity-v1/scores/qualified-forward-holdout.json). It qualifies on the frozen gates, not as proof of robust stopping across all speeds and phases.

**Restart protocol `m6-forward-restart-v1`.** Repeat the nine nominal stops with a 4.50 s zero hold. Restart each at the initial speed and at the next speed in the cycle +0.25 → +0.50 → +0.75 → +0.25 m/s, for 18 matched 15 s trials. Carry pose, velocity, previous actions, targets and episode clock through both handoffs. Score pelvis-forward RMSE after the first 2 s of each moving hold, with complete windows and a matched Unitree allowance of +0.05 m/s. Keep the 2 s settling deadline and two full quiet seconds immediately before restart; require upright completion at every physics substep.

**Result: 18/18** for both Unitree and the same trained actor. The trained actor starts its first quiet window 0.72–1.58 s after the stop; its maximum post-restart RMSE is 0.0664 m/s. Two runs reproduced the [restart result](../artifacts/g1-training/m6-stop-capacity-v1/restart-1.json) byte-for-byte, SHA-256 `3e566d300dae83d024d2cbfa94ebeda238d6e36f7bab0e9712b0376358e5ceda`. These trials cover only the original reset and heading. Run with `uv run --locked --extra policy python experiments/g1_m6_restart.py OUTPUT --candidate ONNX SHA256`.

**Matched replays.** The 10 s [slow stop](../artifacts/g1-training/m6-stop-capacity-v1/matched-seed43-0.25-4.60.mp4) ([provenance](../artifacts/g1-training/m6-stop-capacity-v1/matched-seed43-0.25-4.60.json)) and [shifted stop](../artifacts/g1-training/m6-stop-capacity-v1/matched-seed43-0.62-4.70.mp4) ([provenance](../artifacts/g1-training/m6-stop-capacity-v1/matched-seed43-0.62-4.70.json)) include the qualifying intermediate save and both final saves in the same scenes.

### Reverse tracking passes, settling does not

**Protocol `m6-isolated-axes-v1`.** Run one axis at a time from the same verified flat-scene reset. Command −0.25 m/s reverse, ±0.25 m/s lateral, or ±0.50 rad/s turn with the other axes at zero. Abruptly switch to zero after 10.60, 10.80 or 11.00 s (the three nominal phase bins plus ten complete phase cycles). Keep the clocks, controls and applied state continuous through 16 s. Score the final ten seconds of the moving hold at 50 Hz, including the state integrated under the old command at the switch. Require all 500 samples and signed pelvis-axis linear RMSE ≤0.15 m/s or pelvis-Z angular RMSE ≤0.20 rad/s. Keep the original 2 s settling deadline, two quiet seconds at the end and no falls. This is a fixed nominal gate, not the 100 held-out V1 episodes.

**Reverse result.** The forward-qualified actor and Unitree complete every trial and pass active tracking. The trained actor walks backward at a mean of −0.166 m/s (worst RMSE 0.0921 m/s), then settles at 3.34 / 2.70 / 1.98 s; Unitree settles at 0.38 / 0.70 / 0.34 s. Both misses are late planar speed violations (28 and 12 ticks after the deadline; no late yaw violations). The final windows are quiet in all three trials. The [trained actor scores 1/3](../artifacts/g1-training/m6-stop-capacity-v1/reverse.json), reproducing byte-for-byte (SHA-256 `4a6a751646163d5eb675fd87713365fe30fc7f71c27eafb979779c67d7d12475`). [M5](../artifacts/g1-training/m6-stop-capacity-v1/reverse-m5.json) also scores 1/3; the [pre-fit warm actor](../artifacts/g1-training/m6-stop-capacity-v1/reverse-warm.json) scores 0/3. Reverse settling was already weak before the forward pass. This isolates an observed failure, not its mechanical cause. Lateral and turning have not been scored.

Run `uv run --locked --extra policy python experiments/g1_m6_axes.py reverse OUTPUT --candidate ONNX SHA256` with the forward baseline above. Exit 1 with a report means at least one gate failed.

### Reverse practice does not clear the gate

The [matched two-seed CPU comparison](runpod.md#m6-reverse-stop-follow-up) replaced only the direction in 15 low-speed training worlds. No export cleared the frozen reverse gate: all 120 native reverse trials finished upright and met active tracking (worst RMSE 0.0964 m/s), yet no save passed more than 1/3 stops. Across 40 saves, the 10.60 s switch scored 0/40 (fastest settling 3.28 s), 10.80 s scored 2/40, and 11.00 s scored 11/40. The deadline remains 2.00 s.

| Export | Frozen reverse | Reverse development | Reverse holdout | Nominal + shifted forward stops | Forward restarts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forward parent | 1/3 | 5/9 | 7/18 | 9/9 + 9/9 | 18/18 |
| Control 42 `model_6304` | 1/3 | 5/9 | 8/18 | 9/9 + 9/9 | 18/18 |
| Reverse 42 `model_6308` | 0/3 | 4/9 | 7/18 | 8/9 + 8/9 | 16/18 |
| Control 43 `model_6323` | 0/3 | 5/9 | 7/18 | 9/9 + 8/9 | 18/18 |
| Reverse 43 `model_6308` | 0/3 | 3/9 | 4/18 | 8/9 + 8/9 | 16/18 |

The four rows after the parent are the development selections, not replacements. Both reverse selections lost forward stops and restarts; the only selection keeping every earlier gate was control seed 42. The [decision report](../artifacts/g1-training/m6-reverse-practice-v1/scores/decision.json) records the full gates. The forward parent remains the baseline.

The 16 s [10.60 s switch clip](../artifacts/g1-training/m6-reverse-practice-v1/matched-seed42-reverse-10.60.mp4) ([provenance](../artifacts/g1-training/m6-reverse-practice-v1/matched-seed42-reverse-10.60.json)) and [10.80 s switch clip](../artifacts/g1-training/m6-reverse-practice-v1/matched-seed43-reverse-10.80.mp4) ([provenance](../artifacts/g1-training/m6-reverse-practice-v1/matched-seed43-reverse-10.80.json)) show the parent, comparison reference, and selected and final saves under the same −0.25 m/s → zero command. Scores, not clips, determine acceptance.

### Targeted braking preserves forward but not reverse

The [braking comparison](runpod.md#m6-targeted-reverse-braking-on-cpu) added a training-only braking cost and measured forward handoff retention directly. All 120 frozen reverse trials finished upright with active tracking (worst RMSE 0.0957 m/s). Of the 40 exports, none settled by the 2.00 s deadline at either of the two hard switches: fastest at 10.60 s was 3.30 s; fastest at 10.80 s was 2.68 s. No export passed more than 1/3 frozen reverse stops.

| Development selection | Frozen reverse | Reverse development | Fresh reverse holdout | Forward stops | Forward restarts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forward parent | 1/3 | 1/9 | 5/18 | 18/18 | 18/18 |
| Control 42 `model_6300` | 1/3 | 4/9 | 6/18 | 16/18 | 18/18 |
| Braking 42 `model_6323` | 1/3 | 4/9 | 3/18 | 18/18 | 18/18 |
| Control 43 `model_6304` | 0/3 | 3/9 | 5/18 | 18/18 | 18/18 |
| Braking 43 `model_6320` | 0/3 | 2/9 | 6/18 | 18/18 | 18/18 |

The [10.60 s switch clip](../artifacts/g1-training/m6-reverse-braking-v1/matched-seed42-reverse-10.60.mp4) ([provenance](../artifacts/g1-training/m6-reverse-braking-v1/matched-seed42-reverse-10.60.json)) and the [10.80 s switch clip](../artifacts/g1-training/m6-reverse-braking-v1/matched-seed43-reverse-10.80.mp4) ([provenance](../artifacts/g1-training/m6-reverse-braking-v1/matched-seed43-reverse-10.80.json)) show 16 s of matched native playback on the same command. The original forward parent remains the baseline.

In a separate 20-export [scale diagnostic](runpod.md#m6-targeted-reverse-braking-on-cpu), the best seed-42 result settled sooner at the 10.80 s switch (1.44 s versus 2.70 s for the parent) but missed the 10.60 s and 11.00 s switches and regressed forward behavior. Extra update size did not produce a qualifying actor. Lateral, turning and the 100-case bank remain unscored for candidates.

### Denser practice does not clear reverse

The [matched CPU experiment](runpod.md#m6-denser-reverse-practice-on-cpu) increased completed four-second reverse holds in every phase on both seeds. None of the 40 exports beat the parent's 1/3 frozen reverse score. The fastest dense saves still needed 3.28 s at the 10.60 s switch and 2.68 s at the 10.80 s switch, both over the unchanged 2 s deadline. The development-selected dense saves gained one holdout pass on seed 42 and lost two on seed 43 against their controls; both scored below the parent on holdout and regressed on shifted forward stops.

| Development selection | Frozen reverse | Reverse development | Fresh reverse holdout | Forward stops | Forward restarts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forward parent | 1/3 | 4/9 | 5/18 | 18/18 | 18/18 |
| Control 42 `model_6304` | 0/3 | 5/9 | 3/18 | 16/18 | 18/18 |
| Dense 42 `model_6312` | 0/3 | 4/9 | 4/18 | 17/18 | 18/18 |
| Control 43 `model_6320` | 0/3 | 5/9 | 4/18 | 18/18 | 18/18 |
| Dense 43 `model_6312` | 0/3 | 5/9 | 2/18 | 16/18 | 18/18 |

The 16 s [seed-42 replay at 10.60 s](../artifacts/g1-training/m6-reverse-density-v1/matched-seed42-reverse-10.60.mp4) ([provenance](../artifacts/g1-training/m6-reverse-density-v1/matched-seed42-reverse-10.60.json)) and [seed-43 replay at 10.80 s](../artifacts/g1-training/m6-reverse-density-v1/matched-seed43-reverse-10.80.mp4) ([provenance](../artifacts/g1-training/m6-reverse-density-v1/matched-seed43-reverse-10.80.json)) use the same −0.25 m/s command and native scene for the parent, Unitree, and selected and final saves. The forward parent remains the baseline. No lateral, turning or cross-mode candidate trials were promoted.

### Reverse handoff diagnosis

**Hypothesis:** the reverse misses may be caused by the incoming gait rather than by action selection after the stop. On the nine density-development cases, cross the forward parent with the earlier seed-42 8× braking diagnostic. Keep the integration state, targets, action history and clock intact at the switch. The [report](../artifacts/g1-training/m6-reverse-crossover-v1/decision.json) records identical handoff hashes for different stopping actors paired with the same approach; SHA-256 `8913c24473e27afb13eb67bf3865242327dda6f267ed74c82c786ce2bce370f8`.

| Approach → stop | Passes | Late planar violation ticks |
| --- | ---: | ---: |
| Parent → parent | 4/9 | 113 |
| Parent → scaled | 4/9 | 183 |
| Scaled → parent | 4/9 | 117 |
| Scaled → scaled | 5/9 | 116 |

Neither swap alone improved the parent in aggregate. On the unchanged parent, four of nine handoffs entered below 0.15 m/s in the commanded direction; three of those four missed. All three right-foot-only handoffs missed in this small bank, including one above 0.15 m/s. This identifies states omitted by the training-only reward trigger, not a proven cause or a reliable foot-support classifier. No Unitree actions, frozen reverse cases, or cross-mode cases were used as training data or selected by this diagnostic. The off-diagonal runs cannot qualify as a policy.

Run `uv run --locked --extra policy --with onnx==1.23.2 python experiments/g1_m6_reverse_crossover.py BANK OUTPUT --actor parent ONNX SHA256 --actor scaled ONNX SHA256`. Use the bank and input hashes in the report and the [scale probe](runpod.md#m6-targeted-reverse-braking-on-cpu).

### A lower braking cutoff is not enough

The [low-entry CPU pair](runpod.md#m6-low-entry-reverse-braking-on-cpu) applied the same cost to genuine approaches down to 0.05 m/s. It reached 16 newly eligible stops in each seed, with all phases represented. None of the 40 exports improved on 1/3 frozen reverse stops or qualified. The development-selected treatment moved the holdout by +1 pass on seed 42 and −1 on seed 43 against its matched control, while both regressed forward stops.

| Development selection | Frozen reverse | Reverse development | Fresh reverse holdout | Forward stops | Forward restarts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forward parent | 1/3 | 4/9 | 6/18 | 18/18 | 18/18 |
| Dense control 42 `model_6308` | 1/3 | 4/9 | 7/18 | 17/18 | 18/18 |
| Low entry 42 `model_6308` | 1/3 | 4/9 | 8/18 | 16/18 | 16/18 |
| Dense control 43 `model_6308` | 0/3 | 5/9 | 6/18 | 17/18 | 18/18 |
| Low entry 43 `model_6304` | 1/3 | 4/9 | 5/18 | 15/18 | 18/18 |

The [16 s seed-42 replay](../artifacts/g1-training/m6-reverse-low-entry-v1/matched-seed42-reverse-10.60.mp4) ([provenance](../artifacts/g1-training/m6-reverse-low-entry-v1/matched-seed42-reverse-10.60.json)) compares selected and final saves, the parent and Unitree on the matched −0.25 m/s handoff at 10.60 s. Keep the forward parent; tagging slower transitions alone does not show that PPO learns an effective stop in those states.

### Transfer from earlier project actors

The [archive screen](../artifacts/g1-training/m6-archived-axis-screen-v1/decision.json) found two project-trained actors that scored 9/9 on reverse development with no late planar ticks: `model_5100` and `delayed-5103`. The [initial CPU transfer](../artifacts/g1-training/m6-donor-transfer-v1/native-guards.json) then reached 3/3 on the frozen reverse suite in 11 of 20 saves, up from 1/3 for the forward parent. No save simultaneously preserved both forward stop schedules. This shows the archive contains usable reverse behavior, not that it can be added without affecting other commands.

Independent traces add forward stops and restarts from the parent and learner states, reverse and lateral from `delayed-5103`, and both turn signs from `model_5400`. The [first multi-axis fits](../artifacts/g1-training/m6-unified-distillation-v1/unified-scores.json) yielded 3/3 reverse saves and separate 18/18 forward-stop saves. The closest [common-standing fit](../artifacts/g1-training/m6-unified-distillation-v1/shared-scores.json), `shared-extra72/model_1800`, had 18/18 forward stops and 2/3 reverse stops; it did not promote. The frozen lateral, turn and cross-mode gates were not used to build or select the training traces. See [the CPU recipe](runpod.md#m6-project-policy-transfer-on-cpu) for the sources and boundaries.

### Reverse passes without losing forward

The [corrected CPU fit](../artifacts/g1-training/m6-unified-distillation-v1/corrected-early/training.json) adds 36/36 successful fresh exact-speed reverse traces and 31/36 successful braking traces starting from the learner's own approach. `corrected-early/model_3780` is the first single export to pass all earlier walking, standing and push gates, **18/18 forward stops**, **18/18 forward restarts** and **3/3 reverse stops**. Reverse settles in 1.32, 0.66 and 1.36 s with active RMSE 0.123–0.125 m/s. The [full native report](../artifacts/g1-training/m6-unified-distillation-v1/corrected-scores.json) and [isolated reverse repeat](../artifacts/g1-training/m6-unified-distillation-v1/reverse-3780-repeat.json) agree. Its lateral score is only **1/6**: all three negative trials miss tracking, and two positive trials miss tracking (one also fails quiet). Frozen turning and cross-mode were not scored for this checkpoint.

ONNX SHA-256 `57c7381b48bca309d6e3c5cfc4ca980436ec50dcb7689d4ebfc25de10566d313`; supervised checkpoint SHA-256 `fbdc65471fbdddbd793289438c2e8bef5b46127817e4df47f9979e37fbc81799`. Max checkpoint/ONNX action difference was `1.55e-6` on the sampled native observations.

The [16 s comparison](../artifacts/g1-training/m6-unified-distillation-v1/matched-reverse-10.80.mp4) ([provenance](../artifacts/g1-training/m6-unified-distillation-v1/matched-reverse-10.80.json)) uses the matched −0.25 m/s command with the 10.80 s switch. It shows the forward parent, qualifying `model_3780`, final `model_4200`, and Unitree on the same scene. The faster final save in this clip still missed one shifted forward stop and was not promoted.

### Lateral passes with reverse and forward retained

The [lateral transfer](runpod.md#m6-lateral-retention-on-cpu) queries each signed lateral teacher on learner-visited observations and adds forward retention coverage around +0.375 and +0.625 m/s. Five saves out of 24 pass every earlier gate and **6/6 lateral stops**. `lateral-dagger-retained/model_5400` also passes all three negative turns. All three positive turn trials settle and stay quiet, but active yaw RMSE is 0.203–0.204 rad/s, over the unchanged 0.20 limit. It is a lateral-qualified parent, not a unified policy.

The [full native report](../artifacts/g1-training/m6-unified-distillation-v1/lateral-dagger-scores.json) and [isolated lateral repeat](../artifacts/g1-training/m6-unified-distillation-v1/lateral-5400-repeat.json) agree. The [16 s lateral comparison](../artifacts/g1-training/m6-unified-distillation-v1/matched-lateral-negative-10.80.mp4) ([provenance](../artifacts/g1-training/m6-unified-distillation-v1/matched-lateral-negative-10.80.json)) matches the −0.25 m/s command and 10.80 s switch across the reverse parent, the lateral save and Unitree.

### Unified policy passes the frozen M6 gate

**Accepted on November 28, 2026.** The [acceptance manifest](../experiments/g1_m6_acceptance.json) pins the one accepted artifact, `turn-feedback-retained/gain_+1.900.onnx`. A [CPU fit on independent turn episodes](runpod.md#m6-turn-feedback-on-cpu) adds continuous rate feedback from the existing gyro channel to the first affine layer of the lateral-qualified actor. It uses the same normalizer and one action head; there is no mode dispatch or second actor. No Unitree actions supplied training targets.

The [isolated report](../artifacts/g1-training/m6-unified-distillation-v1/turn-feedback-scores.json) confirms the same actor passes M4 walking, both extra forward speeds, 60 s standing, 20/20 pushes on each heading set, 18/18 forward stops, 18/18 forward restarts, 3/3 reverse, 6/6 lateral and 6/6 turning. Isolated turn RMSE is 0.140–0.154 rad/s, with settlement in 0.50–1.78 s. The previously missed positive turns now pass without changing the threshold.

The unchanged [100 held-out episodes](../artifacts/g1-training/m6-unified-distillation-v1/cross-mode-1900.json) returned **100/100 survival**, with every mode completing all 20 trials and ending quietly. A second run produced a byte-identical report:

| Mode | Passed | Pooled active RMSE | Limit |
| --- | ---: | ---: | ---: |
| Stand | 20/20 | — | — |
| Forward | 20/20 | 0.0362 m/s | 0.15 m/s |
| Reverse | 20/20 | 0.1216 m/s | 0.15 m/s |
| Lateral | 20/20 | 0.1382 m/s | 0.15 m/s |
| Turn | 20/20 | 0.1476 rad/s | 0.20 rad/s |

The [matched 16 s turn replay](../artifacts/g1-training/m6-unified-distillation-v1/matched-turn-positive-10.80.mp4) ([provenance](../artifacts/g1-training/m6-unified-distillation-v1/matched-turn-positive-10.80.json)) compares the parent, accepted actor and Unitree under +0.50 rad/s until the common 10.80 s switch. Acceptance rests on the scored metrics. This completes M6 only; terrain/physical integration are out of scope, and M7 robustness and M8 usability are separate.

**Frozen cross-mode protocol.** `m6-v1-cross-mode-v1` fixes 20 episodes per mode with seeded reset headings, balanced lateral and turn signs, and moving-to-zero switches at 11.60–14.90 s (disjoint from the isolated-axis and reverse-bank ticks). It keeps the 10 s active window and requires a quiet final 2 s with no fall. Report all 100 episodes, including failures, at least 90% survival overall, pooled active RMSE by mode, and at least 18/20 complete quiet and tracking passes per mode. The [100-case bank](../artifacts/g1-training/m6-reverse-braking-v1/v1-cross-mode.json) was frozen before scoring new candidates (SHA-256 `0e2087be94f48e6b5da4805962917149c7540108ce40862204f048d03128b464`). Use `uv run --locked --extra policy python experiments/g1_m6_cross_mode.py BANK --candidate ONNX SHA256 --output REPORT` only after the same export passes the isolated gates. `--freeze` regenerates the bank without a candidate.
