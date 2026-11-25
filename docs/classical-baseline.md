# Milestone 2: Bounded joint PD on the G1 preview

**Hypothesis:** Independent joint PD will track the nominal pose better than zero torque and may delay a fall, but tracking a pose is not the same as balancing a free base. Change only the controller within each matched pair; do not tune gains after viewing the results.

## Protocol

Run `uv run --locked humanoid baseline` from the repo root with the [pinned assets](../README.md#local-quickstart). This emits resolved targets, gains, joint/state/control addresses, motor bounds and trial summaries as JSON. There is no randomization or seed. All four trials use the same `scene_g1.xml` (SHA-256 `f96a137240a2ed248e115fb6e5253959a54cc23216188ac538456d2ac179b6fd`), 2 ms physics step, original gravity, colliders, friction, passive dynamics and solver. The command checks the XML hash; use the pinned checkout for its referenced meshes.

- Start with the training home **hinge angles** and zero velocities, but keep the raw preview's free pelvis reset pose (z = 0.793 m, identity quaternion), not the training pelvis height or randomized reset. The raw preview command is unchanged.
- PD computes `Kp * (q_home - q) - Kd * qvel` once per physics step and clips to each preview motor's `ctrlrange`. The gains and angles come from the pinned [Unitree constants](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/1425b15f73bd4095f0df53709d7c389c3eb9e790/src/assets/robots/unitree_g1/g1_constants.py) (source SHA-256 `136b59af97082a74fd3a2a4250bc2e290b3ba6a26533b1492be52114dd844c5d`), resolving the gains with the [MJLab v1.2.0 inertia formula](https://github.com/mujocolab/mjlab/blob/v1.2.0/src/mjlab/utils/actuator.py). The gains do not replace the preview's armature or bounds; for example the right ankle is clipped at ±25 N·m, not ±50 N·m. The passive trials leave all motor inputs at zero.
- Run each controller for 5 s, with and without a +25 N world-X force at the pelvis link's CoM from 0.150 to 0.250 s (2.5 N·s impulse). Measure joint RMS error over all 29 hinges and post-step samples in the first 0.150 s and the full trial. The early window compares tracking before the push and before any observed fall. Continue after a fall for contact diagnostics.
- Fall time is the first post-step sample with pelvis height below 0.50 m or angle between pelvis +Z and world +Z above 45°. After each step, recompute contacts at the sampled pose; count a foot as loaded when its ankle-roll body has a floor contact with normal force at least 1 N. Record per-foot time (including after falls) and first loaded non-foot floor contact separately. None of these is a policy acceptance threshold.

To watch the controller, run `uv run --locked mjpython -m humanoid_learning simulate --viewer --pd` on macOS. It uses the same home hinge reset, bounded controller and pinned preview, but does not run the four-trial measurement protocol. Viewer perturbations and `simulate --push` are not the baseline's timed push.

## Results

Native macOS ARM64, MuJoCo 3.5.0, one deterministic trial per case. Times are simulated seconds; joint RMS is in radians.

| Trial | Early RMS | Full RMS | Fall time | First non-foot load | Loaded left / right foot time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero torque, gravity | 0.0801 | 0.8069 | 0.298 | 0.722 | 4.544 / 4.546 |
| Zero torque, push | 0.0801 | 0.8886 | 0.300 | 0.398 | 4.876 / 4.772 |
| Bounded PD, gravity | 0.0174 | 0.0757 | 1.240 | 1.456 | 1.338 / 1.340 |
| Bounded PD, push | 0.0174 | 0.0755 | 1.132 | 1.348 | 1.234 / 1.234 |

PD reduced early joint error by 78% and delayed the fall in both comparisons. No PD motor samples clipped in these trials. All four trials fell; non-foot load and post-fall foot contact are not evidence of standing. Independent PD reacts to hinge angle and speed, not the body's tilt or momentum. It has no way to choose foot placement or change its target posture to bring the center of mass back over the support area. Low joint error can therefore coexist with a tipping body. The single reset and pulse do not establish recovery, a robustness envelope, or performance in the resolved training scene. Leave gains unchanged and use the [remote preflight](runpod.md#preflight) as the next milestone, subject to approval for paid infrastructure or GPU work.
