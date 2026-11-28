# Milestone 1: The G1 model and what the preview measures

Use the 29-actuator, no-articulated-hand G1 from [Unitree RL MJLab, `1425b15`](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/1425b15f73bd4095f0df53709d7c389c3eb9e790/src/assets/robots/unitree_g1). It matches the `Unitree-G1-Flat` baseline's anatomy and 29-action policy output. The alternate 23-actuator model would reduce action dimensionality but would change the actor, motor mapping and joint mobility. A Menagerie variant or an Isaac USD is a different model, not a substitution. The project does not mirror upstream XML/meshes in Git or edit the pinned nominal scene. [M7 stress tests](robustness.md#frozen-protocol) vary explicitly named parameters in memory only.

## What was verified

Compiled on macOS ARM64 with native MuJoCo 3.5.0; the resolved task was also constructed in a **separate** temporary upstream CPU environment (not the local CLI's dependency set). The [RunPod CUDA preflight](runpod.md) separately confirmed the resolved task's 5 ms physics step, decimation 4, 98 actor and 113 critic inputs, and 29 actions on the GPU. That does not establish raw-preview policy compatibility.

The [M4 CPU checkpoint sweep](official-baseline.md#cpu-sweep-across-the-command-range-expansion) uses the same resolved flat scene, actuator settings and free-pelvis reset for every actor. The saved counter locates each checkpoint relative to the training command-range expansion. Each scoring trial fixes forward speed and sets lateral and yaw commands to zero. The upstream CPU check steps the original Torch actor at three checkpoints and reads pelvis-link forward velocity at 50 Hz. Native `policy-eval` supplies the 5 ms tilt and drift checks for acceptance.

The [paired timing test](official-baseline.md#paired-test-of-expansion-timing) used the same native scoring scene. The two 512-world training configs differed in the shared counter threshold for widening the sampled forward and lateral bounds. Both started in the first-stage ranges at the startup reset.

The [delayed extension](official-baseline.md#delayed-curriculum-extension) also replayed the nominal walks and projected each component of the pelvis-frame velocity onto world Y. That decomposition measures how moving forward with a turned pelvis contributes to world-frame drift.

The [forward-focused training run](official-baseline.md#forward-focused-training-result) sampled straight-ahead commands in the training environment. Native scoring used the resolved nominal scene and measured forward velocity along the pelvis axis that defines the forward command.

The adaptive-rate continuation used that training configuration and restored the parent checkpoint's saved rate. Its export passed against the same nominal scene, free-pelvis reset, observation order and position actuator mapping. [M4 results](official-baseline.md#adaptive-resume-m4-result)

Native `policy-run` checks the scene and upstream trace with the official actor before loading a supplied candidate. Candidate playback uses the candidate's verified ONNX bytes and the same observation order, 50 Hz policy clock, 200 Hz physics clock and position actuators. The selected forward command is held fixed with zero lateral and yaw commands. [Benchmark playback](official-baseline.md#replay-the-benchmarks)

| Quantity | Local `scene_g1.xml` | Raw training `g1.xml` | Resolved `Unitree-G1-Flat` |
| --- | --- | --- | --- |
| `nq`, `nv` | 36, 35 | 36, 35 | 36, 35 |
| MuJoCo controls | 29 bounded, unit-gear torque motors | 0; supplied by MJLab | 29 built-in position actuators with force limits |
| Model geoms (including visuals) | 72 | 68 | 69 |
| Root pose at reset | Pelvis z = 0.793 m, identity quaternion, straight joints and zero velocities | Raw model z = 0.790 m; not the task reset | Home z = 0.800 m, bent knee/arm pose; reset events vary planar pose and yaw |
| Physics timestep | 2 ms (500 Hz) | 2 ms default before overrides | 5 ms (200 Hz); policy every 4 steps (50 Hz) |
| Contact geometry | Four 5 mm spheres per foot and a plane | Seven foot capsules per foot; no plane | Foot capsules and flat terrain; task collision settings and startup friction randomization |

The independent native compilations agree on body and joint names/order, hierarchy, non-root link positions, orientations, joint axes/anchors/ranges, `qpos`/`qvel` addresses, body masses, centers of mass and principal inertias. The preview and raw model each total **33.341142 kg**. Reproduce this structural check with `humanoid inspect --compare-training-xml`. Equal dimensions and kinematics **do not** establish policy compatibility:

- `left_knee_joint` is joint ID 4, `qpos[10]`, `qvel[9]`, and raw preview `ctrl[3]`. In the resolved task, its **actuator slot is 16**, while its action slot is still 3. Send actions to named joints, not `data.ctrl[:]` in presumed actor order.
- The knee motor accepts up to ±139 N·m locally; the resolved actuator uses a ±139 N·m output force range plus `Kp ≈ 99.10 N·m/rad`, `Kd ≈ 6.31 N·m·s/rad`, and about `0.02510 kg·m²` of armature. The preview's passive damping (`0.05 N·m·s/rad`) and armature (`0.01 kg·m²`) are different from active servo gains and training armature.
- The preview right ankle control clamps at ±25 N·m even though the joint's actuator-force range is ±50 N·m. The training position actuator on each ankle clamps at ±50 N·m. The preview has no angular speed constraint (`null` in inspection). Upstream motor specs list nominal speeds of 37 (5020), 32 (7520-14), 20 (7520-22), and 22 rad/s (4010); these are not enforced by the selected `BuiltinPositionActuatorCfg`. Do not treat the modeled four-bar ankle or waist like a measured hardware transmission.
- The training `HOME_KEYFRAME` specifies both hip pitches −0.10, knees +0.30, ankle pitches −0.20, shoulder pitches +0.35, elbows +0.87, and shoulder rolls +0.18 (left) and −0.18 (right), in radians; other hinges default to zero. The raw `simulate` command still uses `mj_resetData` and the upstream scene's `qpos0`. The [classical baseline](classical-baseline.md) resets only the hinges to these home positions in all trials and retains the preview's free pelvis pose and motor limits. This is not the training reset.

This is evidence **against using the preview as the local inference model**, not a blocker to building it. The [official CPU actor check](official-baseline.md) verifies its ONNX term and joint order without loading either scene. For policy playback, export the resolved training scene and assert the equivalence gates in [architecture](architecture.md#risks-and-gates). Retain the asset variant, solver settings, reset state, and all collision/actuation changes with the policy. Specify which randomized world parameters are disabled or exported for each parity case.

The [nominal upstream reference](official-baseline.md#upstream-flat-task-reference) exports a separate compiled scene, observed joint/actuator addresses, a free-pelvis reset at 0.8 m, and the trace. The pinned actor runs at 50 Hz on upstream CPU Warp and [in native MuJoCo](official-baseline.md#native-mujoco-playback). Native `policy-run` verifies matched-state observations and actions and the two-second closed-loop trajectory before optional live playback, which can continue in the same scene for up to 20 seconds without an upstream comparison. The actor never runs against the raw preview.

`policy-eval` uses that same resolved scene, resetting at the saved pose and heading for each trial. It rotates the free pelvis's current world-frame linear velocity into pelvis axes for forward-speed error, but measures lateral drift along world Y from reset so steering off the original path still counts. It checks the 70° pelvis tilt limit every physics step and never restarts a fallen trial. The metrics are telemetry only, not actor observations or new task rewards.

## Raw preview setup

From the repo root, install the locked local dependencies and fetch the exact upstream model. The raw preview uses native MuJoCo and NumPy, without the training stack or ONNX Runtime.

```sh
uv sync --locked
git clone --filter=blob:none --no-checkout https://github.com/unitreerobotics/unitree_rl_mjlab.git third_party/unitree_rl_mjlab
git -C third_party/unitree_rl_mjlab sparse-checkout set --no-cone /LICENCE '/src/assets/robots/unitree_g1/xmls/**'
git -C third_party/unitree_rl_mjlab checkout --detach 1425b15f73bd4095f0df53709d7c389c3eb9e790

uv run --locked humanoid inspect --compare-training-xml
uv run --locked humanoid simulate --steps 500 --joint left_knee_joint --torque 5
uv run --locked humanoid simulate --steps 500 --push 25 0 0 --push-steps 50
uv run --locked humanoid baseline
uv run --locked python -m unittest discover -s tests -v
```

On macOS, `uv run --locked mjpython -m humanoid_learning simulate --viewer` opens the raw preview paused. Press **Space** to run and **6** to reset. Add `--pd` to reset to the home hinge angles and apply bounded joint PD; the base is still free to fall. Use `--assets PATH` if the pinned XML directory lives somewhere else. To run the final policy, use the [resolved playback bundle](local-inference.md), not this preview.

## Coordinates, joints and force

The [M8 playback bundle](local-inference.md) uses the resolved nominal M6 scene. Its command telemetry expresses linear and yaw velocity in the pelvis frame, while demo push headings are world-frame. Keyboard and scheduled commands take effect at existing policy boundaries and retain targets between boundaries. Reset restores the free-pelvis state and clears action history and pending pushes. No preview torque controller participates.

The [M5 CPU standing gate](standing.md) uses the resolved policy scene, not the raw preview. A zero command zeros both phase features, as in the pinned actor observation function; the episode clock still advances. Tests change either the reset orientation or the applied world-XY force at the pelvis link CoM, never the floating-base constraint or model parameters. The [CPU checkpoint interpolation](standing.md#cpu-checkpoint-interpolation) altered only the inference network coefficients; observation assembly, controls and physics remained unchanged.

The [M5 standing result](standing.md#fast-forward-pilot-and-m5-acceptance) starts at reset. The [M6 stop evaluator](commands.md) instead switches the forward command to zero at a policy tick, preserving the pose, velocity, previous action, held targets and clocks. Only the command and its phase mask change in that observation. Pre-stop tracking uses pelvis-frame forward speed; post-stop settling uses world-XY speed and world yaw rate. Both use the resolved policy scene, not the raw preview.

The [M6 stop-settling pilot](runpod.md#m6-stop-settling-follow-up) stages a Linux training-only reward change: double the squared planar velocity error in the upstream body-frame linear tracking exponent only at exactly zero twist. It does not change the actor input, phase mask, actuator behavior, native scoring or either simulation scene.

The [two-actor forward-stop diagnostic](commands.md#trained-only-forward-stop-november-28-2026) dispatches at exactly zero twist from raw observation indices `[6:9]`. It is not the existing near-zero phase mask and is not allowed in the final policy. The [single-actor experiment](runpod.md#m6-single-actor-stop-exposure) changes only how often the Linux training task samples a stop from sustained forward motion. A stop changes the command and upstream phase mask at the existing 50 Hz observation boundary; the same actor, last action, floating-base state, actuator targets and clocks carry across. The native evaluation scene and thresholds stay unchanged. The raw preview is not an inference scene.

The [retained PPO pair](runpod.md#m6-single-actor-walking-retention) also constrains the training optimizer against our M5 observations: only the actor's final affine weights and bias change. Both arms use the same constraint, and each export still has one 98-input normalizer/MLP producing 29 action offsets at 50 Hz. There is no second actor, command branch or training observation bank at inference.

The [crossover diagnostic](commands.md#stop-crossover-diagnosis) checks the MuJoCo integration state, previous action, held targets and clock at identical switch ticks; it changes the post-switch actor only for analysis. The [CPU stop-margin experiment](runpod.md#m6-next-cpu-gate) uses the integrated world-XY velocity at the floating pelvis's free-joint translation addresses. It begins charging on the next 50 Hz sample after an eligible moving-to-zero handoff, not on the handoff sample integrated under the old command. The deployed 98 inputs contain neither that velocity nor a stop-age flag; at zero they still receive the masked phase and real action history. The experiment does not change observations, actuation, the resolved scene or the native gates.

The wider CPU comparison changes the number of independent training worlds, not their command sampling, physics, or the deployable actor interface. The [scheduled cohort](runpod.md#m6-scheduled-stop-cohort) changes the training commands in half of the worlds, but still selects switch phase using the unmodified episode clock. At zero, the actor sees the same phase mask and action history, not the cohort, assigned phase, switch age or world-XY speed. Both experiments use the same one-world resolved native inference scene for scoring.

The [actor capacity experiment](runpod.md#m6-actor-capacity-on-cpu) lets PPO update one more existing hidden layer without adding an input, command branch, or actor. Both exports retain the same single-MLP structure, clocks, actuator mapping, and free pelvis in the resolved policy scene. The action-retention banks and projection are training-only.

In [restart and isolated-axis scoring](commands.md#reverse-tracking-passes-settling-does-not), a handoff changes only the command and its phase mask at a 50 Hz boundary; restarting uses the existing episode clock. Signed active reverse/lateral velocities project world translation onto the corresponding pelvis axis. Turning uses the free-joint pelvis-local Z angular velocity, matching the task's body-frame angular command; quiet yaw after a stop is measured in world coordinates.

The [reverse-practice pair](runpod.md#m6-reverse-stop-follow-up) changes the low-speed cohort's forward-command sign only during training. Its exposure counters require at least 0.15 m/s of signed incoming pelvis speed in the commanded direction and count how long the zero hold lasts, not whether the robot settles. Native scoring still uses world-XY speed and world yaw after the handoff. There are no new actor inputs, actuator changes, or preview changes.

The [reverse braking cost](runpod.md#m6-targeted-reverse-braking-on-cpu) uses root-link world-XY speed only during genuine reverse-to-zero holds in training. The training reward has the pinned upstream manager's one-substep kinematics lag; the frozen native scorer still samples the integrated state at the 50 Hz policy tick. The new forward stop/restart anchors constrain raw actor actions, not joint targets or physics.

The [denser reverse schedule](runpod.md#m6-denser-reverse-practice-on-cpu) only assigns the existing reverse command and hold schedule to more training worlds. The two arms share the braking cost and transition anchors. The resolved policy scene, signed incoming speed check, phase clock, zero phase mask, and 98-input/29-output inference contract are unchanged; the raw torque preview is not used to score it.

The [reverse crossover diagnostic](commands.md#reverse-handoff-diagnosis) inspects velocity projected onto the pelvis frame and floor-normal contact forces on the ankle-roll links at the handoff. It refreshes contact kinematics on a copy of `MjData`, not on the advancing run. Matching integration-state, previous-action, target and tick hashes show that the post-switch actor does not affect the incoming state.

The [lower braking cutoff](runpod.md#m6-low-entry-reverse-braking-on-cpu) changes only which reverse holds receive the training reward. The 0.05 m/s cutoff uses measured pelvis-frame velocity in the commanded direction; the cost still uses world-XY speed after the switch. Neither cutoff nor stop telemetry enters the actor, and the native stop thresholds do not change.

The [CPU transfer fits](runpod.md#m6-project-policy-transfer-on-cpu) keep the forward parent's normalizer and the same 98-input, 29-output ELU graph and model metadata; experimental hidden widths are explicit per fit. Any offline teacher handoff changes only which project-trained action generates a training trace. Source selection, teacher actions, and additional clocks do not enter the fitted actor's inference path.

The [accepted M6 actor](commands.md#unified-policy-passes-the-frozen-m6-gate) keeps the same 98 observations, 29 action offsets, joint metadata, normalizer, phase and inference clocks, and one dense ELU actor. Its first preactivation adds `k × yaw_command² × (yaw_command − gyro_z) × W_yaw / σ_yaw`, using the existing raw yaw-command and **body-frame** gyro channels. The fit selects `k = 1.9` on off-grid CPU turns. This continuous internal feature is zero at zero yaw command; it neither selects another actor nor changes MuJoCo feedback, PD actuator gains, or the world yaw rate used in scoring. Measured non-yaw actions match the parent bit for bit. The raw torque preview remains a separate, non-policy scene.

- **Kinematic tree:** Pelvis → two six-hinge legs, and through yaw/roll/pitch waist → torso → two seven-hinge arms. The free pelvis adds six velocity DoFs but seven position coordinates: world translation in meters and a unit `(w,x,y,z)` quaternion. Joint angles (rad) start at `qpos[7]` and scalar speeds (rad/s) at `qvel[6]`; offsets are looked up from the model. `inspect` reports axes, joint limits, named motor slots and body poses in their local frames. Position limits in MuJoCo are constraints, not a hard clamp on every reported sample.
- **Body and world frames:** With the model upright, forward is +X, left is +Y and up is +Z. If `R` is the body-to-world rotation from the base quaternion, `Rᵀv_world` expresses a world vector in body coordinates. Projected gravity is `Rᵀ[0,0,-1]`. The training gyro's site `imu_in_pelvis` has identity orientation relative to the pelvis. Frame conversion and observation assembly belong to the later policy adapter, not the torque preview.
- **Dynamics and balance:** Per-link masses and inertias determine how joint torques, gravity and contacts accelerate the robot. The world CoM is the mass-weighted mean `Σmᵢpᵢ/Σmᵢ`, exposed as `subtree_com[pelvis]` in the preview. A CoM projection over the feet is useful for quasi-static balance; it is not enough once the robot has momentum or changes contacts. Try stepping with zero control and observe the pelvis and CoM fall even when all states remain finite.
- **Actuation and perturbations:** `Simulation.set_joint_torque` validates the model's `ctrlrange` and writes `mjData.ctrl`. The reported `total_actuator_torque_nm` comes from `qfrc_actuator`; neither value is a measurement of total joint load. The opt-in `simulate --pd` mode (including the live viewer) uses the classical baseline's nominal hinge reset and rewrites all motor controls each physics step, so manual motor settings do not persist while stepping. `Simulation.push_pelvis` writes the force part of `xfrc_applied` at the **pelvis link's** CoM, not the overall robot CoM. A rectangular push of F newtons for duration Δt has impulse FΔt; do not use a single velocity teleport to validate force-based recovery.
- **Contact:** Collision geoms are distinct from rendering meshes. The preview records collider type, local shape/pose and `contype`/`conaffinity`. The floor has default sliding/spin/rolling friction `(1, 0.005, 0.0001)` as a geom; per-contact effective friction also depends on the other geom and MuJoCo mixing rules. `mj_contactForce` returns normal force first, then tangential components and torque in the contact frame. The snapshot also reports the world-space normal, both geom IDs (many names are absent) and whether the contact has an active constraint. Use a floor/ankle body pair to identify foot-ground contacts; a contact record with zero wrench isn't load-bearing. The documented `mj_forward` call before sampling aligns contacts with the sampled pose rather than the pre-integration pose.

See the MuJoCo 3.5.0 [XML reference](https://mujoco.readthedocs.io/en/3.5.0/XMLreference.html), [simulation guide](https://mujoco.readthedocs.io/en/3.5.0/programming/simulation.html) and [contact force API](https://mujoco.readthedocs.io/en/3.5.0/APIreference/APIfunctions.html#mj-contactforce).

## Verified local checks

- Native CLI installation, per-joint JSON and cross-XML inspection ran against the pinned checkout. A five-simulated-second unassisted rollout passed finite-state and contact checks; this is **not** a standing test.
- Six automated tests cover dimensions/addresses, cross-XML structure, asymmetric torque bounds and reset, push duration/effect, contact forces, and CLI output/error handling.
- Native OpenGL rendering showed robot geoms; a bounded `mjpython` passive-viewer smoke opened and synchronized the viewer, then exercised pause/run/reset through the key callback. A full manual interaction session was not required for this check.
