# Milestone 1: The G1 model and what the preview measures

Use the 29-actuator, no-articulated-hand G1 from [Unitree RL MJLab, `1425b15`](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/1425b15f73bd4095f0df53709d7c389c3eb9e790/src/assets/robots/unitree_g1). It matches the `Unitree-G1-Flat` baseline's anatomy and 29-action policy output. The alternate 23-actuator model would reduce action dimensionality but would change the actor, motor mapping and joint mobility. A Menagerie variant or an Isaac USD is a different model, not a substitution. The project does not mirror upstream XML/meshes in Git or alter their physical parameters.

## What was verified

Compiled on macOS ARM64 with native MuJoCo 3.5.0; the resolved task was also constructed in a **separate** temporary upstream CPU environment (not the local CLI's dependency set).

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

This is evidence **against using the preview as the local inference model**, not a blocker to building it. For policy work, export the resolved training scene and assert the equivalence gates in [architecture](architecture.md#risks-and-gates). Retain the asset variant, solver settings, reset state, and all collision/actuation changes with the policy. Specify which randomized world parameters are disabled or exported for each parity case.

## Coordinates, joints and force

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
