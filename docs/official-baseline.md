# Official G1 baseline: CPU actor contract

**Hypothesis.** The exact bundled 29-actuator velocity ONNX loads with CPU ONNX Runtime, matches the declared ordered I/O, and returns finite and repeatable actions that respond to a change in each input term. This is the first gate of Milestone 4, not a locomotion test.

**Provenance.** Unitree RL MJLab revision `1425b15f73bd4095f0df53709d7c389c3eb9e790`, `deploy/robots/g1/config/policy/velocity/v0/exported/policy.onnx`, SHA-256 `2a66ca6336eadb3c0b34b557763f3e06d01ff8fcf6260dd4cedbd69d6093fc28`. Retain the checkout's upstream license. No project checkpoint or vendor weights are checked into this repo.

**Protocol.** `humanoid policy-check` reads the pinned file once and verifies its checksum before creating a CPU-only session. It asserts float32 `obs[1,98]` and `actions[1,29]`, seven metadata terms in order, the `twist` command and all 29 ordered joint names. The two synthetic references are upright zero-command (`gravity = [0, 0, -1]`, zero phase) and upright forward (`command = [0.5, 0, 0]`, `phase = [0, 1]`). Other inputs are zero. Seven probes each replace a single term of the forward vector. Each input is evaluated twice within the same session; each single-term probe must change at least one action by more than `1e-5` relative to forward. No extra normalization or action scale is applied.

**Evidence (November 25, 2026).** On macOS ARM64, CPU ONNX Runtime 1.32.0 returned finite, exactly repeatable actions for all nine vectors. The maximum absolute action change by term was:

| Gyro | Gravity | Command | Phase | Joint position | Joint velocity | Previous action |
| --- | --- | --- | --- | --- | --- | --- |
| 0.157988 | 0.899491 | 1.074202 | 0.954461 | 0.888524 | 0.065566 | 0.305142 |

**Limits and next gate.** These synthetic vectors verify a callable actor, not observation assembly, actuator mapping in a compiled scene, normalization parity against Torch, or gait quality. Do not apply these outputs to the raw torque preview. Next, capture the full-precision resolved task and a short reference trace with the actor in the original flat-task environment, documenting any evaluation overrides, before adapting it to native MuJoCo. GPU execution or paid provisioning still requires explicit approval.
