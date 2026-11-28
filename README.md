# Teaching a Unitree G1 to walk

I wanted to see if I could get a simulated G1 to do more than walk in a straight line. The tricky part turned out to be getting it to stop, stand still, and start again without giving up the gait it had already learned. The final version uses one policy for all 29 joints. I trained the walking policy on a RunPod GPU and ran the final tests on my Mac's CPU.

[Download the final policy on Hugging Face](https://huggingface.co/0xMattia/g1-flat-locomotion) · [Run it locally](#try-it-on-your-cpu) · [See the evaluation results](#how-it-did)

## What it looks like

| Walk, stop, restart | Sidestep |
| --- | --- |
| ![The G1 walks forward, stops, then starts again](docs/media/g1-final-forward-stop.gif) | ![The G1 steps left and returns to standing](docs/media/g1-final-sidestep.gif) |
| **Turn in place** | **Recover from a push** |
| ![The G1 turns left and comes to a stop](docs/media/g1-final-turn.gif) | ![A short push disturbs the standing G1, which stays upright](docs/media/g1-final-push.gif) |

Same policy and flat scene in all four clips. The labels show what I asked the robot to do, not its measured speed. [Replay commands and checksums](docs/demos.md)

## From falling over to walking

![Nine training snapshots from early falls to steady forward walking, with the Unitree benchmark at bottom right](docs/media/g1-learning-progress.gif)

The grid starts at the first PPO update and ends with the first checkpoint that passed my walking tests, at 6,256 updates (bottom center). Each panel gets the same +0.75 m/s command and freezes if the robot falls. The bottom-right panel is Unitree's policy for comparison. This is the walking stage, not the final controller above. [Checkpoint notes](docs/official-baseline.md#learning-progress-replay)

## How I trained it

1. **Walking.** I started from scratch with RSL-RL PPO on Unitree RL MJLab's `Unitree-G1-Flat` task. The first run used MuJoCo Warp on one RTX PRO 4500 Blackwell, 512 parallel worlds, 24 steps per rollout and seed 42. A forward-focused curriculum and restoring PPO's saved adaptive learning rate on resume got the policy through the walking tests.
2. **Standing and stopping.** The first walker wasn't good at doing nothing. I added more zero-speed practice to teach standing, then worked on moving-to-zero transitions and tested whether the policy could start walking again after a stop.
3. **More directions.** I used rollouts from earlier checkpoints of this project to teach reverse and sideways motion on CPU without losing the forward behavior. I fit a small yaw-rate feedback term into the same network for turns. The final ONNX still has one action head; it doesn't switch between controllers. Unitree's actor was only a benchmark, not a teacher.

The policy takes a 98-value observation and produces 29 actions that are scaled into joint position targets. It runs at 50 Hz, with four MuJoCo steps per policy tick. [Training setup and runs](docs/runpod.md) · [Standing experiments](docs/standing.md) · [Command experiments](docs/commands.md)

## How it did

The final checkpoint passed **100/100 held-out nominal episodes**: 20 each for standing, forward, reverse, lateral and turning. In separate tests it stood for 60 seconds, recovered from 40/40 standing pushes across two heading sets, and passed 18/18 forward stops, 18/18 restarts, 3/3 reverse stops, 6/6 lateral stops and 6/6 turns.

It didn't handle every change to the simulator. In an [800-trial stress sweep](docs/robustness.md#results), reverse and sideways stops were less reliable when I changed mass, actuator gains or sensor calibration. All results are for flat-ground simulation. There was no rough-terrain or hardware testing.

[Scoring protocol and results](docs/commands.md#unified-policy-passes-the-frozen-m6-gate) · [Accepted checkpoint and hashes](experiments/g1_m6_acceptance.json)

## Try it on your CPU

Install [uv](https://docs.astral.sh/uv/), then follow the [playback setup](docs/local-inference.md#prepare-the-bundle) to download and verify the Hugging Face archive. It contains the exact scene needed by the policy. You don't need a GPU, a RunPod account or the training stack.

On macOS, the [keyboard demo](docs/local-inference.md#run-the-demo) uses `mjpython`. Press **Space** to start, use the arrow keys to move, and press **Enter** to stand. There's also a headless mode for scripted commands, telemetry and recording.

The [raw MuJoCo preview](docs/g1-model.md#raw-preview-setup) is a separate torque-controlled sandbox for inspecting joints and contacts. It won't run the final actor. For the original Unitree policy or the earlier walking checkpoint, see the [benchmark guide](docs/official-baseline.md#replay-the-benchmarks).

## Repo notes

- `src/` holds native MuJoCo playback, inspection and evaluation. `remote/` holds the training launchers and environment pins, and `experiments/` holds the evaluation scripts and acceptance manifest.
- [Architecture](docs/architecture.md) · [Model and actuator details](docs/g1-model.md) · [Local tests](docs/g1-model.md#raw-preview-setup)
- Training checkpoints, local reports and vendor assets aren't checked into Git. Paths under `artifacts/` in the experiment notes refer to local records. The playback archive retains the [original Unitree license](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/1425b15f73bd4095f0df53709d7c389c3eb9e790/LICENCE) for the upstream components.
