# M8: Offline G1 playback

**Hypothesis.** The accepted M6 actor can run from a portable bundle using only native MuJoCo and CPU ONNX Runtime. A fresh installation should complete the scripted stand/push/walk/stop smoke and 60 s standing offline, keep the frozen M6 scores, and achieve individual-inference p95 under 20 ms on the target Mac.

## Prepare the bundle

Download the [V1 playback archive](https://huggingface.co/0xMattia/g1-flat-locomotion) from the repo root. It already contains the accepted ONNX and the exact nominal scene, so there's no need to fetch the raw model or install the training stack.

```sh
uv sync --locked --extra policy
release=artifacts/g1-demo/hf-v1
archive="$release/g1-playback-v1.tar.gz"
mkdir -p "$release"
curl --fail --location --output "$archive" \
  https://huggingface.co/0xMattia/g1-flat-locomotion/resolve/f64fc6467aecef4e71c42b547b7bdfb757bd3c0c/g1-playback-v1.tar.gz &&
  printf '%s  %s\n' fffcc25cbf0e8770bd5fdda0bb5f789efcf17b817bb949f034b14c7f5ab0cc25 "$archive" | shasum -a 256 -c - &&
  tar -xkzf "$archive" -C "$release"
bundle="$release/v1"
digest=cdd0edb7403942354687d44d2cd83b1b57ad8550f1bc33ddf1b875db25e580b7
```

Continue only if the checksum and extraction succeed. `policy-demo` checks the manifest against the expected digest, verifies each file, and checks two-second native parity with Unitree before loading the final actor. Unitree does not control the demo. After installation, replay needs neither `third_party/` nor a network connection.

If you already have the original [accepted actor](../experiments/g1_m6_acceptance.json), [pinned Unitree ONNX](official-baseline.md#cpu-actor-contract) and exact [nominal reference capture](official-baseline.md#upstream-flat-task-reference), `uv run --offline --locked --extra policy humanoid policy-pack artifacts/g1-demo/v1` assembles the same directory and prints the expected manifest digest. Don't substitute the raw preview or a different reference capture.

## Run the demo

On macOS, run the viewer with `mjpython`. It opens paused at zero twist:

```sh
uv run --offline --locked --extra policy mjpython -m humanoid_learning policy-demo \
  "$bundle" --bundle-sha256 "$digest" --viewer --seconds 20
```

| Key | Action |
| --- | --- |
| **Space** / **6** | Run/pause or reset to the pinned standing start. Reset also clears pending inputs, previous action and the episode clock. |
| **Enter** / **Return** | Command zero twist without resetting. |
| **↑** / **↓** | Forward +0.50 / reverse −0.25 m/s. |
| **←** / **→** | Sidestep left +0.25 / right −0.25 m/s. |
| `-` / `=` | Turn left +0.50 / right −0.50 rad/s. |
| **9** | Queue a 30 N world +X pelvis CoM push for exactly 0.10 s; no stacked pushes. |

Click the 3D view before driving. In the pinned passive viewer these controls avoid MuJoCo's rendering and geom-group shortcuts; the old letter keys and `0` control MuJoCo only. Live command, measured velocity, height, push and pause state print to the launching terminal. Direction commands stay active until replaced or until you press Enter. Input changes take effect at the next 50 Hz policy tick; physics and phase clocks never restart on a command change. The viewer pauses at the requested duration or at the 70° tilt/0.50 m height fall limit. If macOS prompts to restore a previous MuJoCo window after a crash, dismiss the restore prompt before retrying.

For programmatic playback, schedule one-axis twists and pushes at 20 ms boundaries from zero. A command stays active until replaced; use three zeros to stop. Supported input bounds are forward −0.25 to +0.75 m/s, lateral ±0.25 m/s, and yaw ±0.50 rad/s. These are input bounds, not tracking guarantees. Push heading is in degrees counterclockwise from world +X.

```sh
uv run --offline --locked --extra policy humanoid policy-demo \
  "$bundle" --bundle-sha256 "$digest" --seconds 20 \
  --push-at 5 54 --command-at 8 0.5 0 0 --command-at 14 0 0 0 \
  --csv artifacts/g1-demo/telemetry.csv
```

JSON includes bundle and actor digests, reference parity, event schedule, fall or duration status, peak actuator force, and inference times. Headless playback exits 1 on a fall, numerical failure, or p95 ≥20 ms. CSV logs post-step samples each policy tick (and a terminal partial tick after a fall), with command and measured base-frame velocities. A row reports the command and push used for the step ending at that time. Add `--video NEW.mp4` for 25 fps capture with a working MuJoCo OpenGL context and `ffmpeg` with `libx264` on `PATH`. Files aren't overwritten. Python callers can use `open_demo` in `humanoid_learning.demo` and drive `queue_command`, `queue_push`, `step` and `telemetry` on the returned run.

## Acceptance and limits

**November 28, 2026 (Apple M5 Pro, macOS ARM64).** The wheel installed in a clean environment from the offline cache. Its demo ran with network denied and working directory outside the checkout: the 20 s script (`artifacts/g1-demo/final-playback.json`) completed with 1,000 actor calls, one push, 4.18° peak tilt and 0.779 m minimum pelvis height; CSV matched the source checkout byte-for-byte. A separate 60 s standing trial (`artifacts/g1-demo/final-stand.json`) completed with 3,000 calls. Inference p95 was about 0.027 ms and 0.034 ms respectively, including checked ONNX calls but excluding observation assembly, physics and rendering. The 100-case M6 gate rerun with the packed actor reproduced the accepted report byte-for-byte. `mjpython` opened the actual native viewer and exercised walk, push, stand and reset through its queued key handler.

**Viewer controls follow-up.** The hypothesis was that remapping input would leave scene settings unchanged without affecting playback. A native macOS key-event smoke (`artifacts/g1-demo/native-controls-smoke.json`) verified every new binding with the passive viewer's panels closed: render flags, visibility groups and camera mode stayed unchanged. As a positive check, `W` toggled wireframe and `0` toggled geom group 0 without queuing a robot command. The 20 s headless script still produced byte-identical CSV. This tests key routing, not recovery from arbitrary interactive transitions or edits in the MuJoCo panels.

The 20 s scripted replay (`artifacts/g1-demo/stand-push-walk-stop.mp4`) uses the exact [M6 checkpoint](../experiments/g1_m6_acceptance.json) and script above with `--video`; rendering did not change any CSV sample. SHA-256: `10a792a48e34742c8e9cdd51f34d2325b7ac2792dc81853e4a52a3a09b9fd714`. This demo is not a new acceptance suite for arbitrary command transitions. Keep the [frozen nominal scores](commands.md#unified-policy-passes-the-frozen-m6-gate) and [stress results](robustness.md#results) separate from interactive observations.

## Release contents

- The [Hugging Face release](https://huggingface.co/0xMattia/g1-flat-locomotion/tree/main) contains the standalone ONNX, model card and inference-only archive. The archive retains Unitree's original `LICENCE`; it does not ship training checkpoints, optimizer state or logs.
- Source wheel and sdist build with `uv build --offline`; neither includes the playback binaries. Transfer a verified playback directory with its manifest to run from a source install or wheel.

**Release check (November 28, 2026).** A fresh source checkout on Apple Silicon, with no `third_party/` directory, downloaded both files without logging in. The standalone ONNX matched the bundled actor byte-for-byte. The downloaded archive passed its checksum and startup parity checks, and the 20 s headless example completed all 1,000 policy ticks with one push and no fall. This checks installation and replay on the tested Mac, not new environments or platforms.
