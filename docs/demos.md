# Final policy replays

These four clips are actual runs of the [accepted actor](../experiments/g1_m6_acceptance.json) on the same nominal flat scene, not recordings from different checkpoints. The question was whether one actor could show all four behaviors from the same standing reset without falling. Each playback reached its requested duration on CPU. The clips are illustrations, not substitutes for the [held-out scores](commands.md#unified-policy-passes-the-frozen-m6-gate).

| Clip | Input schedule (simulated seconds) | Duration | Peak tilt |
| --- | --- | ---: | ---: |
| [Walk, stop, restart](media/g1-final-forward-stop.gif) | +0.50 m/s forward at 0.80 and 6.40 s; zero twist at 4.60 and 9.00 s | 11 s | 4.99° |
| [Sidestep](media/g1-final-sidestep.gif) | +0.25 m/s left at 0.80 s; zero twist at 6.20 s | 9 s | 3.38° |
| [Turn in place](media/g1-final-turn.gif) | +0.50 rad/s left at 0.80 s; zero twist at 6.20 s | 9 s | 2.30° |
| [Push recovery](media/g1-final-push.gif) | Zero twist throughout; 30 N pelvis push for 0.10 s starting at 2.00 s | 6 s | 1.71° |

The push starts at 2.00 s at a heading of 54° counterclockwise from world +X. The push caption stays visible past release so it can be read at 10 fps. The other captions show the commanded twist, not measured velocity.

## Record the same scenarios

From the repo root, [set up the V1 playback bundle](local-inference.md#prepare-the-bundle) at `artifacts/g1-demo/v1`. Install `ffmpeg` with `libx264` and use a working MuJoCo OpenGL context. The commands write unedited 25 fps MP4s plus simulation reports and telemetry. The README GIFs use those same frames resampled to 360 × 270 at 10 fps, with titles and input captions added.

```sh
bundle=artifacts/g1-demo/v1
digest=cdd0edb7403942354687d44d2cd83b1b57ad8550f1bc33ddf1b875db25e580b7
out=$(mktemp -d artifacts/g1-demo/public-media.XXXXXX)

record() {
  name=$1; shift
  uv run --offline --locked --extra policy humanoid policy-demo \
    "$bundle" --bundle-sha256 "$digest" \
    --video "$out/$name.mp4" --csv "$out/$name.csv" "$@" > "$out/$name.json"
}

record forward-stop --seconds 11 --command-at 0.8 0.5 0 0 \
  --command-at 4.6 0 0 0 --command-at 6.4 0.5 0 0 --command-at 9 0 0 0
record sidestep --seconds 9 --command-at 0.8 0 0.25 0 --command-at 6.2 0 0 0
record turn --seconds 9 --command-at 0.8 0 0 0.5 --command-at 6.2 0 0 0
record push --seconds 6 --push-at 2 54
```

| GIF | SHA-256 |
| --- | --- |
| `g1-final-forward-stop.gif` | `3e5bf3b707f09423e23d971fe566e51488fea9a8a7decd78b7ac8c12b7a18cc9` |
| `g1-final-sidestep.gif` | `c8b88b07cbcc344ece0f2992a659399d75341ca7d14f70d35262aafbc906de7a` |
| `g1-final-turn.gif` | `108183c662b3553f441f36bdbfc89c16b4a91feeda0758d7f61ea5c41b762004` |
| `g1-final-push.gif` | `0a2ebd715c41802413c8e5966544996a7b32f18cbabdd5125e425ed009a23f8b` |

Robot model assets come from [Unitree RL MJLab's pinned checkout](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/1425b15f73bd4095f0df53709d7c389c3eb9e790), under its [original license](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/1425b15f73bd4095f0df53709d7c389c3eb9e790/LICENCE).
