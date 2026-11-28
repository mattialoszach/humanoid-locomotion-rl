"""Optional real-time MP4 capture without adding a video dependency to playback."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from shutil import which
from subprocess import PIPE, Popen

import mujoco
import numpy as np

from .demo import DemoRun
from .native_policy import PHYSICS_DT

FPS = 25
FRAME_STEPS = round(1 / (FPS * PHYSICS_DT))
WIDTH, HEIGHT = 640, 480


@contextmanager
def record_video(run: DemoRun, output: Path) -> Iterator[Callable[[], None]]:
    if output.suffix.lower() != ".mp4" or output.exists() or output.is_symlink():
        raise ValueError("Video destination must be a new .mp4 file.")
    encoder = which("ffmpeg")
    if encoder is None:
        raise ValueError("--video requires an ffmpeg executable on PATH with libx264 support.")
    model = run.model
    render_data = mujoco.MjData(model)
    fields = mujoco.mjtState.mjSTATE_PHYSICS
    state = np.empty(mujoco.mj_stateSize(model, fields))
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = run.pelvis_id
    camera.distance, camera.azimuth, camera.elevation = 2.7, 125, -14
    command = [encoder, "-n", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer, Popen(command, stdin=PIPE) as process:
        stream = process.stdin
        assert stream is not None

        def capture() -> None:
            if run.substep % FRAME_STEPS == 0:
                mujoco.mj_getState(model, run.data, state, fields)
                mujoco.mj_setState(model, render_data, state, fields)
                mujoco.mj_forward(model, render_data)
                renderer.update_scene(render_data, camera)
                stream.write(renderer.render().tobytes())

        try:
            yield capture
        finally:
            stream.close()
        if process.wait() != 0:
            raise RuntimeError("FFmpeg could not encode the playback video.")
