"""Interactive front end; imports the GUI only when explicitly requested."""

from collections.abc import Callable
from queue import Empty, SimpleQueue
from time import monotonic, sleep
from typing import Protocol

from mujoco import MjData, MjModel, mjtCamera, viewer

FRAME_INTERVAL = 1 / 60
MAX_CATCHUP_S = 0.1


class ViewerState(Protocol):
    model: MjModel
    data: MjData
    pelvis_id: int


def launch_viewer(
    simulation: ViewerState, reset: Callable[[], None], step: Callable[[], None], *,
    finished: Callable[[], bool] | None = None,
    on_key: Callable[[int], None] | None = None,
    on_frame: Callable[[bool], None] | None = None,
) -> None:
    """Pace independent physics steps and handle viewer input on the simulation thread."""
    keys: SimpleQueue[int] = SimpleQueue()
    paused = True
    accumulator = 0.0
    physics_dt = simulation.model.opt.timestep
    bounded = finished is not None
    with viewer.launch_passive(
        simulation.model, simulation.data, key_callback=keys.put,
        show_left_ui=not bounded, show_right_ui=not bounded,
    ) as handle:
        with handle.lock():
            handle.cam.lookat[:] = simulation.data.xpos[simulation.pelvis_id]
            handle.cam.distance = 2.5
            handle.cam.azimuth = 130
            handle.cam.elevation = -15
            if bounded:
                handle.cam.type = mjtCamera.mjCAMERA_TRACKING
                handle.cam.trackbodyid = simulation.pelvis_id
        previous_time = monotonic()
        while handle.is_running():
            frame_start = monotonic()
            elapsed = frame_start - previous_time
            previous_time = frame_start
            with handle.lock():
                while True:
                    try:
                        key = keys.get_nowait()
                    except Empty:
                        break
                    if key == ord(" "):
                        paused = not paused or (finished is not None and finished())
                        accumulator = 0.0
                        elapsed = 0.0
                    elif key == ord("R"):
                        reset()
                        paused = True
                        accumulator = 0.0
                    elif on_key is not None:
                        on_key(key)

                if not paused:
                    accumulator = min(accumulator + elapsed, MAX_CATCHUP_S)
                    while accumulator >= physics_dt:
                        step()
                        accumulator -= physics_dt
                        if finished is not None and finished():
                            paused = True
                            accumulator = 0.0
                            break
            handle.sync()
            if on_frame is not None:
                on_frame(paused)
            sleep(max(0.0, FRAME_INTERVAL - (monotonic() - frame_start)))
