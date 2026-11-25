"""Interactive front end; imports the GUI only when explicitly requested."""

from collections.abc import Callable
from queue import Empty, SimpleQueue
from time import monotonic, sleep

from mujoco import viewer

from .simulation import Simulation

FRAME_INTERVAL = 1 / 60
MAX_CATCHUP_S = 0.1


def launch_viewer(simulation: Simulation, reset: Callable[[], None], step: Callable[[], None]) -> None:
    """Pace independent physics steps and handle viewer input on the simulation thread."""
    keys: SimpleQueue[int] = SimpleQueue()
    paused = True
    accumulator = 0.0
    physics_dt = simulation.model.opt.timestep
    with viewer.launch_passive(simulation.model, simulation.data, key_callback=keys.put) as handle:
        with handle.lock():
            handle.cam.lookat[:] = simulation.data.xpos[simulation.pelvis_id]
            handle.cam.distance = 2.5
            handle.cam.azimuth = 130
            handle.cam.elevation = -15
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
                        paused = not paused
                        accumulator = 0.0
                        elapsed = 0.0
                    elif key == ord("R"):
                        reset()
                        paused = True
                        accumulator = 0.0

                if not paused:
                    accumulator = min(accumulator + elapsed, MAX_CATCHUP_S)
                    while accumulator >= physics_dt:
                        step()
                        accumulator -= physics_dt
            handle.sync()
            sleep(max(0.0, FRAME_INTERVAL - (monotonic() - frame_start)))
