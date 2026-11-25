"""Step an unassisted floating-base G1 with optional diagnostic inputs."""

from collections.abc import Mapping, Sequence
from math import isfinite

import mujoco
import numpy as np

from .model import BASE_BODY, motor_map


class Simulation:
    """Own the mutable MuJoCo data for one preview model."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.motors = motor_map(model)
        self.pelvis_id = model.body(BASE_BODY).id
        self.data = mujoco.MjData(model)
        self.reset()

    def reset(self, *, joint_positions_rad: Mapping[str, float] | None = None) -> None:
        """Restore raw MJCF state with optional named hinge positions."""
        positions = {}
        for name, position in (joint_positions_rad or {}).items():
            if name not in self.motors or not isfinite(position):
                raise ValueError(f"Invalid initial hinge position for {name!r}.")
            joint_id = self.model.joint(name).id
            lower, upper = self.model.jnt_range[joint_id]
            if self.model.jnt_limited[joint_id] and not lower <= position <= upper:
                raise ValueError(f"Initial position for {name!r} is outside its range.")
            positions[int(self.model.jnt_qposadr[joint_id])] = position
        self._push_steps = 0
        self._push_force = np.zeros(3)
        mujoco.mj_resetData(self.model, self.data)
        for address, position in positions.items():
            self.data.qpos[address] = position
        mujoco.mj_forward(self.model, self.data)

    def set_joint_torque(self, joint: str, torque_nm: float) -> None:
        """Set an individual direct motor control, rejecting values outside its limits."""
        if joint not in self.motors:
            raise ValueError(f"Unknown actuated joint: {joint!r} (see `humanoid inspect`).")
        motor_id = self.motors[joint]
        lower, upper = self.model.actuator_ctrlrange[motor_id]
        if not isfinite(torque_nm) or not lower <= torque_nm <= upper:
            raise ValueError(f"Torque for {joint} must be in [{lower:g}, {upper:g}] N·m.")
        self.data.ctrl[motor_id] = torque_nm

    def push_pelvis(self, force_world_n: Sequence[float], steps: int) -> None:
        """Schedule a constant world-frame force at the pelvis CoM for upcoming steps."""
        force = np.asarray(force_world_n, dtype=float)
        if steps < 1 or force.shape != (3,) or not np.isfinite(force).all():
            raise ValueError("A push needs three finite world-frame forces and a positive step count.")
        self._push_force = force.copy()
        self._push_steps = steps

    def step(self) -> None:
        """Advance one physics step and detect solver warnings or invalid state."""
        previous_time = self.data.time
        if self._push_steps:
            self.data.xfrc_applied[self.pelvis_id, :3] = self._push_force
        mujoco.mj_step(self.model, self.data)
        if self._push_steps:
            self._push_steps -= 1
            if not self._push_steps:
                self.data.xfrc_applied[self.pelvis_id, :3] = 0.0
        if (
            self.data.time <= previous_time
            or self.data.warning.number.any()
            or not np.isfinite(self.data.qpos).all()
            or not np.isfinite(self.data.qvel).all()
        ):
            raise RuntimeError(f"MuJoCo warning or invalid state at t={self.data.time:g} s.")

    def snapshot(self, joint: str | None = None) -> dict[str, object]:
        """Read current state and the force solution at the sampled pose and controls."""
        if joint is not None and joint not in self.motors:
            raise ValueError(f"Unknown actuated joint: {joint!r} (see `humanoid inspect`).")
        mujoco.mj_forward(self.model, self.data)
        joints = {}
        for name, motor_id in self.motors.items():
            if joint is not None and name != joint:
                continue
            joint_id = self.model.joint(name).id
            qpos_address = self.model.jnt_qposadr[joint_id]
            dof_address = self.model.jnt_dofadr[joint_id]
            joints[name] = {
                "position_rad": float(self.data.qpos[qpos_address]),
                "velocity_rad_s": float(self.data.qvel[dof_address]),
                "ctrl_nm": float(self.data.ctrl[motor_id]),
                "total_actuator_torque_nm": float(self.data.qfrc_actuator[dof_address]),
            }
        return {
            "time_s": self.data.time,
            "base_position_world_m": self.data.qpos[:3].tolist(),
            "base_quaternion_wxyz": self.data.qpos[3:7].tolist(),
            "robot_com_world_m": self.data.subtree_com[self.pelvis_id].tolist(),
            "joints": joints,
            "contacts": self._contacts(),
        }

    def _contacts(self) -> list[dict[str, object]]:
        contacts = []
        wrench = np.zeros(6)
        for contact_id in range(self.data.ncon):
            contact = self.data.contact[contact_id]
            mujoco.mj_contactForce(self.model, self.data, contact_id, wrench)
            geom_ids = contact.geom.tolist()
            body_ids = [int(self.model.geom_bodyid[geom_id]) for geom_id in geom_ids]
            contacts.append(
                {
                    "geom_ids": geom_ids,
                    "geom_names": [self.model.geom(geom_id).name or None for geom_id in geom_ids],
                    "body_names": [self.model.body(body_id).name for body_id in body_ids],
                    "position_world_m": contact.pos.tolist(),
                    "normal_world": contact.frame[:3].tolist(),
                    "distance_m": float(contact.dist),
                    "has_solver_constraint": contact.efc_address >= 0,
                    "force_contact_n": wrench[:3].tolist(),
                    "torque_contact_nm": wrench[3:].tolist(),
                }
            )
        return contacts
