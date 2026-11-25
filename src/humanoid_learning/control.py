"""Independent joint PD for the pinned G1 torque preview."""

import numpy as np
from numpy.typing import NDArray

from .simulation import Simulation

_GAINS_5020 = (14.25062309787429, 0.907222843292423)
_GAINS_7520_14 = (40.17923863450712, 2.557889775413375)
_GAINS_7520_22 = (99.09842777666111, 6.308801853496639)
_GAINS_4010 = (16.77832748089279, 1.06814150219)
_GAINS_LINKAGE = (2 * _GAINS_5020[0], 2 * _GAINS_5020[1])

_LIMB_GAINS = {
    "hip_pitch": _GAINS_7520_14,
    "hip_roll": _GAINS_7520_22,
    "hip_yaw": _GAINS_7520_14,
    "knee": _GAINS_7520_22,
    "ankle_pitch": _GAINS_LINKAGE,
    "ankle_roll": _GAINS_LINKAGE,
    "shoulder_pitch": _GAINS_5020,
    "shoulder_roll": _GAINS_5020,
    "shoulder_yaw": _GAINS_5020,
    "elbow": _GAINS_5020,
    "wrist_roll": _GAINS_5020,
    "wrist_pitch": _GAINS_4010,
    "wrist_yaw": _GAINS_4010,
}
_JOINT_GAINS = {
    f"{side}_{limb}_joint": gains
    for side in ("left", "right")
    for limb, gains in _LIMB_GAINS.items()
} | {
    "waist_yaw_joint": _GAINS_7520_14,
    "waist_roll_joint": _GAINS_LINKAGE,
    "waist_pitch_joint": _GAINS_LINKAGE,
}
_HOME_TARGETS = {
    f"{side}_{limb}_joint": target
    for side in ("left", "right")
    for limb, target in {
        "hip_pitch": -0.10, "knee": 0.30, "ankle_pitch": -0.20,
        "shoulder_pitch": 0.35, "elbow": 0.87,
    }.items()
} | {"left_shoulder_roll_joint": 0.18, "right_shoulder_roll_joint": -0.18}


class NominalJointPD:
    """Resolve the fixed home targets and gains by joint name, not array order."""

    def __init__(self, simulation: Simulation) -> None:
        self.simulation = simulation
        model = simulation.model
        self.names = tuple(simulation.motors)
        if set(self.names) != _JOINT_GAINS.keys():
            raise ValueError("Nominal PD requires the pinned G1 hinge names.")
        joint_ids = [model.joint(name).id for name in self.names]
        self.qpos_addresses = model.jnt_qposadr[joint_ids]
        self.dof_addresses = model.jnt_dofadr[joint_ids]
        self.motor_ids = np.array([simulation.motors[name] for name in self.names])
        self.targets = np.array([_HOME_TARGETS.get(name, 0.0) for name in self.names])
        self.kp, self.kd = np.array([_JOINT_GAINS[name] for name in self.names]).T
        self.lower, self.upper = model.actuator_ctrlrange[self.motor_ids].T
        joint_lower, joint_upper = model.jnt_range[joint_ids].T
        if not np.all((joint_lower <= self.targets) & (self.targets <= joint_upper)):
            raise ValueError("Nominal PD target outside the preview joint range.")

    def reset_home(self) -> None:
        """Reset dynamics and set only hinge positions, retaining the free preview root."""
        self.simulation.reset(joint_positions_rad=dict(zip(self.names, self.targets.tolist())))

    def position_error(self) -> NDArray[np.float64]:
        return self.targets - self.simulation.data.qpos[self.qpos_addresses]

    def apply(self) -> int:
        """Apply one bounded torque sample and return the number of clipped motors."""
        data = self.simulation.data
        torque = self.kp * self.position_error() - self.kd * data.qvel[self.dof_addresses]
        bounded = np.clip(torque, self.lower, self.upper)
        data.ctrl[self.motor_ids] = bounded
        return int(np.count_nonzero(torque != bounded))

    def describe(self) -> dict[str, object]:
        return {
            name: {
                "target_rad": float(self.targets[index]),
                "kp_nm_per_rad": float(self.kp[index]),
                "kd_nm_s_per_rad": float(self.kd[index]),
                "ctrl_range_nm": [float(self.lower[index]), float(self.upper[index])],
                "qpos_address": int(self.qpos_addresses[index]),
                "qvel_address": int(self.dof_addresses[index]),
                "ctrl_index": int(self.motor_ids[index]),
            }
            for index, name in enumerate(self.names)
        }
