"""Collect resolved force, joint, and contact diagnostics for paired M7 trials."""

import mujoco
import numpy as np
from numpy.typing import NDArray

from humanoid_learning.native_policy import DECIMATION, PHYSICS_DT, NativePolicyRun

LIMIT_TOL = 1e-6


def foot_colliders(model: mujoco.MjModel) -> dict[int, str]:
    return {model.geom(f"robot/{side}_foot{number}_collision").id: side
            for side in ("left", "right") for number in range(1, 8)}


class PhysicsAudit:
    def __init__(self, run: NativePolicyRun) -> None:
        model = run.model
        self.run = run
        self.terrain = model.geom("terrain").id
        self.feet = foot_colliders(model)
        if (model.body_dofnum[model.geom_bodyid[self.terrain]] != 0 or model.npair != 0
                or not np.all(model.actuator_forcelimited) or np.any(model.actuator_ctrllimited)
                or not np.all(model.actuator_gear == (1, 0, 0, 0, 0, 0))
                or not np.all(model.jnt_limited[1:])):
            raise ValueError("Unexpected terrain, contact pairs, force limits, or actuator semantics.")
        self.force_limits = model.actuator_forcerange.copy()
        self.joint_limits = model.jnt_range[1:].copy()
        self.force = np.empty((run.substep_limit, 29))
        self.velocity = np.empty_like(self.force)
        self.joints = np.empty_like(self.force)
        self.steps = 0
        self.slip: list[float] = []
        self.non_foot_samples = 0
        self.jacobian = np.empty((3, model.nv))

    def sample(self, pre_step_velocity: NDArray[np.float64] | None) -> None:
        data, model = self.run.data, self.run.model
        self.force[self.steps] = data.actuator_force
        self.velocity[self.steps] = data.actuator_velocity
        self.joints[self.steps] = data.qpos[7:]
        self.steps += 1
        if pre_step_velocity is None:
            return
        contacts: dict[str, mujoco.MjContact] = {}
        non_foot = False
        for contact in data.contact:
            if contact.efc_address < 0 or self.terrain not in contact.geom:
                continue
            geom = contact.geom[1] if contact.geom[0] == self.terrain else contact.geom[0]
            side = self.feet.get(geom)
            if side is None:
                non_foot = True
            elif side not in contacts or contact.dist < contacts[side].dist:
                contacts[side] = contact
        self.non_foot_samples += non_foot
        for contact in contacts.values():
            geom = contact.geom[1] if contact.geom[0] == self.terrain else contact.geom[0]
            mujoco.mj_jac(model, data, self.jacobian, None, contact.pos, model.geom_bodyid[geom])
            self.slip.append(float(np.linalg.norm(self.jacobian[:2] @ pre_step_velocity)))

    def report(self) -> dict[str, int | float | bool | None]:
        force, velocity, joints = (array[:self.steps] for array in (self.force, self.velocity, self.joints))
        finite = all(np.isfinite(array).all() for array in (force, velocity, joints, self.slip))
        force_excess = np.maximum(self.force_limits[:, 0] - force, force - self.force_limits[:, 1])
        joint_excess = np.maximum(self.joint_limits[:, 0] - joints, joints - self.joint_limits[:, 1])
        return {
            "finite": finite, "physics_steps": self.steps, "actuator_samples": force.size,
            "force_violations": int((force_excess > LIMIT_TOL).sum()),
            "saturated_samples": int((force_excess >= -LIMIT_TOL).sum()),
            "joint_limit_samples": int((joint_excess > LIMIT_TOL).sum()),
            "max_joint_limit_excess_rad": max(0.0, float(joint_excess.max(initial=0))) if finite else None,
            "work_magnitude_j": float(np.abs(force * velocity).sum()) * PHYSICS_DT if finite else None,
            "foot_contact_samples": len(self.slip),
            "mean_foot_contact_slip_mps": float(np.mean(self.slip)) if finite and self.slip else None,
            "non_foot_ground_samples": self.non_foot_samples,
        }


def velocity_before_audit_sample(run: NativePolicyRun) -> NDArray[np.float64] | None:
    return run.data.qvel.copy() if (run.substep + 1) % DECIMATION == 0 else None
