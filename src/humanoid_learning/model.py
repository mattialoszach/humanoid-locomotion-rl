"""Load and inspect the pinned Unitree G1 preview and raw training models."""

from hashlib import sha256
from pathlib import Path

import mujoco
import numpy as np

DEFAULT_ASSET_DIR = Path("third_party/unitree_rl_mjlab/src/assets/robots/unitree_g1/xmls")
PREVIEW_XML = "scene_g1.xml"
PREVIEW_SHA256 = "f96a137240a2ed248e115fb6e5253959a54cc23216188ac538456d2ac179b6fd"
TRAINING_XML = "g1.xml"
BASE_BODY = "pelvis"
ACTUATED_JOINTS = 29


def load_model(xml_path: Path) -> mujoco.MjModel:
    """Compile an upstream scene with mesh paths relative to its XML."""
    if not xml_path.is_file():
        raise FileNotFoundError(f"Model not found: {xml_path}. Fetch the pinned assets in README.md.")
    return mujoco.MjModel.from_xml_path(str(xml_path.resolve()))


def load_pinned_preview(xml_path: Path) -> mujoco.MjModel:
    """Verify the preview XML before applying nominal PD settings to it."""
    if not xml_path.is_file():
        raise FileNotFoundError(f"Model not found: {xml_path}. Fetch the pinned assets in README.md.")
    if sha256(xml_path.read_bytes()).hexdigest() != PREVIEW_SHA256:
        raise ValueError("Nominal PD requires the pinned scene_g1.xml from README.md.")
    return load_model(xml_path)


def motor_map(model: mujoco.MjModel) -> dict[str, int]:
    """Validate the preview's one-to-one map from hinge names to torque controls."""
    if (model.nq, model.nv, model.nu, model.njnt) != (36, 35, ACTUATED_JOINTS, 30):
        raise ValueError("Expected the 29-actuator floating-base G1 preview scene.")
    if (
        model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE
        or model.jnt_bodyid[0] != model.body(BASE_BODY).id
    ):
        raise ValueError("Expected the pelvis to be the floating base.")

    motors = {}
    for motor_id in range(model.nu):
        joint_id = int(model.actuator_trnid[motor_id, 0])
        if (
            model.actuator_trntype[motor_id] != mujoco.mjtTrn.mjTRN_JOINT
            or joint_id <= 0
            or model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE
            or model.actuator_gaintype[motor_id] != mujoco.mjtGain.mjGAIN_FIXED
            or model.actuator_gainprm[motor_id, 0] != 1
            or model.actuator_biastype[motor_id] != mujoco.mjtBias.mjBIAS_NONE
            or model.actuator_dyntype[motor_id] != mujoco.mjtDyn.mjDYN_NONE
            or model.actuator_gear[motor_id, 0] != 1
            or not model.actuator_ctrllimited[motor_id]
        ):
            raise ValueError(f"Actuator {motor_id} is not a bounded unit-gear hinge motor.")
        name = model.joint(joint_id).name
        if not name or name in motors:
            raise ValueError(f"Missing or duplicate actuated joint name: {name!r}.")
        motors[name] = motor_id
    return motors


def joint_description(model: mujoco.MjModel, name: str, motor_id: int) -> dict[str, object]:
    """Describe one hinge in SI units; indices address different MuJoCo arrays."""
    joint_id = model.joint(name).id
    qpos_address = int(model.jnt_qposadr[joint_id])
    dof_address = int(model.jnt_dofadr[joint_id])
    return {
        "name": name,
        "body": model.body(int(model.jnt_bodyid[joint_id])).name,
        "joint_id": joint_id,
        "qpos_address": qpos_address,
        "qvel_address": dof_address,
        "axis_in_body": model.jnt_axis[joint_id].tolist(),
        "anchor_in_body_m": model.jnt_pos[joint_id].tolist(),
        "reset_position_rad": float(model.qpos0[qpos_address]),
        "position_range_rad": model.jnt_range[joint_id].tolist() if model.jnt_limited[joint_id] else None,
        "velocity_limit_rad_s": None,
        "armature_kg_m2": float(model.dof_armature[dof_address]),
        "passive_damping_nm_s_per_rad": float(model.dof_damping[dof_address]),
        "friction_loss_nm": float(model.dof_frictionloss[dof_address]),
        "motor_name": model.actuator(motor_id).name,
        "ctrl_index": motor_id,
        "ctrl_range_nm": model.actuator_ctrlrange[motor_id].tolist(),
        "actuator_force_range_nm": (
            model.actuator_forcerange[motor_id].tolist() if model.actuator_forcelimited[motor_id] else None
        ),
        "joint_actuator_force_range_nm": (
            model.jnt_actfrcrange[joint_id].tolist() if model.jnt_actfrclimited[joint_id] else None
        ),
    }


def describe_model(model: mujoco.MjModel, motors: dict[str, int]) -> dict[str, object]:
    """Report the compiled preview model, including unnamed colliders by ID."""
    return {
        "mujoco_version": mujoco.__version__,
        "dimensions": {field: getattr(model, field) for field in ("nq", "nv", "njnt", "nu", "nbody", "ngeom")},
        "time_step_s": model.opt.timestep,
        "gravity_m_s2": model.opt.gravity.tolist(),
        "mass_kg": mujoco.mj_getTotalmass(model),
        "reset_qpos": model.qpos0.tolist(),
        "floating_joint": model.joint(0).name,
        "actuator_type": "direct joint torque",
        "joints_in_ctrl_order": [joint_description(model, name, motor_id) for name, motor_id in motors.items()],
        "bodies": [
            {
                "name": model.body(body_id).name,
                "parent": model.body(int(model.body_parentid[body_id])).name,
                "mass_kg": float(model.body_mass[body_id]),
                "principal_inertia_kg_m2": model.body_inertia[body_id].tolist(),
                "com_in_body_m": model.body_ipos[body_id].tolist(),
                "inertia_quaternion_wxyz": model.body_iquat[body_id].tolist(),
                "position_in_parent_m": model.body_pos[body_id].tolist(),
                "quaternion_in_parent_wxyz": model.body_quat[body_id].tolist(),
            }
            for body_id in range(1, model.nbody)
        ],
        "colliders": [
            {
                "id": geom_id,
                "name": model.geom(geom_id).name or None,
                "type": mujoco.mjtGeom(int(model.geom_type[geom_id])).name,
                "body": model.body(int(model.geom_bodyid[geom_id])).name,
                "size_m": model.geom_size[geom_id].tolist(),
                "position_in_body_m": model.geom_pos[geom_id].tolist(),
                "quaternion_in_body_wxyz": model.geom_quat[geom_id].tolist(),
                "friction_slide_spin_roll": model.geom_friction[geom_id].tolist(),
                "condim": int(model.geom_condim[geom_id]),
                "contype": int(model.geom_contype[geom_id]),
                "conaffinity": int(model.geom_conaffinity[geom_id]),
            }
            for geom_id in range(model.ngeom)
            if model.geom_contype[geom_id] or model.geom_conaffinity[geom_id]
        ],
    }


def compare_training_xml(preview: mujoco.MjModel, training: mujoco.MjModel) -> dict[str, object]:
    """Compare structure only; raw training MJCF has no task-level overrides."""
    shared_structure = {
        "joint_names_in_order": [preview.joint(index).name for index in range(preview.njnt)]
        == [training.joint(index).name for index in range(training.njnt)],
        "body_names_in_order": [preview.body(index).name for index in range(preview.nbody)]
        == [training.body(index).name for index in range(training.nbody)],
        "non_root_body_positions": bool(np.array_equal(preview.body_pos[2:], training.body_pos[2:])),
    }
    for field in (
        "jnt_type", "jnt_bodyid", "jnt_pos", "jnt_axis", "jnt_range", "jnt_limited",
        "jnt_qposadr", "jnt_dofadr", "body_parentid", "body_quat", "body_mass",
        "body_inertia", "body_ipos", "body_iquat",
    ):
        shared_structure[field] = bool(np.array_equal(getattr(preview, field), getattr(training, field)))
    return {
        "shared_structure": shared_structure,
        "preview_vs_raw": {
            "pelvis_reset_height_m": [float(preview.qpos0[2]), float(training.qpos0[2])],
            "actuator_count": [preview.nu, training.nu],
            "geom_count": [preview.ngeom, training.ngeom],
        },
        "policy_compatible": False,
        "reason": "Preview torque motors and colliders are not the resolved training scene.",
    }
