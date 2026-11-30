"""Canonical Bumi control and physics contract shared by Isaac Lab and MuJoCo.

Keep engine-independent values here.  Engine-specific contact solver settings
belong in the Isaac environment or generated MJCF, but joint order, default
pose, controller timing and actuator curves must remain identical.
"""

from __future__ import annotations


PHYSICS_DT = 0.005
CONTROL_DT = 0.010
DECIMATION = round(CONTROL_DT / PHYSICS_DT)
BASE_START_HEIGHT = 0.475
ACTION_SCALE = 0.5
ACTION_CLIP = 1.0

COMMAND_LINEAR_ACCEL_LIMIT = 1.5  # m/s^2
COMMAND_YAW_ACCEL_LIMIT = 2.5  # rad/s^2
COMMAND_CURRICULUM_STEPS = 300 * 1024

ACTION_DELAY_STEPS = (1, 2)
ACTION_CUTOFF_HZ = (20.0, 45.0)
ACTION_STRENGTH = (0.90, 1.05)
JOINT_POSITION_TARGET_CLIP = {
    "l_leg_roll_joint": (-0.15, 0.15),
    "r_leg_roll_joint": (-0.15, 0.15),
}

# Mesh overlap in the closed ankle chain creates non-physical grandparent /
# grandchild contacts in MuJoCo's default self-collision rules.  Isaac's
# articulation collision filtering suppresses these structural pairs.
MUJOCO_SELF_COLLISION_EXCLUDES = [
    ("l_knee_pitch_link", "l_ankle_roll_link"),
    ("r_knee_pitch_link", "r_ankle_roll_link"),
]


JOINT_ORDER = [
    "waist_yaw_joint",
    "l_arm_pitch_joint",
    "l_arm_roll_joint",
    "l_arm_yaw_joint",
    "l_elbow_pitch_joint",
    "r_arm_pitch_joint",
    "r_arm_roll_joint",
    "r_arm_yaw_joint",
    "r_elbow_pitch_joint",
    "l_leg_pitch_joint",
    "l_leg_roll_joint",
    "l_leg_yaw_joint",
    "l_knee_pitch_joint",
    "l_ankle_pitch_joint",
    "l_ankle_roll_joint",
    "r_leg_pitch_joint",
    "r_leg_roll_joint",
    "r_leg_yaw_joint",
    "r_knee_pitch_joint",
    "r_ankle_pitch_joint",
    "r_ankle_roll_joint",
]

# Isaac Lab/Newton resolves the articulation and the ``joint_names=[".*"]``
# action term in this order.  It is the order encoded by every policy
# checkpoint, and is intentionally separate from the URDF/MJCF tree order
# above.  Sim-to-sim runners must map between the two by joint name.
POLICY_JOINT_ORDER = [
    "l_leg_pitch_joint",
    "l_leg_roll_joint",
    "l_leg_yaw_joint",
    "l_knee_pitch_joint",
    "l_ankle_pitch_joint",
    "l_ankle_roll_joint",
    "r_leg_pitch_joint",
    "r_leg_roll_joint",
    "r_leg_yaw_joint",
    "r_knee_pitch_joint",
    "r_ankle_pitch_joint",
    "r_ankle_roll_joint",
    "waist_yaw_joint",
    "l_arm_pitch_joint",
    "l_arm_roll_joint",
    "l_arm_yaw_joint",
    "l_elbow_pitch_joint",
    "r_arm_pitch_joint",
    "r_arm_roll_joint",
    "r_arm_yaw_joint",
    "r_elbow_pitch_joint",
]

DEFAULT_JOINT_POS = {
    "waist_yaw_joint": 0.0,
    "l_arm_pitch_joint": 0.28,
    "l_arm_roll_joint": 0.0,
    "l_arm_yaw_joint": 0.0,
    "l_elbow_pitch_joint": -0.52,
    "r_arm_pitch_joint": 0.28,
    "r_arm_roll_joint": 0.0,
    "r_arm_yaw_joint": 0.0,
    "r_elbow_pitch_joint": -0.52,
    "l_leg_pitch_joint": -0.15,
    "l_leg_roll_joint": 0.0,
    "l_leg_yaw_joint": 0.0,
    "l_knee_pitch_joint": 0.40,
    "l_ankle_pitch_joint": -0.25,
    "l_ankle_roll_joint": 0.0,
    "r_leg_pitch_joint": -0.15,
    "r_leg_roll_joint": 0.0,
    "r_leg_yaw_joint": 0.0,
    "r_knee_pitch_joint": 0.40,
    "r_ankle_pitch_joint": -0.25,
    "r_ankle_roll_joint": 0.0,
}


ACTUATOR_GROUPS = {
    "hips_knees_waist": {
        "joints": [
            "waist_yaw_joint",
            "l_leg_pitch_joint",
            "l_leg_roll_joint",
            "l_leg_yaw_joint",
            "l_knee_pitch_joint",
            "r_leg_pitch_joint",
            "r_leg_roll_joint",
            "r_leg_yaw_joint",
            "r_knee_pitch_joint",
        ],
        "continuous_effort": 28.0,
        "saturation_effort": 35.0,
        "velocity_limit": 8.0,
        "joint_effort_limit": 35.0,
        "joint_velocity_limit": 10.0,
        "damping": 3.0,
        "armature": 0.015,
        "friction": 0.12,
        "dynamic_friction": 0.08,
        "viscous_friction": 0.015,
    },
    "ankles": {
        "joints": [
            "l_ankle_pitch_joint",
            "l_ankle_roll_joint",
            "r_ankle_pitch_joint",
            "r_ankle_roll_joint",
        ],
        "continuous_effort": 14.0,
        "saturation_effort": 18.0,
        "velocity_limit": 8.0,
        "joint_effort_limit": 18.0,
        "joint_velocity_limit": 10.0,
        "stiffness": 35.0,
        "damping": 3.0,
        "armature": 0.008,
        "friction": 0.08,
        "dynamic_friction": 0.05,
        "viscous_friction": 0.010,
    },
    "arms": {
        "joints": [
            "l_arm_pitch_joint",
            "l_arm_roll_joint",
            "l_arm_yaw_joint",
            "l_elbow_pitch_joint",
            "r_arm_pitch_joint",
            "r_arm_roll_joint",
            "r_arm_yaw_joint",
            "r_elbow_pitch_joint",
        ],
        "continuous_effort": 12.0,
        "saturation_effort": 16.0,
        "velocity_limit": 8.0,
        "joint_effort_limit": 16.0,
        "joint_velocity_limit": 10.0,
        "stiffness": 28.0,
        "damping": 2.5,
        "armature": 0.006,
        "friction": 0.06,
        "dynamic_friction": 0.04,
        "viscous_friction": 0.008,
    },
}

HIP_KNEE_STIFFNESS = {
    ".*_leg_pitch_joint": 85.0,
    ".*_leg_roll_joint": 70.0,
    ".*_leg_yaw_joint": 60.0,
    ".*_knee_pitch_joint": 90.0,
    "waist_yaw_joint": 55.0,
}


def per_joint_actuator_values() -> dict[str, dict[str, float]]:
    """Expand actuator group values into a canonical per-joint table."""
    values: dict[str, dict[str, float]] = {}
    for group_name, group in ACTUATOR_GROUPS.items():
        for joint_name in group["joints"]:
            if group_name == "hips_knees_waist":
                if joint_name == "waist_yaw_joint":
                    stiffness = HIP_KNEE_STIFFNESS["waist_yaw_joint"]
                elif "leg_pitch" in joint_name:
                    stiffness = HIP_KNEE_STIFFNESS[".*_leg_pitch_joint"]
                elif "leg_roll" in joint_name:
                    stiffness = HIP_KNEE_STIFFNESS[".*_leg_roll_joint"]
                elif "leg_yaw" in joint_name:
                    stiffness = HIP_KNEE_STIFFNESS[".*_leg_yaw_joint"]
                else:
                    stiffness = HIP_KNEE_STIFFNESS[".*_knee_pitch_joint"]
            else:
                stiffness = group["stiffness"]
            values[joint_name] = {
                "stiffness": stiffness,
                "damping": group["damping"],
                "continuous_effort": group["continuous_effort"],
                "saturation_effort": group["saturation_effort"],
                "velocity_limit": group["velocity_limit"],
                "joint_effort_limit": group["joint_effort_limit"],
                "joint_velocity_limit": group["joint_velocity_limit"],
                "armature": group["armature"],
                "friction": group["friction"],
                "dynamic_friction": group["dynamic_friction"],
                "viscous_friction": group["viscous_friction"],
            }
    return values
