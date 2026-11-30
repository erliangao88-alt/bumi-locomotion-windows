"""Bumi V3.0 articulation for Isaac Lab 3.0.

Masses/inertias and joint limits come from Noetix's official URDF. Motor torque,
speed, PD gains, friction, armature and bandwidth are conservative provisional
values because the public documentation does not provide identified curves.
Hardware deployment requires measured actuator and contact parameters.
"""

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg
from isaaclab.assets.articulation import ArticulationCfg

from .bumi_specs import ACTUATOR_GROUPS, BASE_START_HEIGHT, DEFAULT_JOINT_POS, HIP_KNEE_STIFFNESS


def robot_usd_path() -> Path:
    """Locate the robot layer in a source checkout or beside a wheel user's working directory."""
    override = os.environ.get("BUMI_USD_PATH")
    if override:
        return Path(override).expanduser().resolve()
    asset = Path("assets") / "usd" / "Bumi_V3_0_IsaacLab" / "Bumi_V3_0_IsaacLab.usda"
    if Path(__file__).resolve().parent.parent.name == "src":
        return Path(__file__).resolve().parents[2] / asset
    return Path.cwd() / asset


BUMI_USD_PATH = robot_usd_path()


BUMI_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(BUMI_USD_PATH),
        # Required so contact/rest offsets can be authored on collision prims
        # instead of being silently skipped on referenced USD instances.
        make_uninstanceable=True,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            # MuJoCo has no matching per-link global drag term by default.  Air
            # drag is negligible at Bumi walking speed, so keep both engines at
            # the physically cleaner zero-drag common denominator.
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=10.0,
            max_angular_velocity=30.0,
            max_depenetration_velocity=0.5,
            enable_gyroscopic_forces=True,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(
            contact_offset=0.002,
            rest_offset=0.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # 0.315 m placed the foot collision meshes about 0.156 m inside the
        # floor and caused a solver-generated launch at every reset.  This
        # mesh-measured value includes a small contact-clearance allowance and
        # is shared with MuJoCo through bumi_specs.py.
        pos=(0.0, 0.0, BASE_START_HEIGHT),
        joint_pos=DEFAULT_JOINT_POS,
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.90,
    actuators={
        "hips_knees_waist": DCMotorCfg(
            joint_names_expr=[
                ".*_leg_pitch_joint",
                ".*_leg_roll_joint",
                ".*_leg_yaw_joint",
                ".*_knee_pitch_joint",
                "waist_yaw_joint",
            ],
            actuator_effort_limit=ACTUATOR_GROUPS["hips_knees_waist"]["continuous_effort"],
            saturation_effort=ACTUATOR_GROUPS["hips_knees_waist"]["saturation_effort"],
            actuator_velocity_limit=ACTUATOR_GROUPS["hips_knees_waist"]["velocity_limit"],
            joint_effort_limit=ACTUATOR_GROUPS["hips_knees_waist"]["joint_effort_limit"],
            joint_velocity_limit=ACTUATOR_GROUPS["hips_knees_waist"]["joint_velocity_limit"],
            stiffness=HIP_KNEE_STIFFNESS,
            damping={".*": ACTUATOR_GROUPS["hips_knees_waist"]["damping"]},
            armature=ACTUATOR_GROUPS["hips_knees_waist"]["armature"],
            friction=ACTUATOR_GROUPS["hips_knees_waist"]["friction"],
            dynamic_friction=ACTUATOR_GROUPS["hips_knees_waist"]["dynamic_friction"],
            viscous_friction=ACTUATOR_GROUPS["hips_knees_waist"]["viscous_friction"],
        ),
        "ankles": DCMotorCfg(
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            actuator_effort_limit=ACTUATOR_GROUPS["ankles"]["continuous_effort"],
            saturation_effort=ACTUATOR_GROUPS["ankles"]["saturation_effort"],
            actuator_velocity_limit=ACTUATOR_GROUPS["ankles"]["velocity_limit"],
            joint_effort_limit=ACTUATOR_GROUPS["ankles"]["joint_effort_limit"],
            joint_velocity_limit=ACTUATOR_GROUPS["ankles"]["joint_velocity_limit"],
            stiffness=ACTUATOR_GROUPS["ankles"]["stiffness"],
            damping=ACTUATOR_GROUPS["ankles"]["damping"],
            armature=ACTUATOR_GROUPS["ankles"]["armature"],
            friction=ACTUATOR_GROUPS["ankles"]["friction"],
            dynamic_friction=ACTUATOR_GROUPS["ankles"]["dynamic_friction"],
            viscous_friction=ACTUATOR_GROUPS["ankles"]["viscous_friction"],
        ),
        "arms": DCMotorCfg(
            joint_names_expr=[".*_arm_.*_joint", ".*_elbow_pitch_joint"],
            actuator_effort_limit=ACTUATOR_GROUPS["arms"]["continuous_effort"],
            saturation_effort=ACTUATOR_GROUPS["arms"]["saturation_effort"],
            actuator_velocity_limit=ACTUATOR_GROUPS["arms"]["velocity_limit"],
            joint_effort_limit=ACTUATOR_GROUPS["arms"]["joint_effort_limit"],
            joint_velocity_limit=ACTUATOR_GROUPS["arms"]["joint_velocity_limit"],
            stiffness=ACTUATOR_GROUPS["arms"]["stiffness"],
            damping=ACTUATOR_GROUPS["arms"]["damping"],
            armature=ACTUATOR_GROUPS["arms"]["armature"],
            friction=ACTUATOR_GROUPS["arms"]["friction"],
            dynamic_friction=ACTUATOR_GROUPS["arms"]["dynamic_friction"],
            viscous_friction=ACTUATOR_GROUPS["arms"]["viscous_friction"],
        ),
    },
)
