# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Bumi adaptation of the H1 rough-terrain configuration.

"""Bumi velocity-tracking environment with sim2real and reward-safety guards.

The reward design follows Isaac Lab's bounded locomotion-reward conventions,
then adds Bumi-specific upright gating, early-failure cost, contact-based gait
validation and a 300-rollout command curriculum.  Positive task/style rewards
are unavailable while the robot is falling, and being slow never terminates an
episode, so a novice policy can learn balance throughout an episode.
"""

import math

import torch

from isaaclab_physx.physics import PhysxCfg

from isaaclab.sim import SimulationCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import MeshPlaneTerrainCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import quat_apply_inverse, yaw_quat
from isaaclab.utils.noise import GaussianNoiseCfg, NoiseModelWithAdditiveBiasCfg
from isaaclab_tasks.utils import PresetCfg

import isaaclab_tasks.core.velocity.mdp as mdp
from isaaclab_tasks.core.velocity.velocity_env_cfg import (
    LocomotionVelocityRoughEnvCfg,
    RewardsCfg,
)

from .bumi_asset import BUMI_CFG
from .bumi_actions import DelayedFilteredJointPositionActionCfg
from .reward_math import (
    gait_phase_masks,
    normalized_exp_progress,
    normalized_exp_vector_progress,
    scheduled_contact_score,
)
from .bumi_specs import (
    ACTION_CUTOFF_HZ,
    ACTION_DELAY_STEPS,
    ACTION_SCALE,
    ACTION_STRENGTH,
    COMMAND_LINEAR_ACCEL_LIMIT,
    COMMAND_CURRICULUM_STEPS,
    COMMAND_YAW_ACCEL_LIMIT,
    CONTROL_DT,
    DECIMATION,
    PHYSICS_DT,
)


def gait_phase_observation(env, command_name: str = "base_velocity") -> torch.Tensor:
    """Expose a bounded clock only while a locomotion command is active."""
    command = env.command_manager.get_command(command_name)
    active = ((torch.linalg.norm(command[:, :2], dim=1) > 0.1) | (torch.abs(command[:, 2]) > 0.1)).float()
    command_term = env.command_manager.get_term(command_name)
    phase = 2.0 * math.pi * command_term.gait_phase
    return torch.stack((torch.sin(phase) * active, torch.cos(phase) * active), dim=1)


##
# Custom reward: penalize standing still when command asks for movement
##


def stand_still_penalty(env, command_name: str = "base_velocity", threshold: float = 0.1) -> torch.Tensor:
    """Bound the signed progress deficit so falling cannot create an unbounded cost."""
    command = env.command_manager.get_command(command_name)
    robot = env.scene["robot"]
    cmd_x, cmd_yaw = command[:, 0], command[:, 2]
    actual_x = robot.data.root_lin_vel_b[:, 0]
    actual_yaw = robot.data.root_ang_vel_b[:, 2]
    lin_deficit = torch.clamp(torch.abs(cmd_x) - actual_x * torch.sign(cmd_x), min=0.0)
    yaw_deficit = torch.clamp(torch.abs(cmd_yaw) - actual_yaw * torch.sign(cmd_yaw), min=0.0)
    lin_score = torch.tanh(lin_deficit / 0.40) * (torch.abs(cmd_x) > threshold)
    yaw_score = torch.tanh(yaw_deficit / 0.50) * (torch.abs(cmd_yaw) > threshold)
    return lin_score + yaw_score


def base_height_above_feet(env) -> torch.Tensor:
    """Return base height relative to the lower foot body, valid on uneven terrain."""
    robot = env.scene["robot"]
    foot_ids = [i for i, name in enumerate(robot.data.body_names) if "ankle_roll" in name]
    foot_z = torch.min(robot.data.body_pos_w[:, foot_ids, 2], dim=1).values
    return robot.data.root_pos_w[:, 2] - foot_z


def locomotion_health(env) -> torch.Tensor:
    """Smooth upright, height and foot-support score in [0, 1].

    Positive task/style rewards use this gate.  A tumbling body therefore
    cannot collect velocity or gait reward merely because its instantaneous
    linear/angular velocity matches the command.
    """
    robot = env.scene["robot"]
    upright_cos = torch.clamp(-robot.data.projected_gravity_b[:, 2], 0.0, 1.0)
    min_valid_cos = math.cos(0.85)
    upright = torch.clamp((upright_cos - min_valid_cos) / (1.0 - min_valid_cos), 0.0, 1.0)
    upright = torch.square(upright)
    height = base_height_above_feet(env)
    # The imported default pose is about 0.420 m from base to foot body.
    # Full health therefore requires a genuinely standing body, not a
    # 0.22--0.28 m kneeling/crawling posture.
    height_score = torch.clamp((height - 0.30) / 0.10, 0.0, 1.0)

    sensor = env.scene["contact_forces"]
    foot_ids = [i for i, name in enumerate(robot.data.body_names) if "ankle_roll" in name]
    supported = torch.any(sensor.data.net_forces_w[:, foot_ids, 2] > 2.5, dim=1).float()
    return upright * height_score * supported


def upright_survival_reward(env) -> torch.Tensor:
    """Reward physically valid upright support, not mere episode non-termination."""
    return locomotion_health(env)


def base_height_below_feet(env, minimum_height: float = 0.24) -> torch.Tensor:
    """Reject persistent kneeling/crawling on both flat and uneven terrain."""
    return base_height_above_feet(env) < minimum_height


NOMINAL_FOOT_HALF_WIDTH_M = 0.0995
NOMINAL_FOOT_WIDTH_M = 2.0 * NOMINAL_FOOT_HALF_WIDTH_M


def _foot_positions_yaw_frame(env) -> torch.Tensor:
    """Return ordered left/right foot positions in the gravity-aligned body frame."""
    step = int(env.common_step_counter)
    if getattr(env, "_bumi_foot_position_cache_step", -1) == step:
        return env._bumi_foot_position_cache
    robot = env.scene["robot"]
    left_id = robot.data.body_names.index("l_ankle_roll_link")
    right_id = robot.data.body_names.index("r_ankle_roll_link")
    foot_pos_w = robot.data.body_pos_w.torch[:, [left_id, right_id], :]
    relative_w = foot_pos_w - robot.data.root_pos_w.torch[:, None, :]
    root_yaw = yaw_quat(robot.data.root_quat_w.torch)
    expanded_yaw = root_yaw[:, None, :].expand(-1, 2, -1).reshape(-1, 4)
    result = quat_apply_inverse(expanded_yaw, relative_w.reshape(-1, 3)).reshape(-1, 2, 3)
    env._bumi_foot_position_cache_step = step
    env._bumi_foot_position_cache = result
    return result


def _command_masks(command: torch.Tensor, threshold: float = 0.1):
    linear = torch.linalg.norm(command[:, :2], dim=1) > threshold
    yaw = torch.abs(command[:, 2]) > threshold
    return ~linear & ~yaw, linear, yaw, linear & yaw


def _tracking_components(env, command_name: str, linear_std: float, yaw_std: float):
    command = env.command_manager.get_command(command_name)
    robot = env.scene["robot"]
    linear = normalized_exp_vector_progress(robot.data.root_lin_vel_b[:, :2], command[:, :2], linear_std)
    yaw = normalized_exp_progress(robot.data.root_ang_vel_b[:, 2], command[:, 2], yaw_std)
    return command, linear, yaw


def motion_tracking_score(
    env, command_name: str = "base_velocity", linear_std: float = 0.35, yaw_std: float = 0.35
) -> torch.Tensor:
    """Zero-baseline progress for the active command components.

    Pure translation ignores the zero-yaw component, pure turning ignores the
    zero-linear component, and curved walking requires both.  Consequently no
    skill receives a free reward from an inactive command dimension.
    """
    command, linear, yaw = _tracking_components(env, command_name, linear_std, yaw_std)
    _, linear_active, yaw_active, curved = _command_masks(command)
    return torch.where(curved, linear * yaw, torch.where(linear_active, linear, torch.where(yaw_active, yaw, 0.0)))


def early_termination_penalty(env) -> torch.Tensor:
    """Make early failure more expensive than failure near the time limit.

    Isaac Lab multiplies reward weights by the 10 ms control step.  With a
    weight of -100 this returns about -5 for an immediate fall, smoothly
    decreasing toward -1 close to the 20 s timeout.  Timeouts remain exempt.
    """
    terminated = env.termination_manager.terminated.float()
    progress = torch.clamp(env.episode_length_buf.float() / float(env.max_episode_length), 0.0, 1.0)
    remaining = 1.0 - progress
    return terminated * (1.0 + 4.0 * torch.square(remaining))


def healthy_track_lin_vel_xy_exp(env, command_name: str, std: float) -> torch.Tensor:
    command, linear, _ = _tracking_components(env, command_name, std, std)
    linear_active = torch.linalg.norm(command[:, :2], dim=1) > 0.1
    return linear * linear_active.float() * locomotion_health(env)


def healthy_track_ang_vel_z_exp(env, command_name: str, std: float) -> torch.Tensor:
    command, _, yaw = _tracking_components(env, command_name, std, std)
    yaw_active = torch.abs(command[:, 2]) > 0.1
    return yaw * yaw_active.float() * locomotion_health(env)


def stand_velocity_reward(env, command_name: str = "base_velocity") -> torch.Tensor:
    """Dedicated zero-command balance objective, separate from locomotion."""
    command = env.command_manager.get_command(command_name)
    stand, _, _, _ = _command_masks(command)
    robot = env.scene["robot"]
    lin_error = torch.sum(torch.square(robot.data.root_lin_vel_b[:, :2]), dim=1)
    yaw_error = torch.square(robot.data.root_ang_vel_b[:, 2])
    score = torch.exp(-lin_error / 0.10**2 - yaw_error / 0.15**2)
    return score * stand.float() * locomotion_health(env)


def turn_linear_drift_penalty(env, command_name: str = "base_velocity") -> torch.Tensor:
    """Prevent in-place turn commands from being solved by orbiting/sliding."""
    command = env.command_manager.get_command(command_name)
    _, linear_active, yaw_active, _ = _command_masks(command)
    pure_turn = yaw_active & ~linear_active
    planar_speed = torch.linalg.norm(env.scene["robot"].data.root_lin_vel_b[:, :2], dim=1)
    return torch.tanh(planar_speed / 0.15) * pure_turn.float() * locomotion_health(env)


def lateral_velocity_error_penalty(
    env, command_name: str = "base_velocity", threshold: float = 0.1, std: float = 0.18
) -> torch.Tensor:
    """Penalize body-frame lateral drift during commanded translation."""
    command = env.command_manager.get_command(command_name)
    linear_active = torch.linalg.norm(command[:, :2], dim=1) > threshold
    error_y = torch.abs(env.scene["robot"].data.root_lin_vel_b[:, 1] - command[:, 1])
    return torch.tanh(error_y / std) * linear_active.float() * locomotion_health(env)


def foot_width_error_penalty(
    env, nominal_width: float = NOMINAL_FOOT_WIDTH_M, tolerance: float = 0.050, std: float = 0.050
) -> torch.Tensor:
    """Bounded penalty outside a generous nominal stance-width band."""
    foot_pos_b = _foot_positions_yaw_frame(env)
    signed_width = foot_pos_b[:, 0, 1] - foot_pos_b[:, 1, 1]
    excess = torch.clamp(torch.abs(signed_width - nominal_width) - tolerance, min=0.0)
    return torch.tanh(excess / std) * locomotion_health(env)


def foot_lateral_corridor_penalty(
    env, inner: float = 0.030, outer: float = 0.170, std: float = 0.040
) -> torch.Tensor:
    """Keep each foot in a broad side-specific body-frame corridor."""
    foot_y = _foot_positions_yaw_frame(env)[:, :, 1]
    left_violation = torch.clamp(inner - foot_y[:, 0], min=0.0) + torch.clamp(foot_y[:, 0] - outer, min=0.0)
    right_violation = torch.clamp(foot_y[:, 1] + inner, min=0.0) + torch.clamp(-outer - foot_y[:, 1], min=0.0)
    return torch.tanh((left_violation + right_violation) / std) * locomotion_health(env)


def foot_cross_midline_penalty(env, margin: float = 0.015, std: float = 0.030) -> torch.Tensor:
    """Strong bounded barrier when either foot approaches/crosses the body midline."""
    foot_y = _foot_positions_yaw_frame(env)[:, :, 1]
    violation = torch.clamp(margin - foot_y[:, 0], min=0.0) + torch.clamp(foot_y[:, 1] + margin, min=0.0)
    return torch.tanh(violation / std) * locomotion_health(env)


def coupled_curve_tracking_reward(
    env,
    command_name: str = "base_velocity",
    linear_std: float = 0.35,
    yaw_std: float = 0.35,
) -> torch.Tensor:
    """Require simultaneous linear and yaw tracking for W/S + A/D commands.

    Separate linear/yaw terms can still give useful reward when the policy
    ignores one component.  This product-shaped term only activates when both
    command components are non-zero and collapses if either is not followed.
    """
    command = env.command_manager.get_command(command_name)
    _, linear, yaw = _tracking_components(env, command_name, linear_std, yaw_std)
    active = (torch.linalg.norm(command[:, :2], dim=1) > 0.1) & (torch.abs(command[:, 2]) > 0.1)
    score = linear * yaw
    return score * active.float() * locomotion_health(env)


def _gait_state(env, command_name: str, sensor_cfg, contact_threshold: float, contact_softness: float):
    """Resolve ordered feet, contact probabilities, phase and phase masks."""
    command = env.command_manager.get_command(command_name)
    active = (torch.abs(command[:, 0]) > 0.1) | (torch.abs(command[:, 2]) > 0.1)
    phase = env.command_manager.get_term(command_name).gait_phase

    sensor = env.scene.sensors[sensor_cfg.name]
    if isinstance(sensor_cfg.body_ids, slice):
        selected_names = list(sensor.sensor_names)
    else:
        selected_names = [sensor.sensor_names[index] for index in sensor_cfg.body_ids]
    left_local = next(i for i, name in enumerate(selected_names) if "l_ankle_roll_link" in name)
    right_local = next(i for i, name in enumerate(selected_names) if "r_ankle_roll_link" in name)
    force_z = torch.clamp(sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2], min=0.0)
    contact_probability = torch.sigmoid((force_z - contact_threshold) / contact_softness)
    left_contact = contact_probability[:, left_local]
    right_contact = contact_probability[:, right_local]
    double_support, left_stance, right_stance = gait_phase_masks(phase)
    return active, phase, left_contact, right_contact, double_support, left_stance, right_stance


def swing_foot_lateral_excursion_penalty(
    env,
    command_name: str = "base_velocity",
    sensor_cfg=None,
    straight_tolerance: float = 0.060,
    turn_tolerance: float = 0.075,
    std: float = 0.040,
) -> torch.Tensor:
    """Discourage scissoring/side-kicks only on the scheduled airborne foot.

    Turning gets a wider allowance than straight walking, so the term does not
    suppress the tangential repositioning needed to rotate around the stance
    foot.  Contact scheduling prevents a planted foot from being treated as a
    swing-foot geometry target.
    """
    active, _, p_left, p_right, double_support, left_stance, right_stance = _gait_state(
        env, command_name, sensor_cfg, contact_threshold=2.5, contact_softness=0.75
    )
    command = env.command_manager.get_command(command_name)
    tolerance = torch.where(
        torch.abs(command[:, 2]) > 0.1,
        torch.full_like(command[:, 2], turn_tolerance),
        torch.full_like(command[:, 2], straight_tolerance),
    )
    foot_y = _foot_positions_yaw_frame(env)[:, :, 1]
    left_deviation = torch.abs(foot_y[:, 0] - NOMINAL_FOOT_HALF_WIDTH_M)
    right_deviation = torch.abs(foot_y[:, 1] + NOMINAL_FOOT_HALF_WIDTH_M)
    left_excess = torch.clamp(left_deviation - tolerance, min=0.0)
    right_excess = torch.clamp(right_deviation - tolerance, min=0.0)
    scheduled_single = torch.where(
        left_stance,
        p_left * (1.0 - p_right),
        torch.where(right_stance, p_right * (1.0 - p_left), torch.zeros_like(p_left)),
    )
    swing_excess = torch.where(
        left_stance, right_excess, torch.where(right_stance, left_excess, torch.zeros_like(left_excess))
    )
    return (
        torch.tanh(swing_excess / std)
        * scheduled_single
        * (~double_support).float()
        * active.float()
        * locomotion_health(env)
    )


def alternating_contact_gait_reward(
    env,
    command_name: str = "base_velocity",
    sensor_cfg=None,
    contact_threshold: float = 2.5,
    contact_softness: float = 0.75,
    clearance_target: float = 0.035,
    clearance_std: float = 0.018,
    stance_slip_std: float = 0.15,
) -> torch.Tensor:
    """Strict contact gait: complete contact state + lift + stance-foot grip.

    Double support is only valid near leg exchange.  Elsewhere one foot must be
    loaded and the other genuinely unloaded; knee motion alone has no value.
    """
    active, phase, p_left, p_right, double_support, left_stance, right_stance = _gait_state(
        env, command_name, sensor_cfg, contact_threshold, contact_softness
    )
    schedule = scheduled_contact_score(p_left, p_right, phase)
    robot = env.scene["robot"]
    left_id = robot.data.body_names.index("l_ankle_roll_link")
    right_id = robot.data.body_names.index("r_ankle_roll_link")
    foot_z = robot.data.body_pos_w[:, [left_id, right_id], 2]
    clearance = torch.where(left_stance, foot_z[:, 1] - foot_z[:, 0], foot_z[:, 0] - foot_z[:, 1])
    clearance_score = torch.exp(-torch.square(clearance - clearance_target) / clearance_std**2)
    foot_speed = torch.linalg.norm(robot.data.body_lin_vel_w[:, [left_id, right_id], :2], dim=2)
    stance_speed = torch.where(left_stance, foot_speed[:, 0], foot_speed[:, 1])
    slip_score = torch.exp(-torch.square(stance_speed / stance_slip_std))
    swing_quality = torch.where(double_support, torch.ones_like(clearance_score), 0.65 * clearance_score + 0.35 * slip_score)
    tracking = motion_tracking_score(env, command_name=command_name)
    return schedule * (0.4 + 0.6 * swing_quality) * active.float() * locomotion_health(env) * (0.15 + 0.85 * tracking)


def base_height_penalty(env, threshold: float = 0.22) -> torch.Tensor:
    """Penalize base-to-lowest-foot height, independent of terrain elevation."""
    return torch.clamp(threshold - base_height_above_feet(env), min=0.0)


def stand_still_motion_penalty(env, command_name: str = "base_velocity", threshold: float = 0.1, dead_zone: float = 1.0) -> torch.Tensor:
    """Penalize large joint motion when command is zero (prevent in-place stepping).

    Only penalize joint velocities ABOVE dead_zone (large movements like stepping).
    Small balance adjustments (< dead_zone rad/s) are not penalized.
    dead_zone=1.0: standing balance ~0.1-0.5, stepping ~1.5-3.0.
    """
    command = env.command_manager.get_command(command_name)
    cmd_vel = torch.linalg.norm(command[:, :2], dim=1)
    cmd_yaw = torch.abs(command[:, 2])
    is_still_cmd = (cmd_vel < threshold) & (cmd_yaw < threshold)  # command asks for zero

    robot = env.scene["robot"]
    # Only count joint velocities that exceed dead_zone (large motions like stepping)
    excess_vel = torch.clamp(torch.abs(robot.data.joint_vel) - dead_zone, min=0.0)
    joint_motion = torch.sum(excess_vel, dim=1)

    return joint_motion * is_still_cmd.float()


def stand_still_pose_reward(env, command_name: str = "base_velocity", threshold: float = 0.1, std: float = 0.5) -> torch.Tensor:
    """Reward proximity to the nominal standing pose during a zero-velocity command."""
    command = env.command_manager.get_command(command_name)
    cmd_vel = torch.linalg.norm(command[:, :2], dim=1)
    cmd_yaw = torch.abs(command[:, 2])
    is_still_cmd = (cmd_vel < threshold) & (cmd_yaw < threshold)

    robot = env.scene["robot"]
    deviation = robot.data.joint_pos - robot.data.default_joint_pos
    pose_error = torch.sum(deviation ** 2, dim=1)
    reward = torch.exp(-pose_error / (std ** 2))

    sensor = env.scene["contact_forces"]
    foot_ids = [i for i, name in enumerate(robot.data.body_names) if "ankle_roll" in name]
    double_support = torch.all(sensor.data.net_forces_w[:, foot_ids, 2] > 2.5, dim=1).float()
    return reward * is_still_cmd.float() * locomotion_health(env) * double_support


def turning_action_rate_penalty(env, command_name: str = "base_velocity", threshold: float = 0.1) -> torch.Tensor:
    """Action rate penalty that reduces when turning (allow asymmetric leg motion).

    Turning requires asymmetric leg motion (one foot lifts, other supports).
    Standard action_rate_l2 penalizes this. This version scales penalty down
    to 50% when command has yaw component.

    Uses robot.data.joint_pos (works in both train and play environments).
    Reset-safe: _prev_joint_pos zeroed on reset to avoid stale-buffer spikes.
    """
    command = env.command_manager.get_command(command_name)
    cmd_yaw = torch.abs(command[:, 2])
    is_turning = cmd_yaw > threshold  # command asks for turning
    # use joint position change as action rate proxy (same as other reward fns)
    robot = env.scene["robot"]
    joint_pos = robot.data.joint_pos
    if not hasattr(env, "_prev_joint_pos"):
        env._prev_joint_pos = joint_pos.clone()
    just_reset = env.episode_length_buf <= 1
    prev = env._prev_joint_pos.clone()
    env._prev_joint_pos = joint_pos.clone()
    # reset envs: zero out rate and sync prev to current (no spike next step)
    rate = torch.mean((joint_pos - prev) ** 2, dim=1)
    rate = torch.where(just_reset, torch.zeros_like(rate), rate)
    env._prev_joint_pos = torch.where(just_reset.unsqueeze(1), joint_pos, env._prev_joint_pos)
    # Scale: 1.0 when not turning, 0.5 when turning (allow more motion)
    scale = torch.where(is_turning, torch.ones_like(rate) * 0.5, torch.ones_like(rate))
    return rate * scale


def turning_gait_symmetry_reward(env, command_name: str = "base_velocity", threshold: float = 0.1) -> torch.Tensor:
    """Reward alternating leg motion specifically during turning commands.

    When turning, reward left/right knee velocity opposition (alternating steps).
    Only active when command has yaw component. Tanh-normalized to [0, 1].
    """
    command = env.command_manager.get_command(command_name)
    cmd_yaw = torch.abs(command[:, 2])
    is_turning = cmd_yaw > threshold

    robot = env.scene["robot"]
    names = robot.data.joint_names
    l_knee_id = names.index("l_knee_pitch_joint")
    r_knee_id = names.index("r_knee_pitch_joint")
    l_vel = robot.data.joint_vel[:, l_knee_id]
    r_vel = robot.data.joint_vel[:, r_knee_id]
    # alternating = opposite signs → product negative → negate → positive
    alternating = -l_vel * r_vel
    return torch.tanh(alternating) * is_turning.float()


def yaw_drift_penalty(env, command_name: str = "base_velocity", threshold: float = 0.1) -> torch.Tensor:
    """Penalize yaw rate when command is straight (ang_vel_z ≈ 0).

    Reinforces straight-line walking: if command asks for no turning but robot yaws, penalize.
    """
    command = env.command_manager.get_command(command_name)
    cmd_yaw = command[:, 2]
    actual_yaw = env.scene["robot"].data.root_ang_vel_w[:, 2]
    is_straight = torch.abs(cmd_yaw) < threshold
    return torch.tanh(torch.abs(actual_yaw)) * is_straight.float() * locomotion_health(env)


def leg_adduction_penalty(env, threshold: float = 0.1, power: float = 3.0) -> torch.Tensor:
    """Penalize leg adduction (legs moving toward body midline).
    
    Non-linear penalty: increases with adduction angle^power (power=3 → quadratic growth).
    
    Uses leg_roll joints: negative roll = adduction (toward midline).
    Penalty = max(0, |adduction| - threshold)^power
    
    Args:
        threshold: dead zone (rad), no penalty below this
        power: non-linearity (3.0 = cubic growth, higher = steeper)
    """
    robot = env.scene["robot"]
    # get leg_roll joint positions (left and right)
    joint_names = robot.data.joint_names
    # find leg_roll joint indices
    leg_roll_ids = [i for i, name in enumerate(joint_names) if "leg_roll" in name]
    if len(leg_roll_ids) == 0:
        return torch.zeros(env.num_envs, device=env.device)
    
    leg_roll_pos = robot.data.joint_pos[:, leg_roll_ids]  # (num_envs, 2)
    # adduction = absolute roll angle (both legs adduct when roll magnitude increases)
    adduction = torch.abs(leg_roll_pos)  # (num_envs, 2)
    # non-linear penalty: (adduction - threshold)^power, clamped at 0
    excess = torch.clamp(adduction - threshold, min=0.0)
    penalty = excess ** power  # (num_envs, 2)
    # average over both legs
    return torch.mean(penalty, dim=1)  # (num_envs,)


def foot_clearance_penalty(env, min_height: float = 0.04) -> torch.Tensor:
    """Penalize feet that are in air but too close to ground (shuffling)."""
    robot = env.scene["robot"]
    contact_sensor = env.scene["contact_forces"]
    
    # get foot body positions (world frame)
    body_names = robot.data.body_names
    foot_ids = [i for i, name in enumerate(body_names) if "ankle_roll" in name]
    if len(foot_ids) == 0:
        return torch.zeros(env.num_envs, device=env.device)
    
    # foot z position in world frame
    foot_pos_w = robot.data.body_pos_w[:, foot_ids, 2]  # (num_envs, 2)
    
    # foot contact force (z component) to detect if in air
    foot_contact_force = contact_sensor.data.net_forces_w[:, foot_ids, 2]  # (num_envs, 2)
    is_in_air = foot_contact_force < 1.0  # foot not touching ground
    
    # estimate ground height as min of both feet (one foot is usually on ground)
    ground_z = torch.min(foot_pos_w, dim=1, keepdim=True).values  # (num_envs, 1)
    # clearance = foot height above ground
    clearance = foot_pos_w - ground_z  # (num_envs, 2)
    
    # penalty: in air but clearance < min_height
    insufficient = (clearance < min_height) & is_in_air
    penalty = torch.where(insufficient, min_height - clearance, torch.zeros_like(clearance))
    
    # average over both feet
    return torch.mean(penalty, dim=1)  # (num_envs,)


def acceleration_penalty(env) -> torch.Tensor:
    """Penalize large acceleration (smooth deceleration when stopping).

    Environments that just reset (episode_lengths_buf <= 1) return 0
    to avoid spurious acceleration spikes from stale _prev_vel.
    """
    robot = env.scene["robot"]
    curr_vel = robot.data.root_lin_vel_b[:, :2]
    if not hasattr(env, "_prev_vel"):
        env._prev_vel = curr_vel.clone()
    just_reset = env.episode_length_buf <= 1
    prev_vel = env._prev_vel
    env._prev_vel = curr_vel.clone()
    accel = torch.linalg.norm(curr_vel - prev_vel, dim=1)
    return torch.where(just_reset, torch.zeros_like(accel), accel)


def conditional_feet_air_time(env, command_name: str = "base_velocity", sensor_cfg=None, min_t: float = 0.04, max_t: float = 0.175) -> torch.Tensor:
    """Normalized stance/swing duration for the correctly scheduled single support."""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time.torch[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    duration = torch.min(in_mode_time, dim=1).values
    time_score = torch.clamp((duration - min_t) / (max_t - min_t), 0.0, 1.0)
    active, _, p_left, p_right, _, left_stance, right_stance = _gait_state(
        env, command_name, sensor_cfg, contact_threshold=2.5, contact_softness=0.75
    )
    scheduled_single = torch.where(
        left_stance,
        p_left * (1.0 - p_right),
        torch.where(right_stance, p_right * (1.0 - p_left), torch.zeros_like(p_left)),
    )
    tracking = motion_tracking_score(env, command_name=command_name)
    return time_score * scheduled_single * active.float() * locomotion_health(env) * (0.15 + 0.85 * tracking)


def turning_feet_air_time_bonus(env, command_name: str = "base_velocity", sensor_cfg=None, min_t: float = 0.04, max_t: float = 0.175) -> torch.Tensor:
    """Extra windowed air time reward when turning (cmd_yaw > 0.1). Bypasses line-67 bug."""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time.torch[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward - min_t, min=0.0, max=max_t - min_t)
    command = env.command_manager.get_command(command_name)
    cmd_yaw = torch.abs(command[:, 2])
    is_turning = cmd_yaw > 0.1
    tracking = motion_tracking_score(env, command_name=command_name)
    return reward * is_turning.float() * locomotion_health(env) * (0.25 + 0.75 * tracking)


def standing_turn_tracking_bonus(env, command_name: str = "base_velocity", std: float = 0.5) -> torch.Tensor:
    """Extra angular velocity tracking reward in standing envs (9% split).

    Boosts turning signal specifically in standing envs where explicit A/D commands
    are issued. Fixes left/right turning asymmetry by ensuring balanced, strong
    training signal for both directions.
    """
    cmd_term = env.command_manager.get_term(command_name)
    is_standing = cmd_term.is_standing_env
    if not is_standing.any():
        return torch.zeros(env.num_envs, device=env.device)
    base_reward = mdp.track_ang_vel_z_world_exp(env, command_name=command_name, std=std)
    return base_reward * is_standing.float()


def windowed_foot_height(
    env,
    command_name: str = "base_velocity",
    sensor_cfg=None,
    target_h: float = 0.035,
    std: float = 0.018,
) -> torch.Tensor:
    """Reward the scheduled swing foot near a realistic 3.5 cm clearance."""
    active, _, p_left, p_right, _, left_stance, right_stance = _gait_state(
        env, command_name, sensor_cfg, contact_threshold=2.5, contact_softness=0.75
    )
    robot = env.scene["robot"]
    left_id = robot.data.body_names.index("l_ankle_roll_link")
    right_id = robot.data.body_names.index("r_ankle_roll_link")
    foot_z = robot.data.body_pos_w[:, [left_id, right_id], 2]
    clearance = torch.where(left_stance, foot_z[:, 1] - foot_z[:, 0], foot_z[:, 0] - foot_z[:, 1])
    height_score = torch.exp(-torch.square(clearance - target_h) / std**2)
    scheduled_single = torch.where(
        left_stance,
        p_left * (1.0 - p_right),
        torch.where(right_stance, p_right * (1.0 - p_left), torch.zeros_like(p_left)),
    )
    tracking = motion_tracking_score(env, command_name=command_name)
    return height_score * scheduled_single * active.float() * locomotion_health(env) * (0.15 + 0.85 * tracking)


def turning_swing_foot_height_reward(
    env,
    command_name: str = "base_velocity",
    sensor_cfg=None,
    target_h: float = 0.040,
    std: float = 0.015,
    stance_slip_std: float = 0.12,
) -> torch.Tensor:
    """Reward a controlled vertical step during pure turning, not a side-kick.

    Full credit requires the scheduled single-support contact state, a stance
    foot that is not sliding, feet remaining near their nominal width and yaw
    progress in the commanded direction.  The Gaussian height window rejects
    both shuffling and exaggerated high stepping.
    """
    active, _, p_left, p_right, _, left_stance, right_stance = _gait_state(
        env, command_name, sensor_cfg, contact_threshold=2.5, contact_softness=0.75
    )
    command = env.command_manager.get_command(command_name)
    _, linear_active, yaw_active, _ = _command_masks(command)
    pure_turn = yaw_active & (~linear_active)
    robot = env.scene["robot"]
    left_id = robot.data.body_names.index("l_ankle_roll_link")
    right_id = robot.data.body_names.index("r_ankle_roll_link")
    foot_z = robot.data.body_pos_w[:, [left_id, right_id], 2]
    clearance = torch.where(left_stance, foot_z[:, 1] - foot_z[:, 0], foot_z[:, 0] - foot_z[:, 1])
    height_score = torch.exp(-torch.square(clearance - target_h) / std**2)
    scheduled_single = torch.where(
        left_stance,
        p_left * (1.0 - p_right),
        torch.where(right_stance, p_right * (1.0 - p_left), torch.zeros_like(p_left)),
    )
    foot_speed = torch.linalg.norm(robot.data.body_lin_vel_w[:, [left_id, right_id], :2], dim=2)
    stance_speed = torch.where(left_stance, foot_speed[:, 0], foot_speed[:, 1])
    slip_score = torch.exp(-torch.square(stance_speed / stance_slip_std))
    foot_y = _foot_positions_yaw_frame(env)[:, :, 1]
    signed_width = foot_y[:, 0] - foot_y[:, 1]
    width_score = torch.exp(-torch.square((signed_width - NOMINAL_FOOT_WIDTH_M) / 0.060))
    side_score = torch.sigmoid((foot_y[:, 0] - 0.015) / 0.010) * torch.sigmoid(
        (-0.015 - foot_y[:, 1]) / 0.010
    )
    _, _, yaw_tracking = _tracking_components(env, command_name, linear_std=0.35, yaw_std=0.35)
    return (
        height_score
        * scheduled_single
        * slip_score
        * width_score
        * side_score
        * pure_turn.float()
        * active.float()
        * locomotion_health(env)
        * (0.20 + 0.80 * yaw_tracking)
    )


def excessive_swing_height_penalty(
    env,
    command_name: str = "base_velocity",
    sensor_cfg=None,
    max_h: float = 0.070,
    std: float = 0.025,
) -> torch.Tensor:
    """Bound steps above 7 cm so extra lift cannot become a reward exploit."""
    active, _, p_left, p_right, _, left_stance, right_stance = _gait_state(
        env, command_name, sensor_cfg, contact_threshold=2.5, contact_softness=0.75
    )
    robot = env.scene["robot"]
    left_id = robot.data.body_names.index("l_ankle_roll_link")
    right_id = robot.data.body_names.index("r_ankle_roll_link")
    foot_z = robot.data.body_pos_w[:, [left_id, right_id], 2]
    clearance = torch.where(left_stance, foot_z[:, 1] - foot_z[:, 0], foot_z[:, 0] - foot_z[:, 1])
    scheduled_single = torch.where(
        left_stance,
        p_left * (1.0 - p_right),
        torch.where(right_stance, p_right * (1.0 - p_left), torch.zeros_like(p_left)),
    )
    excess = torch.clamp(clearance - max_h, min=0.0)
    return torch.tanh(excess / std) * scheduled_single * active.float() * locomotion_health(env)


def gait_symmetry_reward(env) -> torch.Tensor:
    """Reward alternating leg motion (gait phase difference).
    
    When legs alternate (one lifting, one landing), knee velocities have opposite signs.
    Product of opposite-sign velocities is negative → negate → positive reward.
    Normalized with tanh to [0, 1] range to match other reward terms.
    """
    robot = env.scene["robot"]
    names = robot.data.joint_names
    l_knee_id = names.index("l_knee_pitch_joint")
    r_knee_id = names.index("r_knee_pitch_joint")
    l_vel = robot.data.joint_vel[:, l_knee_id]
    r_vel = robot.data.joint_vel[:, r_knee_id]
    symmetry = -l_vel * r_vel  # opposite phase → positive

    command = env.command_manager.get_command("base_velocity")
    cmd_vel = torch.linalg.norm(command[:, :2], dim=1)
    cmd_yaw = torch.abs(command[:, 2])
    is_moving = (cmd_vel > 0.1) | (cmd_yaw > 0.1)
    # tanh normalize to [0, 1] — prevents reward explosion
    return torch.tanh(symmetry) * is_moving.float()


def stand_still_leg_symmetry_penalty(env, command_name: str = "base_velocity", threshold: float = 0.1) -> torch.Tensor:
    """Penalize leg joint asymmetry when standing still (fix feet front-back misalignment).

    When command is zero, penalize left-right difference in leg_pitch/knee/ankle_pitch.
    These joints determine front-back foot position — asymmetry = feet not aligned.
    Only active when standing still to avoid interfering with walking gait.
    """
    command = env.command_manager.get_command(command_name)
    cmd_vel = torch.linalg.norm(command[:, :2], dim=1)
    cmd_yaw = torch.abs(command[:, 2])
    is_still = (cmd_vel < threshold) & (cmd_yaw < threshold)

    robot = env.scene["robot"]
    names = robot.data.joint_names
    joint_pairs = [
        ("l_leg_pitch_joint", "r_leg_pitch_joint"),
        ("l_knee_pitch_joint", "r_knee_pitch_joint"),
        ("l_ankle_pitch_joint", "r_ankle_pitch_joint"),
        ("l_leg_roll_joint", "r_leg_roll_joint"),
        ("l_leg_yaw_joint", "r_leg_yaw_joint"),
    ]
    total_diff = torch.zeros(env.num_envs, device=env.device)
    for l_name, r_name in joint_pairs:
        l_id = names.index(l_name)
        r_id = names.index(r_name)
        total_diff += (robot.data.joint_pos[:, l_id] - robot.data.joint_pos[:, r_id]).abs()
    return torch.tanh(total_diff) * is_still.float()


def stand_still_foot_loading_symmetry_penalty(env, command_name: str = "base_velocity", threshold: float = 0.1) -> torch.Tensor:
    """Penalize asymmetric foot vertical loading when standing still.

    Both feet should share weight equally. Asymmetry = |Fz_l - Fz_r| / (Fz_l + Fz_r).
    Prevents center of pressure shifting to one foot.
    """
    command = env.command_manager.get_command(command_name)
    cmd_vel = torch.linalg.norm(command[:, :2], dim=1)
    cmd_yaw = torch.abs(command[:, 2])
    is_still = (cmd_vel < threshold) & (cmd_yaw < threshold)

    robot = env.scene["robot"]
    contact_sensor = env.scene["contact_forces"]
    foot_ids = [i for i, n in enumerate(robot.data.body_names) if "ankle_roll" in n]
    forces_z = contact_sensor.data.net_forces_w[:, foot_ids, 2]  # (num_envs, 2)
    total = (forces_z[:, 0] + forces_z[:, 1]).clamp(min=1.0)
    asymmetry = (forces_z[:, 0] - forces_z[:, 1]).abs() / total
    return torch.tanh(asymmetry) * is_still.float()


def joint_usage_balance_penalty(env, command_name: str = "base_velocity") -> torch.Tensor:
    """Penalize unequal leg motion (prevent one leg doing all the work).

    Normalize the difference by total leg motion so the penalty scales
    with relative asymmetry (not absolute speed) — prevents tanh saturation
    that made any slight imbalance max out at -0.3.
    """
    robot = env.scene["robot"]
    names = robot.data.joint_names
    l_ids = [i for i, n in enumerate(names) if n.startswith("l_") and ("leg" in n or "knee" in n or "ankle" in n)]
    r_ids = [i for i, n in enumerate(names) if n.startswith("r_") and ("leg" in n or "knee" in n or "ankle" in n)]
    l_motion = torch.sum(torch.abs(robot.data.joint_vel[:, l_ids]), dim=1)
    r_motion = torch.sum(torch.abs(robot.data.joint_vel[:, r_ids]), dim=1)
    total = l_motion + r_motion + 1e-6
    diff = torch.abs(l_motion - r_motion) / total  # normalized to [0, 1]
    command = env.command_manager.get_command(command_name)
    straight_walk = (torch.abs(command[:, 0]) > 0.1) & (torch.abs(command[:, 2]) < 0.1)
    return torch.tanh(diff * 2.0) * straight_walk.float()


def double_flight_penalty(env, command_name: str = "base_velocity") -> torch.Tensor:
    """Penalize both feet being airborne simultaneously (prevent jumping gait)."""
    robot = env.scene["robot"]
    contact_sensor = env.scene["contact_forces"]
    foot_ids = [i for i, n in enumerate(robot.data.body_names) if "ankle_roll" in n]
    forces = contact_sensor.data.net_forces_w[:, foot_ids, 2]

    both_air = (forces[:, 0] < 2.5) & (forces[:, 1] < 2.5)
    command = env.command_manager.get_command(command_name)
    active = (torch.abs(command[:, 0]) > 0.1) | (torch.abs(command[:, 2]) > 0.1)
    robot = env.scene["robot"]
    upright = -robot.data.projected_gravity_b[:, 2] > math.cos(0.60)
    return both_air.float() * active.float() * upright.float()


def prolonged_double_support_penalty(
    env,
    command_name: str = "base_velocity",
    sensor_cfg=None,
    grace_s: float = 0.08,
    saturation_s: float = 0.24,
) -> torch.Tensor:
    """Penalize standing through a phase that requires single support.

    A short grace interval admits contact compliance and imperfect toe-off;
    persistent two-foot support then ramps to one.  The state is reset on every
    episode reset and whenever the condition clears.
    """
    command = env.command_manager.get_command(command_name)
    active = (torch.abs(command[:, 0]) > 0.1) | (torch.abs(command[:, 2]) > 0.1)
    phase = env.command_manager.get_term(command_name).gait_phase
    intended_double, _, _ = gait_phase_masks(phase)
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]
    actual_double = torch.all(forces > 2.5, dim=1)
    invalid_double = active & (~intended_double) & actual_double
    if not hasattr(env, "_invalid_double_support_time"):
        env._invalid_double_support_time = torch.zeros(env.num_envs, device=env.device)
    just_reset = env.episode_length_buf <= 1
    env._invalid_double_support_time = torch.where(
        invalid_double & (~just_reset),
        env._invalid_double_support_time + env.step_dt,
        torch.zeros_like(env._invalid_double_support_time),
    )
    return torch.clamp(
        (env._invalid_double_support_time - grace_s) / (saturation_s - grace_s), min=0.0, max=1.0
    ) * locomotion_health(env)


def reward_cost_curriculum(env, initial_scale: float = 0.15) -> torch.Tensor:
    """Scale smoothness costs from low to full strength over 300 rollouts."""
    progress = min(float(env.common_step_counter) / float(COMMAND_CURRICULUM_STEPS), 1.0)
    return torch.tensor(initial_scale + (1.0 - initial_scale) * progress, device=env.device)


def scheduled_action_rate_l2(env, initial_scale: float = 0.15) -> torch.Tensor:
    return mdp.action_rate_l2(env) * reward_cost_curriculum(env, initial_scale)


def scheduled_joint_acc_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), initial_scale: float = 0.15):
    return mdp.joint_acc_l2(env, asset_cfg=asset_cfg) * reward_cost_curriculum(env, initial_scale)


##
# Physics preset for Bumi contact density
##


@configclass
class BumiPhysicsCfg(PresetCfg):
    # Allocate extra PhysX contact-pair capacity for parallel height-field environments.
    default = PhysxCfg(
        gpu_max_rigid_patch_count=10 * 2**15,
        gpu_total_aggregate_pairs_capacity=2**22,
    )
    physx = default


##
# Rewards — adapted from H1Rewards, with stronger stepping incentive
##


@configclass
class BumiRewards(RewardsCfg):
    """Reward terms for the Bumi MDP."""

    # An early fall incurs a penalty, while every valid
    # upright control step earns a health reward.  This makes shortening an
    # episode strictly worse instead of avoiding accumulated style costs.
    termination_penalty = RewTerm(func=early_termination_penalty, weight=-100.0)
    upright_survival = RewTerm(func=upright_survival_reward, weight=1.5)
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.25)
    track_lin_vel_xy_exp = RewTerm(
        func=healthy_track_lin_vel_xy_exp,
        weight=2.5,
        params={"command_name": "base_velocity", "std": 0.35},
    )
    track_ang_vel_z_exp = RewTerm(
        func=healthy_track_ang_vel_z_exp, weight=2.0, params={"command_name": "base_velocity", "std": 0.35}
    )
    curved_velocity_tracking = RewTerm(
        func=coupled_curve_tracking_reward,
        weight=1.4,
        params={"command_name": "base_velocity", "linear_std": 0.35, "yaw_std": 0.35},
    )
    stand_velocity = RewTerm(func=stand_velocity_reward, weight=1.0, params={"command_name": "base_velocity"})
    turn_linear_drift = RewTerm(
        func=turn_linear_drift_penalty, weight=-0.5, params={"command_name": "base_velocity"}
    )
    lateral_velocity_error = RewTerm(
        func=lateral_velocity_error_penalty,
        weight=-0.35,
        params={"command_name": "base_velocity", "threshold": 0.1, "std": 0.18},
    )
    feet_air_time = RewTerm(
        func=conditional_feet_air_time,
        weight=0.85,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "min_t": 0.04,
            "max_t": 0.175,
        },
    )
    # One common gait reward covers straight, curved and in-place turning.  A
    # separate turn bonus previously double-counted the same event.
    turning_feet_air_time_bonus = None
    standing_turn_tracking_bonus = None
    windowed_foot_height = RewTerm(
        func=windowed_foot_height,
        weight=0.85,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "target_h": 0.035,
            "std": 0.018,
        },
    )
    turning_swing_foot_height = RewTerm(
        func=turning_swing_foot_height_reward,
        weight=0.65,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "target_h": 0.040,
            "std": 0.015,
            "stance_slip_std": 0.12,
        },
    )
    excessive_swing_height = RewTerm(
        func=excessive_swing_height_penalty,
        weight=-0.35,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "max_h": 0.070,
            "std": 0.025,
        },
    )

    base_height_penalty = RewTerm(
        func=base_height_penalty,
        weight=-1.5,
        params={"threshold": 0.34},
    )
    # Penalize yaw drift when command is straight (reinforce straight walking)
    yaw_drift_penalty = RewTerm(
        func=yaw_drift_penalty,
        weight=-0.5,
        params={"command_name": "base_velocity", "threshold": 0.1},
    )
    # Measure cross-steps from the feet in the yaw-aligned body frame.
    leg_adduction_penalty = None
    foot_width_error = RewTerm(
        func=foot_width_error_penalty,
        weight=-0.45,
        params={"nominal_width": NOMINAL_FOOT_WIDTH_M, "tolerance": 0.050, "std": 0.050},
    )
    foot_lateral_corridor = RewTerm(
        func=foot_lateral_corridor_penalty,
        weight=-0.55,
        params={"inner": 0.030, "outer": 0.170, "std": 0.040},
    )
    foot_cross_midline = RewTerm(
        func=foot_cross_midline_penalty,
        weight=-1.0,
        params={"margin": 0.015, "std": 0.030},
    )
    swing_foot_lateral_excursion = RewTerm(
        func=swing_foot_lateral_excursion_penalty,
        weight=-0.65,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "straight_tolerance": 0.060,
            "turn_tolerance": 0.075,
            "std": 0.040,
        },
    )

    # The positive height window already rejects shuffling and over-lifting.
    # Keeping a second continuous clearance cost made early termination pay.
    foot_clearance_penalty = None
    # Penalize large acceleration (smooth deceleration when stopping, prevents back-kick)

    acceleration_penalty = RewTerm(
        func=acceleration_penalty,
        weight=-0.05,
    )


    gait_symmetry = RewTerm(
        func=alternating_contact_gait_reward,
        weight=1.75,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "contact_threshold": 2.5,
            "contact_softness": 0.75,
            "clearance_target": 0.035,
            "clearance_std": 0.018,
            "stance_slip_std": 0.15,
        },
    )


    joint_usage_balance = RewTerm(
        func=joint_usage_balance_penalty,
        weight=-0.10,
        params={"command_name": "base_velocity"},
    )

    double_flight = RewTerm(
        func=double_flight_penalty,
        weight=-0.5,
        params={"command_name": "base_velocity"},
    )
    prolonged_double_support = RewTerm(
        func=prolonged_double_support_penalty,
        weight=-0.6,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "grace_s": 0.08,
            "saturation_s": 0.24,
        },
    )

    turning_gait_symmetry = None
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
        },
    )

    stand_still_penalty = RewTerm(
        func=stand_still_penalty,
        weight=-0.15,
        params={"command_name": "base_velocity", "threshold": 0.1},
    )

    stand_still_leg_symmetry = RewTerm(
        func=stand_still_leg_symmetry_penalty,
        weight=-0.25,
        params={"command_name": "base_velocity", "threshold": 0.1},
    )

    stand_still_foot_loading_symmetry = RewTerm(
        func=stand_still_foot_loading_symmetry_penalty,
        weight=-0.20,
        params={"command_name": "base_velocity", "threshold": 0.1},
    )
    stand_still_motion = RewTerm(
        func=stand_still_motion_penalty,
        weight=-0.02,
        params={"command_name": "base_velocity", "threshold": 0.1, "dead_zone": 1.0},
    )
    stand_pose = RewTerm(
        func=stand_still_pose_reward,
        weight=1.0,
        params={"command_name": "base_velocity", "threshold": 0.1, "std": 0.5},
    )
    # Penalize ankle joint limits
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_ankle_.*_joint")},
    )
    # Penalize deviation from default of joints not essential for locomotion
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.10,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_leg_yaw_joint", ".*_leg_roll_joint"])},
    )
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_arm_.*_joint", ".*_elbow_.*_joint"])},
    )
    joint_deviation_torso = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="waist_yaw_joint")},
    )


##
# Rough environment (base for flat)
##


@configclass
class BumiRoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    rewards: BumiRewards = BumiRewards()

    def __post_init__(self):
        super().__post_init__()
        # 200 Hz physics and 100 Hz policy/control update.
        self.sim.dt = PHYSICS_DT
        self.sim.gravity = (0.0, 0.0, -9.81)
        self.decimation = DECIMATION
        self.sim.render_interval = self.decimation
        self.actions.joint_pos = DelayedFilteredJointPositionActionCfg(
            asset_name="robot", joint_names=[".*"], scale=ACTION_SCALE, use_default_offset=True,
            delay_steps_min=ACTION_DELAY_STEPS[0], delay_steps_max=ACTION_DELAY_STEPS[1],
            cutoff_freq_range_hz=ACTION_CUTOFF_HZ, target_strength_range=ACTION_STRENGTH, control_dt=CONTROL_DT,
            clip={".*_leg_roll_joint": (-0.15, 0.15)},  # Bound hip roll targets to limit leg crossings.
        )
        self.commands.base_velocity.class_type = "bumi_locomotion.bumi_command_term:BumiVelocityCommand"
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.rel_heading_envs = 0.0
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.ranges.heading = None
        self.commands.base_velocity.vel_yaw_success_threshold = 0.35
        self.commands.base_velocity.resampling_time_range = (3.0, 7.0)
        self.scene.robot = BUMI_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # Bumi has no terrain-height sensor. Keep the policy proprioceptive so
        # flat checkpoints can be fine-tuned on rough terrain unchanged.
        self.scene.height_scanner = None
        self.observations.policy.height_scan = None
        self.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/Geometry/.*"
        self.scene.contact_forces.update_period = PHYSICS_DT
        self.scene.contact_forces.history_length = 3
        self.scene.contact_forces.track_air_time = True
        # Make air/contact timers engine-independent.  Leaving this at the
        # backend default made Newton count arbitrarily small forces as contact.
        self.scene.contact_forces.force_threshold = 2.5
        self.observations.policy.gait_phase = ObsTerm(func=gait_phase_observation)

        # Model sensor white noise and a separate bias sampled at reset.
        self.observations.policy.base_lin_vel.noise = NoiseModelWithAdditiveBiasCfg(
            noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.015, operation="add"),
            bias_noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.025, operation="abs"),
        )
        self.observations.policy.base_ang_vel.noise = NoiseModelWithAdditiveBiasCfg(
            noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.010, operation="add"),
            bias_noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.015, operation="abs"),
        )
        self.observations.policy.projected_gravity.noise = NoiseModelWithAdditiveBiasCfg(
            noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.008, operation="add"),
            bias_noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.010, operation="abs"),
        )
        self.observations.policy.joint_pos.noise = NoiseModelWithAdditiveBiasCfg(
            noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.002, operation="add"),
            bias_noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.003, operation="abs"),
        )
        self.observations.policy.joint_vel.noise = NoiseModelWithAdditiveBiasCfg(
            noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.050, operation="add"),
            bias_noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.020, operation="abs"),
        )

        # Mild terrain scaled to Bumi's 0.30 m leg length.
        terrain = self.scene.terrain.terrain_generator
        if terrain is not None:
            terrain.size = (6.0, 6.0)
            terrain.horizontal_scale = 0.05
            terrain.vertical_scale = 0.0025
            # Phase 2 uses one 2048-environment PPO population.  Five of the
            # twenty terrain columns are flat and the remaining fifteen are
            # rough, so flat and rough samples are mixed in the same rollout
            # buffer and optimized by the same PPO updates.
            terrain.sub_terrains["flat"] = MeshPlaneTerrainCfg(proportion=0.25)
            terrain.sub_terrains["pyramid_stairs"].proportion = 0.15
            terrain.sub_terrains["pyramid_stairs_inv"].proportion = 0.15
            terrain.sub_terrains["boxes"].proportion = 0.15
            terrain.sub_terrains["random_rough"].proportion = 0.15
            terrain.sub_terrains["hf_pyramid_slope"].proportion = 0.075
            terrain.sub_terrains["hf_pyramid_slope_inv"].proportion = 0.075
            terrain.sub_terrains["random_rough"].noise_range = (0.0, 0.025)
            terrain.sub_terrains["random_rough"].noise_step = 0.005
            terrain.sub_terrains["pyramid_stairs"].step_height_range = (0.01, 0.04)
            terrain.sub_terrains["pyramid_stairs_inv"].step_height_range = (0.01, 0.04)
            terrain.sub_terrains["boxes"].grid_height_range = (0.005, 0.035)
            terrain.sub_terrains["hf_pyramid_slope"].slope_range = (0.0, 0.12)
            terrain.sub_terrains["hf_pyramid_slope_inv"].slope_range = (0.0, 0.12)

        # Contact, payload, CoM, controller and disturbance randomization.
        self.events.physics_material.params["static_friction_range"] = (0.45, 1.15)
        self.events.physics_material.params["dynamic_friction_range"] = (0.40, 1.05)
        self.events.physics_material.params["restitution_range"] = (0.0, 0.04)
        self.events.physics_material.params["make_consistent"] = True
        self.events.add_base_mass.params["asset_cfg"].body_names = "base_link"
        self.events.add_base_mass.params["mass_distribution_params"] = (0.90, 1.10)
        self.events.add_base_mass.params["operation"] = "scale"
        self.events.add_base_mass.params["recompute_inertia"] = True
        self.events.reset_robot_joints.params["position_range"] = (0.92, 1.08)
        self.events.reset_robot_joints.params["velocity_range"] = (-0.05, 0.05)
        self.events.base_com = EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
                "com_range": {"x": (-0.018, 0.018), "y": (-0.018, 0.018), "z": (-0.010, 0.010)},
            },
        )
        self.events.randomize_actuator_gains = EventTerm(
            func=mdp.randomize_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "stiffness_distribution_params": (0.85, 1.15),
                "damping_distribution_params": (0.80, 1.20),
                "operation": "scale",
            },
        )
        self.events.randomize_link_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "mass_distribution_params": (0.95, 1.05),
                "operation": "scale",
                "recompute_inertia": True,
            },
        )
        self.events.randomize_link_inertia = EventTerm(
            func=mdp.randomize_rigid_body_inertia,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "inertia_distribution_params": (0.90, 1.10),
                "operation": "scale",
                "diagonal_only": True,
            },
        )
        self.events.randomize_joint_dynamics = EventTerm(
            func=mdp.randomize_joint_parameters,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "friction_distribution_params": (0.75, 1.25),
                "armature_distribution_params": (0.80, 1.20),
                "operation": "scale",
            },
        )
        self.events.base_external_force_torque.params["asset_cfg"].body_names = ".*base_link"
        self.events.push_robot.interval_range_s = (4.0, 8.0)
        self.events.push_robot.params["velocity_range"] = {
            "x": (-0.35, 0.35), "y": (-0.25, 0.25), "yaw": (-0.35, 0.35)
        }
        # Enable undesired contacts penalty on knees/legs (prevent kneeling crawl)
        self.rewards.undesired_contacts = RewTerm(
            func=mdp.undesired_contacts,
            weight=-1.0,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_(knee_pitch|leg_pitch|leg_roll|leg_yaw)_link"), "threshold": 1.0},
        )
        self.rewards.flat_orientation_l2.weight = -1.75
        self.rewards.dof_torques_l2.weight = -2.0e-5
        # Smoothness must not suppress the first real step.  Ramp it over the
        # same 300-rollout bootstrap used by the command distribution.
        self.rewards.action_rate_l2.func = scheduled_action_rate_l2
        self.rewards.action_rate_l2.params = {"initial_scale": 0.15}
        self.rewards.action_rate_l2.weight = -0.01
        self.rewards.dof_acc_l2.func = scheduled_joint_acc_l2
        self.rewards.dof_acc_l2.params = {
            "asset_cfg": SceneEntityCfg("robot"),
            "initial_scale": 0.15,
        }
        self.rewards.dof_acc_l2.weight = -1.0e-8
        self.commands.base_velocity.ranges.lin_vel_x = (-0.8, 0.8)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.8, 0.8)
        self.terminations.base_contact.params["sensor_cfg"].body_names = ".*base_link"
        self.terminations.bad_orientation = DoneTerm(
            func=mdp.bad_orientation,
            params={"limit_angle": 0.85},
        )
        self.terminations.low_base_height = DoneTerm(
            func=base_height_below_feet,
            params={"minimum_height": 0.24},
        )
        # Keep slow episodes active so the policy can practice balance.
        self.terminations.stand_still = None

        self.scene.num_envs = 2048


##
# Flat environment
##


@configclass
class BumiFlatEnvCfg(BumiRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # Use a plane for first-stage velocity tracking.
        self.scene.terrain.terrain_type = "plane"
        self.scene.height_scanner = None
        self.observations.policy.height_scan = None
        self.curriculum.terrain_levels = None


        self.scene.num_envs = 2048


##
# Play environment
##


@configclass
class BumiFlatEnvCfg_PLAY(BumiFlatEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None


@configclass
class BumiRoughEnvCfg_PLAY(BumiRoughEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
