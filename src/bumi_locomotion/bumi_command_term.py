"""Runtime implementation of Bumi's curriculum velocity command.

The class stays behind a lazy string reference so Kit can initialize before
Isaac Lab imports the command implementation and its USD dependencies.
"""

from __future__ import annotations

import torch
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand

from .bumi_specs import (
    COMMAND_CURRICULUM_STEPS,
    COMMAND_LINEAR_ACCEL_LIMIT,
    COMMAND_YAW_ACCEL_LIMIT,
)


class BumiVelocityCommand(UniformVelocityCommand):
    """Sample straight, in-place and curved commands with a bootstrap curriculum."""

    CURRICULUM_STEPS = COMMAND_CURRICULUM_STEPS

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        # A stateful clock survives command slewing and is reset explicitly on
        # episode/command resampling. Deriving phase from episode length made
        # the desired leg jump whenever walking frequency changed.
        self.gait_phase = torch.zeros(self.num_envs, device=self.device)

    def _resample_command(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        count = len(ids)
        progress = min(float(self._env.common_step_counter) / self.CURRICULUM_STEPS, 1.0)
        stand_probability = 0.30 - 0.15 * progress
        forward_probability = 0.30 - 0.10 * progress
        backward_probability = 0.10 + 0.05 * progress
        turn_probability = 0.15 + 0.05 * progress
        forward_boundary = stand_probability + forward_probability
        backward_boundary = forward_boundary + backward_probability
        turn_boundary = backward_boundary + turn_probability

        random = torch.rand(count, device=self.device)
        speed_min = 0.10 + 0.05 * progress
        speed_max = 0.30 + 0.45 * progress
        yaw_min = 0.12 + 0.08 * progress
        yaw_max = 0.35 + 0.40 * progress
        speed = torch.empty(count, device=self.device).uniform_(speed_min, speed_max)
        yaw = torch.empty(count, device=self.device).uniform_(yaw_min, yaw_max)
        yaw_sign = torch.where(torch.rand(count, device=self.device) < 0.5, -1.0, 1.0)

        if not hasattr(self, "target_command_b"):
            self.target_command_b = torch.zeros_like(self.vel_command_b)
        self.target_command_b[ids] = 0.0
        self.gait_phase[ids] = 0.0
        forward = (random >= stand_probability) & (random < forward_boundary)
        backward = (random >= forward_boundary) & (random < backward_boundary)
        turning = (random >= backward_boundary) & (random < turn_boundary)
        curved = random >= turn_boundary
        curved_forward = torch.rand(count, device=self.device) < (0.80 - 0.15 * progress)

        self.target_command_b[ids[forward], 0] = speed[forward]
        self.target_command_b[ids[backward], 0] = -speed[backward]
        self.target_command_b[ids[turning], 2] = yaw[turning] * yaw_sign[turning]
        curved_x_sign = torch.where(curved_forward, 1.0, -1.0)
        self.target_command_b[ids[curved], 0] = speed[curved] * curved_x_sign[curved]
        # Avoid near-pivot samples being mislabeled as curved locomotion.
        curved_yaw = torch.minimum(yaw, 0.25 + 0.55 * speed)
        self.target_command_b[ids[curved], 2] = curved_yaw[curved] * yaw_sign[curved]
        self.is_standing_env[ids] = random < stand_probability
        self.is_heading_env[ids] = False

    def _update_command(self):
        """Slew toward the sampled command instead of applying an ideal step."""
        if not hasattr(self, "target_command_b"):
            self.target_command_b = self.vel_command_b.clone()
        step = self._env.step_dt
        limits = torch.tensor(
            [COMMAND_LINEAR_ACCEL_LIMIT, COMMAND_LINEAR_ACCEL_LIMIT, COMMAND_YAW_ACCEL_LIMIT],
            device=self.device,
        ) * step
        delta = torch.clamp(self.target_command_b - self.vel_command_b, min=-limits, max=limits)
        self.vel_command_b += delta
        active = (torch.abs(self.vel_command_b[:, 0]) > 0.1) | (torch.abs(self.vel_command_b[:, 2]) > 0.1)
        frequency = 1.25 + 0.55 * torch.clamp(torch.abs(self.vel_command_b[:, 0]), 0.0, 1.0)
        self.gait_phase = torch.remainder(self.gait_phase + frequency * step * active.float(), 1.0)
        self.gait_phase = torch.where(active, self.gait_phase, torch.zeros_like(self.gait_phase))
