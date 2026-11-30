"""Runtime implementation of Bumi's delayed and filtered joint action.

This module is intentionally imported only after the selected Isaac Lab
visualizer/runtime has started.  See :mod:`bumi_locomotion.bumi_actions`.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from .bumi_actions import DelayedFilteredJointPositionActionCfg


class DelayedFilteredJointPositionAction(JointPositionAction):
    """Position target with per-episode latency, bandwidth and gain variation."""

    cfg: "DelayedFilteredJointPositionActionCfg"

    def __init__(self, cfg: "DelayedFilteredJointPositionActionCfg", env: "ManagerBasedEnv") -> None:
        super().__init__(cfg, env)
        if cfg.delay_steps_min < 0 or cfg.delay_steps_max < cfg.delay_steps_min:
            raise ValueError("Require 0 <= delay_steps_min <= delay_steps_max")
        if cfg.control_dt <= 0.0:
            raise ValueError("control_dt must be positive")

        self._buffer: deque[torch.Tensor] = deque(maxlen=cfg.delay_steps_max + 1)
        neutral = self._neutral_target()
        for _ in range(cfg.delay_steps_max + 1):
            self._buffer.append(neutral.clone())

        self._delay = torch.empty(env.num_envs, device=env.device, dtype=torch.long)
        self._cutoff = torch.empty(env.num_envs, 1, device=env.device)
        self._strength = torch.empty(env.num_envs, 1, device=env.device)
        self._filtered = neutral.clone()
        self._sample_domain(torch.arange(env.num_envs, device=env.device))

    def _neutral_target(self) -> torch.Tensor:
        if isinstance(self._offset, torch.Tensor):
            return self._offset.clone()
        return torch.full_like(self._processed_actions, float(self._offset))

    def _sample_domain(self, env_ids: torch.Tensor) -> None:
        count = len(env_ids)
        self._delay[env_ids] = torch.randint(
            self.cfg.delay_steps_min,
            self.cfg.delay_steps_max + 1,
            (count,),
            device=self.device,
        )
        f0, f1 = self.cfg.cutoff_freq_range_hz
        self._cutoff[env_ids] = torch.empty(count, 1, device=self.device).uniform_(f0, f1)
        s0, s1 = self.cfg.target_strength_range
        self._strength[env_ids] = torch.empty(count, 1, device=self.device).uniform_(s0, s1)

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        neutral = self._neutral_target()
        target = neutral + self._strength * (self._processed_actions - neutral)
        alpha = 1.0 - torch.exp(-2.0 * math.pi * self._cutoff * self.cfg.control_dt)
        self._filtered = alpha * target + (1.0 - alpha) * self._filtered
        self._buffer.append(self._filtered.clone())

        delayed = self._filtered.clone()
        buffer_list = list(self._buffer)
        for delay in range(self.cfg.delay_steps_min, self.cfg.delay_steps_max + 1):
            mask = self._delay == delay
            if torch.any(mask):
                delayed[mask] = buffer_list[-(delay + 1)][mask]
        self._processed_actions = delayed

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if ids.numel() == 0:
            return
        neutral = self._neutral_target()
        self._filtered[ids] = neutral[ids]
        for item in self._buffer:
            item[ids] = neutral[ids]
        self._sample_domain(ids)
