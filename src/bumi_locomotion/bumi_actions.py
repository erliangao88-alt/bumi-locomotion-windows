"""Configuration for Bumi's realistic position-command action term.

Keep the implementation in :mod:`bumi_locomotion.bumi_action_term` behind Isaac Lab's lazy
``class_type`` resolver.  Importing ``JointPositionAction`` while environment
configuration is parsed loads ``pxr`` before Kit starts and breaks the native
Isaac Lab GUI on Windows.
"""

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.utils.configclass import configclass

from .bumi_specs import ACTION_CUTOFF_HZ, ACTION_DELAY_STEPS, ACTION_STRENGTH, CONTROL_DT

@configclass
class DelayedFilteredJointPositionActionCfg(JointPositionActionCfg):
    """Configuration for Bumi's provisional command-channel approximation."""

    class_type: type | str = "bumi_locomotion.bumi_action_term:DelayedFilteredJointPositionAction"
    delay_steps_min: int = ACTION_DELAY_STEPS[0]
    delay_steps_max: int = ACTION_DELAY_STEPS[1]
    cutoff_freq_range_hz: tuple[float, float] = ACTION_CUTOFF_HZ
    target_strength_range: tuple[float, float] = ACTION_STRENGTH
    control_dt: float = CONTROL_DT
