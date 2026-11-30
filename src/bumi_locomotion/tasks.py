"""Gym task registrations and RSL-RL PPO configurations for Bumi."""

import gymnasium as gym
from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from .bumi_env_cfg import BumiFlatEnvCfg, BumiFlatEnvCfg_PLAY, BumiRoughEnvCfg, BumiRoughEnvCfg_PLAY
from .bumi_specs import ACTION_CLIP


##
# RSL-RL PPO configuration adapted for Bumi and the shared sim2sim contract
##


@configclass
class BumiRoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # 2048 envs x 1024 control steps = 2,097,152 transitions/update.
    num_steps_per_env = 1024
    max_iterations = 3000
    save_interval = 50
    experiment_name = "bumi_rough"
    clip_actions = ACTION_CLIP
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.35, std_type="log"),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[1024, 512, 256],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.003,
        # Reuse each on-policy rollout for five shuffled PPO passes, then
        # discard it and collect a fresh rollout with the updated policy.
        num_learning_epochs=5,
        num_mini_batches=128,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.96,
        desired_kl=0.008,
        max_grad_norm=0.3,
    )


@configclass
class BumiFlatPPORunnerCfg(BumiRoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 2000
        self.experiment_name = "bumi_flat"


##
# Register Gym environments
##

gym.register(
    id="Isaac-Velocity-Flat-Bumi",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": BumiFlatEnvCfg,
        "rsl_rl_cfg_entry_point": BumiFlatPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Velocity-Rough-Bumi",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": BumiRoughEnvCfg,
        "rsl_rl_cfg_entry_point": BumiRoughPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Velocity-Rough-Bumi-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": BumiRoughEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": BumiRoughPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Velocity-Flat-Bumi-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": BumiFlatEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": BumiFlatPPORunnerCfg,
    },
)
