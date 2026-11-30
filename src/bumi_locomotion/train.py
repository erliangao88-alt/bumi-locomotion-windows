"""Train Bumi's flat or rough terrain task with the Isaac Lab RSL-RL CLI.

Usage:
  python -m bumi_locomotion.train --task TASK --rl_library rsl_rl [OPTIONS] physics=newton_mjwarp

Tasks:
  Isaac-Velocity-Flat-Bumi    Train on a plane.
  Isaac-Velocity-Rough-Bumi   Train with the mixed-terrain curriculum.

Common Isaac Lab options:
  --num_envs N                Number of parallel environments.
  --max_iterations N          Number of PPO updates.
  --checkpoint PATH           Continue from an RSL-RL training checkpoint.
  --visualizer none           Run without a graphical window.

Pass environment and agent settings as Hydra overrides (e.g. agent.num_steps_per_env=32).
"""

import sys


def main() -> int:
    if not sys.argv[1:] or any(arg in ("-h", "--help") for arg in sys.argv[1:]):
        print(__doc__)
        return 0 if sys.argv[1:] else 2
    from . import tasks  # Register tasks before Isaac Lab parses command-line options.
    from isaaclab_rl.entrypoints import run_train_cli

    return run_train_cli()


if __name__ == "__main__":
    raise SystemExit(main())
