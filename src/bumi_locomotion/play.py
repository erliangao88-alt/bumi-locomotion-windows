"""Drive the flat-ground Bumi policy in a native Isaac Sim Kit window."""

import argparse
from importlib.metadata import version
from pathlib import Path
import sys

TASK = "Isaac-Velocity-Flat-Bumi-Play"


def main():
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab_tasks.utils import setup_preset_cli
    from bumi_locomotion import tasks  # noqa: F401 - register before preset discovery

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/model_800.pt"))
    parser.add_argument("--move-speed", type=float, default=0.4, help="W/S command in m/s")
    parser.add_argument("--turn-speed", type=float, default=0.5, help="A/D command in rad/s")
    parser.add_argument("--walk-seconds", type=float, metavar="SECONDS",
                        help="Walk straight for this much simulation time, then close.")
    add_launcher_args(parser)
    args, overrides = setup_preset_cli(parser, agent_library="rsl_rl")
    if args.walk_seconds is not None and (not 0 < args.walk_seconds < float("inf")):
        parser.error("--walk-seconds must be a positive finite number.")
    if args.visualizer is None:
        args.visualizer = ["kit"]
    if args.visualizer != ["kit"]:
        parser.error("Interactive keyboard playback requires --visualizer kit.")
    if not args.checkpoint.is_file():
        parser.error(f"Cannot find checkpoint {args.checkpoint}. Pass --checkpoint PATH.")
    checkpoint = args.checkpoint.resolve()
    if not any(item.startswith("physics=") for item in overrides):
        overrides.append("physics=newton_mjwarp")
    sys.argv = [sys.argv[0], *overrides]

    import gymnasium as gym
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils.hydra import hydra_task_config
    from rsl_rl.runners import OnPolicyRunner

    @hydra_task_config(TASK, "rsl_rl_cfg_entry_point", play_mode=True)
    def play(env_cfg, agent_cfg):
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, version("rsl-rl-lib"))
        env_cfg.scene.num_envs = 1
        env_cfg.seed = 42
        env_cfg.commands.base_velocity.debug_vis = False
        if args.device:
            env_cfg.sim.device = args.device
        with launch_simulation(env_cfg, args):
            import carb.input
            import omni.appwindow

            wrapped = RslRlVecEnvWrapper(gym.make(TASK, cfg=env_cfg))
            env = wrapped.unwrapped
            robot = env.scene["robot"]
            command = env.command_manager.get_term("base_velocity")
            keys = set()
            reset, finished = False, False

            def on_key(event, *_):
                nonlocal reset, finished
                key = event.input.name
                if event.type == carb.input.KeyboardEventType.KEY_PRESS:
                    keys.add(key)
                    if key == "R":
                        reset = True
                    if key == "ESCAPE":
                        finished = True
                elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
                    keys.discard(key)
                return True

            interface = carb.input.acquire_input_interface()
            keyboard = omni.appwindow.get_default_app_window().get_keyboard()
            subscription = interface.subscribe_to_keyboard_events(keyboard, on_key)
            try:
                runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=env.device)
                policy = runner.get_inference_policy(device=env.device)
                saved = torch.load(checkpoint, map_location=env.device, weights_only=True)
                policy.load_state_dict(saved["actor_state_dict"])
                print(f"Loaded {checkpoint.name}, iteration {saved['iter']}. "
                      "W/S walk, A/D turn, R reset, Esc quit.", flush=True)
                step = 0
                with torch.inference_mode():
                    while not finished and env.sim.is_headless_or_exist_active_visualizer():
                        if args.walk_seconds is not None and step * env.step_dt >= args.walk_seconds:
                            break
                        if reset:
                            wrapped.reset()
                            reset = False
                        forward = 1 if args.walk_seconds is not None else ("W" in keys) - ("S" in keys)
                        command.target_command_b[0, 0] = args.move_speed * forward
                        command.target_command_b[0, 1] = 0.0
                        command.target_command_b[0, 2] = args.turn_speed * (("A" in keys) - ("D" in keys))
                        command.is_standing_env[:] = False
                        command.is_heading_env[:] = False
                        command.time_left[:] = 1e9
                        if step % 5 == 0:
                            x, y, _ = robot.data.root_pos_w.torch[0].tolist()
                            env.sim.set_camera_view((x + 1.0, y - 1.7, 0.85), (x, y, 0.45))
                        wrapped.step(policy(wrapped.get_observations()))
                        step += 1
                print(f"Played {step} control steps ({step * env.step_dt:.2f} simulated seconds).")
            finally:
                interface.unsubscribe_to_keyboard_events(keyboard, subscription)
                wrapped.close()

    play()


if __name__ == "__main__":
    main()
