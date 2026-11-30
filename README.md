# Bumi Locomotion for Windows

![Bumi humanoid in an Isaac Sim viewport, with the iteration-800 walking policy](media/cover.png)

Drive a 21-joint Bumi humanoid with the keyboard, then train a walking policy of your own. This Windows project brings together a PPO training task, the **iteration-800 flat-ground policy**, and the robot model in both URDF and simulation-ready OpenUSD. Training runs on Newton MJWarp in Isaac Lab. Interactive playback opens a native Isaac Sim window.

[Windows setup](docs/WINDOWS.md) · [Checkpoint and checksum](checkpoints/README.md) · [Robot model and credits](docs/MODEL.md) · [Validation](docs/VALIDATION.md)

## Watch the policy walk

![Third-person playback of the trained Bumi walking across a flat floor](media/bumi-walk.gif)

The iteration-800 policy received a forward command of **0.40 m/s** and a yaw-rate command of zero. In the **6.4 seconds** shown, the robot moved **2.50 m horizontally**. The full 7.2-second simulated rollout completed without a reset. The camera follows Bumi from the side so you can see foot placement and weight transfer. [Watch or download the 720p MP4](media/bumi-walk.mp4)

## Try it on Windows

Start with the [Windows setup guide](docs/WINDOWS.md) to install the pinned Isaac Lab environment with Newton, RSL-RL and native Kit. If you already have it, activate its Python environment and run:

```powershell
git clone https://github.com/erliangao88-alt/bumi-locomotion-windows.git
cd bumi-locomotion-windows
.\run.cmd check
.\run.cmd demo
```

**Click the simulator viewport.** Press **W / S** to walk forward or backward and **A / D** to turn left or right. Combine the keys to walk a curve. Release them to request a stop, press **R** to reset or **Esc** to exit. The demo loads the bundled checkpoint, so you can try it before training.

## Train a policy

Run one short PPO update to test your setup. This uses **four simulated robots** and writes a fresh checkpoint.

```powershell
.\run.cmd smoke
```

The full flat-ground recipe trains a velocity-conditioned gait using forward speed and yaw commands, alternating foot contacts, swing clearance and balance. A second configuration supports continued training on mixed terrain. The policy maps **77 observations to 21 joint actions**. The [training guide](docs/WINDOWS.md#connect-this-project) gives the commands for both stages.

| Start here | What you can inspect |
| --- | --- |
| [Policy and task registration](src/bumi_locomotion/tasks.py) | Flat and rough training tasks, actor/critic networks and PPO settings |
| [Environment and rewards](src/bumi_locomotion/bumi_env_cfg.py) | Command sampling, observations, terrain, foot contacts and reward terms |
| [Robot configuration](src/bumi_locomotion/bumi_asset.py) | Articulation, actuator parameters and starting pose |
| [Keyboard playback](src/bumi_locomotion/play.py) | The native viewer, velocity-command interface and camera |
| [Official Bumi URDF](assets/vendor/bumi/urdf/BUMI_V3.0_260119.urdf) | Original robot description with 22 accompanying meshes |

## Model and license

Bumi was developed by **Noetix Robotics**. This independent project uses the URDF and meshes published in the company's official repository. The original files, copyright and BSD 3-Clause license are included. Noetix also provides the [original download](https://noetix-docs.oss-cn-beijing.aliyuncs.com/bumi/Bumi_URDF.zip) and its own [Isaac Lab training framework](https://github.com/Noetix-Robotics/noetix_bumi_lab). [Model provenance and simulation adjustments](docs/MODEL.md)

Original project code and the locally trained policy are available under the [MIT License](LICENSE). The vendor assets and Isaac Lab-derived code retain their [upstream notices](THIRD_PARTY.md). The demonstrated performance is from simulation. The actuator settings used for training are provisional.
