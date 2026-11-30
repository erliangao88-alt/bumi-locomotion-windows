# Release validation

## Fresh-copy training

The runtime model and Python source were copied to a clean directory on the reference Windows 11 machine. The test reused the installed simulator environment. The Python module path pointed to the new source directory, and the model loaded from the bundled relative asset path.

| Check | Observed result |
| --- | --- |
| CPU numerical checks | Velocity tracking, lateral-error sensitivity and alternating foot contacts passed |
| USD composition | All 9 layers resolved locally. The default model contained 22 rigid bodies, 21 revolute joints and 22 colliders |
| GPU training | 4 environments × 32 steps produced 128 transitions. PPO completed one update with 4 minibatches and wrote a checkpoint |
| Fresh checkpoint | Loaded on CPU with finite actor and critic parameters, saved optimizer state, 77 observation inputs and 21 action outputs |
| Training configuration | Flat and rough task configs resolved. 2,047 numerical, boolean and null fields across the two environments and PPO configs matched the original local project |

One PPO update checks that simulation, sampling, optimization and saving work together. The supplied [iteration-800 policy](../checkpoints/README.md) came from the original longer flat-ground run. Mixed-terrain performance has not been benchmarked for this release.

## Recorded policy

The demo uses a single simulated Bumi with the public policy weights. An external camera in Isaac Sim Kit captured the robot running under the Newton MJWarp backend. With a constant forward command of 0.40 m/s and zero commanded yaw, the robot moved 2.50 m in the horizontal plane during the 6.4-second video. No episode reset occurred during the 7.2-second rollout. This measurement covers one flat-ground run; it does not establish a general success rate.

To repeat a fixed-duration forward run, set up the simulator and Python module path as described in the [Windows guide](WINDOWS.md), then run:

```powershell
& $env:BUMI_PYTHON -m bumi_locomotion.play --walk-seconds 7.2 --move-speed 0.4
```
