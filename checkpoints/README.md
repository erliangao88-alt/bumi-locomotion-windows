# Iteration 800

[model_800.pt](model_800.pt) is the original RSL-RL training checkpoint from the flat-ground Bumi PPO run started on August 22, 2026. It contains the actor, critic, observation normalization and optimizer state. The iteration field stored by RSL-RL is `800`.

| Property | Value |
| --- | --- |
| Task | `Isaac-Velocity-Flat-Bumi` |
| Policy input / output | 77 observations / 21 joint actions |
| Actor hidden layers | 512, 256, 128 |
| File size | 11,342,755 bytes |
| SHA-256 | `5eec7bbce4a73d9ccdcee39a18991c36e53a383ba60ea19c01caa792eb5feedb` |

Run `.\run.cmd check` to verify the digest and policy dimensions using a CPU load. Use `.\run.cmd demo` for interactive playback. This checkpoint is distributed under the [project MIT license](../LICENSE). Performance evidence in this release comes from simulation.
