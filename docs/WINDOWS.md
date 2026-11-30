# Windows setup

## Start with the tested simulator

The reference machine ran Windows 11 Pro, a Ryzen AI 9 HX 370, 32 GB of RAM and an RTX 4090 Laptop GPU with 16 GB VRAM. This is the tested machine, not a minimum specification. Training used Newton MJWarp on CUDA. Interactive playback uses the native Isaac Sim Kit window.

| Component | Reference version |
| --- | --- |
| Isaac Lab | 3.0.0 development snapshot, commit `8402ae6fffd495134adf4acdd455923d09b26fe9` |
| Isaac Sim / Kit | 6.0.1.0 |
| Python | 3.12.10 |
| PyTorch | 2.11.0+cu128 |
| Newton / Warp | 1.5.0 / 1.16.0 |
| RSL-RL / Gymnasium | 5.4.1 / 1.3.0 |

The training machine used the pinned pre-release revision. Later versions with a similar version number may have different launcher or backend APIs. Use NVIDIA's [Windows installation instructions at the tested revision](https://github.com/isaac-sim/IsaacLab/blob/8402ae6fffd495134adf4acdd455923d09b26fe9/docs/source/setup/installation/index.rst) for system prerequisites, including long-path support, an appropriate NVIDIA driver and the `uv` package manager.

If you already have the matching simulator environment, skip to **Connect this project**. For a separate environment, start in a short writable parent directory and run these PowerShell commands:

```powershell
git clone https://github.com/isaac-sim/IsaacLab.git IsaacLab-Bumi
git -C IsaacLab-Bumi checkout --detach 8402ae6fffd495134adf4acdd455923d09b26fe9
Push-Location IsaacLab-Bumi
uv sync --frozen --python 3.12 --extra isaacsim --extra rsl-rl
$env:BUMI_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
Pop-Location
git clone https://github.com/erliangao88-alt/bumi-locomotion-windows.git
cd bumi-locomotion-windows
```

Follow the NVIDIA license prompts when starting Isaac Sim. GPU packages and Kit assets can take considerable time to download and compile on first use.

## Connect this project

If you are reusing an environment, set `BUMI_PYTHON` to **its** Python executable. If the environment is already activated in your shell, the launcher uses `python` by default.

```powershell
# Example for an existing installation. Substitute your actual path.
$env:BUMI_PYTHON = 'D:\IsaacLab\.venv\Scripts\python.exe'
.\run.cmd check
.\run.cmd smoke
.\run.cmd demo
```

The launchers locate the project relative to themselves and can be used without installing a project wheel. They set the Python module path only for their child process. For the longer training commands below, open PowerShell in the repository root:

```powershell
$env:PYTHONPATH = "$((Resolve-Path .\src).Path);$env:PYTHONPATH"
& $env:BUMI_PYTHON -m bumi_locomotion.train --task Isaac-Velocity-Flat-Bumi --rl_library rsl_rl --num_envs 2048 --max_iterations 2000 --visualizer none physics=newton_mjwarp
```

This is the full flat-ground recipe. It consumes substantially more memory than the smoke test. Training logs and checkpoints are written under `logs/rsl_rl/bumi_flat/` in the working directory. The rough-terrain configuration can load a flat checkpoint:

```powershell
& $env:BUMI_PYTHON -m bumi_locomotion.train --task Isaac-Velocity-Rough-Bumi --checkpoint .\checkpoints\model_800.pt --rl_library rsl_rl --num_envs 2048 --max_iterations 3000 --visualizer none physics=newton_mjwarp
```

The included checkpoint is a flat-ground policy. Rough-terrain training requires its own evaluation.

## Common issues

| Symptom | What to check |
| --- | --- |
| Python cannot import Isaac Lab, Newton or RSL-RL | Print `$env:BUMI_PYTHON` and run `& $env:BUMI_PYTHON -c "import sys; print(sys.executable)"`. Use the pinned simulator environment. |
| USD or meshes cannot be found | Keep the full checkout including the `assets/usd` and `assets/vendor` subdirectories. Run `.\run.cmd check` first. |
| Kit opens slowly the first time | Allow the first shader and physics kernels to compile. Check the terminal for a specific initialization error before relaunching. |
| No response to WASD | Click inside the Kit viewport, release the right mouse button, then press W. Press R to reset or Esc to quit. |
| GPU runs out of memory during training | Start with the four-environment smoke test. Increase the number of environments only after it completes on your GPU. |
