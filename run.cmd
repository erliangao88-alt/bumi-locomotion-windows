@echo off
setlocal EnableExtensions
if not defined BUMI_PYTHON set "BUMI_PYTHON=python"
set "PYTHONPATH=%~dp0src;%PYTHONPATH%"
pushd "%~dp0" || exit /b 1
if /i "%~1"=="check" goto check
if /i "%~1"=="demo" goto demo
if /i "%~1"=="smoke" goto smoke
echo Usage: run.cmd check ^| demo ^| smoke
echo Set BUMI_PYTHON to the python.exe inside your Isaac Lab environment.
popd
exit /b 2

:check
"%BUMI_PYTHON%" tools/check_release.py
goto done
:demo
"%BUMI_PYTHON%" -m bumi_locomotion.play
goto done
:smoke
"%BUMI_PYTHON%" -m bumi_locomotion.train --task Isaac-Velocity-Flat-Bumi --rl_library rsl_rl --num_envs 4 --max_iterations 1 --visualizer none physics=newton_mjwarp agent.num_steps_per_env=32 agent.algorithm.num_mini_batches=4 agent.algorithm.num_learning_epochs=1
:done
set "result=%ERRORLEVEL%"
popd
exit /b %result%
