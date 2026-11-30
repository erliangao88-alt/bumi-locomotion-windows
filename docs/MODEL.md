# Bumi V3.0 robot model

Training and playback load [Bumi_V3_0_IsaacLab.usda](../assets/usd/Bumi_V3_0_IsaacLab/Bumi_V3_0_IsaacLab.usda). Keep its `payloads/` directory beside it. The model includes geometry, materials and physics layers and can load offline.

## Official source and license

The [vendor directory](../assets/vendor/bumi/) contains the original Noetix URDF, all 22 STL meshes it references, the ROS package manifest and the upstream BSD 3-Clause license. These files match commit `2454535c967cd1d6f04dfe0f0289f3c6c608e596` in the official Noetix repository. The ROS manifest identifies the 3D models as part of the BSD-licensed package. Copyright (c) 2025-2026, Beijing Noetix Robotics TECHNOLOGY CO.,LTD. The accompanying license also covers the Bumi model content in the derived URDF and OpenUSD layers. Keep its copyright, license conditions and disclaimer with redistributions. [Upstream model package](https://github.com/Noetix-Robotics/noetix_bumi_lab/tree/2454535c967cd1d6f04dfe0f0289f3c6c608e596/source/NoetixBumi/NoetixBumi/assets/robots/bumi) · [Package manifest](../assets/vendor/bumi/package.xml) · [Full license](../assets/vendor/bumi/LICENSE.txt)

The simulator uses the source file under `urdf/BUMI_V3.0_260119.urdf`. Noetix also distributes a ZIP through its Bumi Development Guide. Its `urdf/` copy matches the pinned Git file after line-ending normalization. The similarly named copy in the ZIP's `meshes/` directory disables several collision elements. [Pinned URDF](https://github.com/Noetix-Robotics/noetix_bumi_lab/blob/2454535c967cd1d6f04dfe0f0289f3c6c608e596/source/NoetixBumi/NoetixBumi/assets/robots/bumi/urdf/BUMI_V3.0_260119.urdf) · [Noetix Bumi Development Guide](https://web.noetixrobotics.com/docs/en/) · [Vendor ZIP](https://noetix-docs.oss-cn-beijing.aliyuncs.com/bumi/Bumi_URDF.zip)

## Prepare an import-ready URDF

Run this from the repository root with Python 3.9 or later if you need a URDF for another importer.

```powershell
python tools/prepare_assets.py
```

The script writes `assets/bumi_description/Bumi_V3_0_IsaacLab.urdf` and its adjacent `meshes/` directory. Use `--output-dir PATH` to choose a different location. It gives the robot a simulator-compatible name, resolves ROS package mesh URIs to relative paths, and fills the vendor's zero effort and velocity limits with the following simulation parameters.

| Joint group | Peak effort (N·m) | Maximum speed (rad/s) |
| --- | ---: | ---: |
| Hip and knee | 35 | 8 |
| Ankle | 18 | 8 |
| Shoulder and elbow | 16 | 8 |
| Waist | 28 | 6 |

These values are provisional simulation settings. Hardware deployment requires measured motor limits. The vendor URDF supplies joint origins, axes, position limits, masses, inertia tensors, visual geometry and collision geometry.

## Runtime conversion and checks

The runtime model was exported from the prepared URDF with URDF USD Converter 0.1.3. It uses metres, kilograms, a Z-up axis and a floating base. Collision meshes use convex hulls. The default `physics` variant contains 22 rigid bodies, 21 revolute joints and 22 collision shapes.

All nine OpenUSD layers resolve within the checkout. Each joint connects the same parent and child as the vendor URDF. At zero joint angles, the largest absolute difference in a parent-to-child translation component was below 10⁻¹² m and the largest absolute difference in a rotation matrix element was below 10⁻⁷.
