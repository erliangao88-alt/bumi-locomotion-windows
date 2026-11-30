"""Verify the published checkpoint, asset files and CPU reward checks."""
from hashlib import sha256
from pathlib import Path
import sys
from xml.etree import ElementTree

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bumi_locomotion.validate import main as validate_rewards


def main():
    from importlib.metadata import version

    robot = ROOT / "assets" / "vendor" / "bumi"
    mesh_uris = {mesh.attrib["filename"] for mesh in ElementTree.parse(
        robot / "urdf" / "BUMI_V3.0_260119.urdf"
    ).iter("mesh")}
    for uri in mesh_uris:
        if not (robot / "meshes" / uri.rsplit("/", 1)[-1]).is_file():
            raise FileNotFoundError(uri)
    runtime = ROOT / "assets" / "usd" / "Bumi_V3_0_IsaacLab" / "Bumi_V3_0_IsaacLab.usda"
    if not runtime.is_file():
        raise FileNotFoundError(runtime)

    model = ROOT / "checkpoints" / "model_800.pt"
    expected = "5eec7bbce4a73d9ccdcee39a18991c36e53a383ba60ea19c01caa792eb5feedb"
    if sha256(model.read_bytes()).hexdigest() != expected:
        raise ValueError("Checkpoint SHA-256 differs from the published iteration-800 checkpoint.")
    weights = torch.load(model, weights_only=True, map_location="cpu")
    actor = weights["actor_state_dict"]
    if weights["iter"] != 800 or actor["mlp.0.weight"].shape != (512, 77) or actor["mlp.6.weight"].shape != (21, 128):
        raise ValueError("Unexpected policy shape or checkpoint iteration.")
    validate_rewards()
    print(f"Verified {len(mesh_uris)} meshes, runtime USD and iteration-800 checkpoint (77 inputs, 21 actions).")
    print(f"Python {sys.version.split()[0]} | torch {torch.__version__} | Newton {version('newton')} | RSL-RL {version('rsl-rl-lib')}")
    print(f"CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'unavailable'}")


if __name__ == "__main__":
    main()
