"""Create a simulator-ready URDF and mesh directory from the bundled Noetix model."""

import argparse
import filecmp
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


ASSETS = Path(__file__).resolve().parents[1] / "assets"
VENDOR = ASSETS / "vendor" / "bumi"
SOURCE = VENDOR / "urdf" / "BUMI_V3.0_260119.urdf"
MODEL_NAME = "Bumi_V3_0_IsaacLab"


def simulation_limits(name: str) -> tuple[float, float]:
    """Return the training model's peak torque (N m) and speed (rad/s)."""
    if "ankle" in name:
        return 18.0, 8.0
    if "arm" in name or "elbow" in name:
        return 16.0, 8.0
    if "waist" in name:
        return 28.0, 6.0
    return 35.0, 8.0


def prepare(output: Path) -> Path:
    tree = ET.parse(SOURCE)
    root = tree.getroot()
    root.set("name", MODEL_NAME)
    mesh_sources = {}
    for mesh in root.iter("mesh"):
        filename = mesh.attrib["filename"]
        name = Path(filename).name
        if filename != f"package://BUMI_V3.0_260119/meshes/{name}":
            raise ValueError(f"Unrecognized vendor mesh URI: {filename}")
        mesh_sources[name] = VENDOR / "meshes" / name
        mesh.set("filename", f"meshes/{name}")

    for joint in root.findall("joint"):
        if joint.get("type") == "fixed":
            continue
        limit = joint.find("limit")
        if limit is None:
            raise ValueError(f"Missing joint limits for {joint.attrib['name']}")
        effort, velocity = simulation_limits(joint.attrib["name"])
        limit.set("effort", f"{effort:.1f}")
        limit.set("velocity", f"{velocity:.1f}")

    output = output.resolve()
    if output == VENDOR or output.is_relative_to(VENDOR):
        raise ValueError("Choose an output directory outside the vendor model.")
    mesh_dir = output / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    result = output / f"{MODEL_NAME}.urdf"
    with tempfile.TemporaryDirectory(dir=output) as staging:
        temp = Path(staging)
        for name, source in mesh_sources.items():
            destination = mesh_dir / name
            if destination.is_file() and filecmp.cmp(source, destination, shallow=False):
                continue
            shutil.copyfile(source, temp / name)
            (temp / name).replace(destination)
        ET.indent(tree, space="  ")
        tree.write(temp / result.name, encoding="utf-8", xml_declaration=True)
        (temp / result.name).replace(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ASSETS / "bumi_description")
    print(prepare(parser.parse_args().output_dir))
