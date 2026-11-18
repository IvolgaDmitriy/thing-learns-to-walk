"""Load the MIT-licensed hand description with the walking policy's naming scheme.

The source MJCF stays unchanged. The in-memory XML uses a palm root and numeric
finger/joint names so existing policies retain their joint and contact ordering.
"""

import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

import mujoco
import numpy as np


def load_spec(hand_side: str = "right") -> mujoco.MjSpec:
    if hand_side not in ("left", "right"):
        raise ValueError(f"Unknown hand side: {hand_side}")
    native_prefix = hand_side[0]
    path = Path(__file__).parent / f"mjcf/{hand_side}.xml"
    document = ET.parse(path).getroot()
    support = document.find("./worldbody/body")
    wrist = support.find("body") if support is not None else None
    if wrist is None or wrist.get("name") != f"{native_prefix}_wrist":
        raise ValueError(f"Expected the Hand 2 {hand_side}-wrist description")

    # Build a new world tree. Reversing the mount-to-wrist transform preserves
    # all relative geometry and inertia while making the palm the root body.
    palm = deepcopy(wrist)
    mount = ET.Element("body", support.attrib)
    mount.extend(deepcopy(item) for item in support if item.tag != "body")
    translation = np.fromstring(palm.attrib.pop("pos"), sep=" ")
    rotation = np.fromstring(palm.attrib.pop("quat"), sep=" ")
    inverse_position = np.empty(3)
    inverse_rotation = np.empty(4)
    mujoco.mju_negPose(inverse_position, inverse_rotation, translation, rotation / np.linalg.norm(rotation))
    mount.set("pos", " ".join(map(str, inverse_position)))
    mount.set("quat", " ".join(map(str, inverse_rotation)))
    palm.append(mount)
    world = document.find("worldbody")
    world.clear()
    world.append(palm)

    # Keep the established internal names for both models; side is recorded in
    # the configuration and policy interface, not inferred from these names.
    names = {
        f"{native_prefix}_wrist": "right_palm_link",
        f"{native_prefix}_mount": "right_mount",
        f"{native_prefix}_wrist_imu_frame": "right_wrist_imu_frame",
    }
    fingers = [child for child in palm.findall("body") if child is not mount]
    if len(fingers) != 5:
        raise ValueError("The walking policy requires five fingers")
    for number, finger in enumerate(fingers, start=1):
        joints = list(finger.iter("joint"))
        links = list(finger.iter("body"))
        tips = list(finger.iter("site"))
        if len(joints) != 4 or len(links) != 5 or len(tips) != 1:
            raise ValueError("Expected four joints, four links and one sensor pad per finger")
        prefix = f"right_finger{number}"
        names.update((joint.get("name"), f"{prefix}_joint{index}") for index, joint in enumerate(joints, start=1))
        names.update((body.get("name"), f"{prefix}_link{index}") for index, body in enumerate(links[:4], start=1))
        names[links[4].get("name")] = f"{prefix}_tip_sensor"
        names[tips[0].get("name")] = f"{prefix}_tip"

    for element in document.iter():
        # Mesh and material names are already local to the robot and stay native.
        keys = ("name",) if element.tag in {"body", "joint", "site"} else ()
        for key in (*keys, "joint", "body1", "body2", "site"):
            if element.get(key) in names:
                element.set(key, names[element.get(key)])
    for body in palm.iter("body"):
        for geom in body.findall("geom"):
            if int(geom.get("contype", "1")) or int(geom.get("conaffinity", "1")):
                name = body.get("name")
                geom.set(
                    "name",
                    {"right_palm_link": "right_palm_collision", "right_mount": "right_mount_collision"}.get(
                        name, f"{name}_col"
                    ),
                )
    for actuator in document.find("actuator"):
        actuator.set("name", actuator.get("joint") + "_actuator")
    # The floating walking model installs its own IMU sensors at the same site.
    document.remove(document.find("sensor"))
    document.set("model", f"wujihand2-{hand_side}-mjlab")
    spec = mujoco.MjSpec.from_string(ET.tostring(document, encoding="unicode"))
    spec.modelfiledir = str(path.parent)
    mesh_root = path.parent / spec.meshdir
    spec.assets = {
        f"{spec.meshdir}/{mesh.name}": mesh.read_bytes()
        for mesh in mesh_root.iterdir()
        if mesh.suffix.lower() == ".stl"
    }
    return spec
