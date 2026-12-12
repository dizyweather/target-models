"""MuJoCo geometry and clock-driven motion for the simulated chassis."""

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco


MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
PLATE_MODEL = MODEL_DIR / "armor-plates/small.xml"
CYLINDERS = (
    ("blue", -0.43, "0.15 0.55 0.95 1"),
    ("amber", 0.43, "1 0.52 0.15 1"),
)
ARMOR_TARGET = "armor_target"
PLATE_RADIUS = 0.227
PLATE_HEIGHT = 0.158
PLATE_TILT_DEG = 15
SPIN_RATE = math.radians(40)


def set_cylinder_pose(data, positions, velocities):
    for (name, _, _), position, velocity in zip(CYLINDERS, positions, velocities):
        joint = data.joint(f"{name}_yaw")
        joint.qpos[0] = position
        joint.qvel[0] = velocity


def cylinder_motion(time_s, *, paused=False):
    """Return the scripted cylinder angles and rates at the supplied scene time."""
    angle = (math.radians(20) + SPIN_RATE * time_s) % math.tau
    velocities = (0.0, 0.0) if paused else (SPIN_RATE, -SPIN_RATE)
    return (angle, -angle), velocities


def build_cylinder_spec():
    """Build two simplified chassis with the four rigid mounts from ARCC §3.6."""
    return _build_plate_scene(CYLINDERS, mocap=False)


def build_armor_target_spec():
    """Build one kinematic chassis with the same four rigid armor mounts."""
    return _build_plate_scene(((ARMOR_TARGET, 0.0, "0.15 0.55 0.95 1"),), mocap=True)


def set_armor_target_pose(data, mocap_id, center_m, yaw_rad):
    """Place the kinematic chassis at a planar pose in the world frame."""
    half_yaw = yaw_rad / 2
    data.mocap_pos[mocap_id] = (*center_m, 0.0)
    data.mocap_quat[mocap_id] = (math.cos(half_yaw), 0, 0, math.sin(half_yaw))


def _build_plate_scene(chassis_specs, *, mocap):
    scene = ET.fromstring(
        """<mujoco model="Rotating small-plate cylinders">
          <compiler angle="degree"/>
          <visual>
            <global fovy="49"/>
            <headlight ambient="0.35 0.35 0.35" diffuse="0.55 0.55 0.55"/>
          </visual>
          <asset>
            <texture name="floor" type="2d" builtin="checker" width="256" height="256"
                     rgb1="0.16 0.19 0.23" rgb2="0.20 0.23 0.27"/>
            <material name="floor" texture="floor" texrepeat="4 4" texuniform="true"
                      reflectance="0"/>
          </asset>
          <worldbody>
            <light directional="true" pos="2 -3 4" dir="-2 3 -4"/>
            <geom name="floor" type="plane" size="5 5 0.1" material="floor"/>
          </worldbody>
        </mujoco>"""
    )
    world = scene.find("worldbody")
    plate_geom = ET.parse(PLATE_MODEL).getroot().find("worldbody/geom")
    if mocap:
        scene.set("model", "Moving armor target")
        world.find("geom").set("size", "6 6 0.1")
    for name, scene_y, color in chassis_specs:
        chassis = ET.SubElement(world, "body", name=name, pos=f"0 {scene_y} 0")
        if mocap:
            chassis.set("mocap", "true")
        else:
            ET.SubElement(chassis, "joint", name=f"{name}_yaw", axis="0 0 1")
        ET.SubElement(chassis, "geom", type="cylinder", pos="0 0 0.12",
                      size="0.205 0.1", rgba="0.22 0.27 0.34 1")
        ET.SubElement(chassis, "geom", type="cylinder", pos="0 0 0.013",
                      size="0.266 0.013", rgba="0.10 0.12 0.15 1")
        ET.SubElement(chassis, "geom", type="cylinder", pos="0 0 0.224",
                      size="0.195 0.006", rgba="0.34 0.40 0.48 1")
        ET.SubElement(chassis, "geom", type="box", pos="0.095 0 0.231",
                      size="0.060 0.010 0.001", rgba=color)

        # S106–S111 specify four cardinal outward normals, 15 degrees above the
        # horizontal, equal floor clearance, and no motion relative to the chassis.
        for index, (x, y, yaw) in enumerate(((1, 0, 0), (0, 1, 90), (-1, 0, 180), (0, -1, 270))):
            mount = ET.SubElement(chassis, "body", name=f"{name}_mount_{index}",
                                  pos=f"{x * PLATE_RADIUS} {y * PLATE_RADIUS} {PLATE_HEIGHT}",
                                  euler=f"0 0 {yaw}")
            tilted = ET.SubElement(mount, "body", euler=f"0 {-PLATE_TILT_DEG} 0")
            ET.SubElement(tilted, "geom", type="box", pos="-0.0165 0 0",
                          size="0.014 0.043 0.043", rgba="0.32 0.35 0.40 1")
            ET.SubElement(tilted, "geom", {**plate_geom.attrib, "name": f"{name}_plate_{index}", "rgba": color})

    return mujoco.MjSpec.from_string(ET.tostring(scene, encoding="unicode"))
