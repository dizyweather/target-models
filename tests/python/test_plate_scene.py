"""Check scene geometry and timing without opening a window."""

import math

import mujoco
import numpy as np
import pytest

from robot_sim.motion import target_motion
from robot_sim.plate_scene import (
    ARMOR_TARGET, CYLINDERS, PLATE_HEIGHT, PLATE_RADIUS, SPIN_RATE,
    build_armor_target_spec, build_cylinder_spec, cylinder_motion, set_armor_target_pose, set_cylinder_pose,
)
from robot_sim.scenarios import PRESETS


def test_cylinders_rotate_in_opposite_directions_and_pause():
    model = build_cylinder_spec().compile()
    data = mujoco.MjData(model)
    for paused in (False, True):
        set_cylinder_pose(data, *cylinder_motion(1.0, paused=paused))
        mujoco.mj_forward(model, data)
        for sign, (name, y, _) in zip((1, -1), CYLINDERS):
            joint = data.joint(f"{name}_yaw")
            assert joint.qpos[0] == pytest.approx(sign * math.radians(60))
            assert joint.qvel[0] == pytest.approx(0 if paused else sign * SPIN_RATE)
            np.testing.assert_allclose(data.body(name).xpos, [0, y, 0])


@pytest.mark.parametrize("preset", PRESETS)
def test_plate_mounts_follow_the_chassis(preset):
    model = build_armor_target_spec().compile()
    data = mujoco.MjData(model)
    mocap_id = model.body(ARMOR_TARGET).mocapid[0]
    motion = target_motion(np.random.default_rng(7), PRESETS[preset], 10.0)
    for t in (0, 1.235, 4.75, 10):
        sample = motion.sample(t)
        set_armor_target_pose(data, mocap_id, sample.center_m, sample.yaw_rad)
        mujoco.mj_forward(model, data)
        x, y = sample.center_m
        for i in range(4):
            angle = sample.yaw_rad + i * math.pi / 2
            expected = [x + PLATE_RADIUS * math.cos(angle), y + PLATE_RADIUS * math.sin(angle), PLATE_HEIGHT]
            name = f"{ARMOR_TARGET}_plate_{i}"
            np.testing.assert_allclose(data.geom(name).xpos, expected, atol=1e-10)
            np.testing.assert_allclose(model.geom(name).size, [0.0025, 0.0675, 0.0625])
