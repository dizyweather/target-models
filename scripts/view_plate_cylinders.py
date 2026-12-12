"""Inspect two rotating chassis or a repeatable ten-second motion scenario."""

import argparse
import math
from pathlib import Path
import sys
import time

import glfw
import mujoco
import numpy as np


# Support running this script directly with the desktop Python environment.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from robot_sim.motion import target_motion
from robot_sim.plate_scene import (
    ARMOR_TARGET, CYLINDERS, build_armor_target_spec, build_cylinder_spec,
    cylinder_motion, set_armor_target_pose, set_cylinder_pose,
)
from robot_sim.scenarios import PRESETS

DURATION_S = 10.0


def draw_state(data, viewport, context, motion):
    labels = ["Time (s)"]
    values = [f"{data.time:.2f}"]
    if motion:
        sample = motion.sample(data.time)
        labels.extend(["Center XY (m)", "Speed (m/s)", "Spin (rad/s)"])
        values.extend([", ".join(f"{x:.2f}" for x in sample.center_m),
                       f"{math.hypot(*sample.velocity_m_s):.2f}", f"{sample.spin_rad_s:+.2f}"])
    else:
        for name, _, _ in CYLINDERS:
            labels.append(f"{name.title()} (rad/s)")
            values.append(f"{data.joint(name + '_yaw').qvel[0]:+.2f}")
    corner = mujoco.mjtGridPos.mjGRID_TOPRIGHT if viewport.width >= 760 else mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT
    mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, corner, viewport, "\n".join(labels), "\n".join(values), context)


class FlyCamera:
    def __init__(self, motion):
        if motion:
            # Frame the full path from a fixed viewpoint so translation stays visible.
            centers = np.array([motion.sample(t).center_m for t in np.linspace(0, DURATION_S, 101)])
            center = (centers.max(axis=0) + centers.min(axis=0)) / 2
            radius = np.linalg.norm(centers - center, axis=1).max() + 0.4
            self.start = np.array([center[0] + 2.2 * radius, center[1], 0.15 + 2.2 * radius])
            self.angles = 180.0, -45.0
        else:
            self.start = np.array([1.55, -0.40, 0.68])
            self.angles = 165.0, -18.0
        self.reset()

    def reset(self):
        self.position = self.start.copy()
        self.yaw, self.pitch = self.angles

    def look(self, dx, dy):
        self.yaw = (self.yaw - 0.15 * dx) % 360
        self.pitch = max(-89.0, min(89.0, self.pitch - 0.15 * dy))

    def move(self, forward, right, up, elapsed):
        yaw = math.radians(self.yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        direction = np.array([c * forward + s * right, s * forward - c * right, up])
        self.position += 0.85 * elapsed * direction / max(1.0, np.linalg.norm(direction))

    def apply(self, camera):
        yaw, pitch = math.radians(self.yaw), math.radians(self.pitch)
        forward = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
        camera.azimuth = self.yaw
        camera.elevation = self.pitch
        camera.distance = 1.0
        camera.lookat[:] = self.position + forward


def view(model, seconds, motion=None):
    if not glfw.init():
        raise SystemExit("GLFW could not open a display. Run this viewer on a desktop with OpenGL.")

    context = None
    try:
        glfw.window_hint(glfw.SAMPLES, 4)
        window = glfw.create_window(1040, 680, "Target models", None, None)
        if not window:
            raise SystemExit("Could not open the MuJoCo window. Check that OpenGL is available.")
        glfw.make_context_current(window)
        glfw.swap_interval(1)

        data = mujoco.MjData(model)
        scene = mujoco.MjvScene(model, maxgeom=128)
        option = mujoco.MjvOption()
        camera = mujoco.MjvCamera()
        context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        fly = FlyCamera(motion)
        if motion:
            mocap_id = model.body(ARMOR_TARGET).mocapid[0]
        elapsed_scene = 0.0
        paused = False
        show_snapshots = True
        last_cursor = None

        def capture_mouse(_, button, action, _mods):
            if button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
                glfw.set_input_mode(window, glfw.CURSOR, glfw.CURSOR_DISABLED)

        def on_key(_, key, _scancode, action, _mods):
            nonlocal paused, show_snapshots, last_cursor, elapsed_scene
            if action != glfw.PRESS:
                return
            if key == glfw.KEY_ESCAPE:
                glfw.set_input_mode(window, glfw.CURSOR, glfw.CURSOR_NORMAL)
                last_cursor = None
            elif key == glfw.KEY_SPACE:
                paused = not paused
            elif key == glfw.KEY_T:
                show_snapshots = not show_snapshots
            elif key == glfw.KEY_R:
                fly.reset()
                last_cursor = None
                elapsed_scene = 0.0

        def pressed(key):
            return glfw.get_key(window, key) == glfw.PRESS

        glfw.set_mouse_button_callback(window, capture_mouse)
        glfw.set_key_callback(window, on_key)
        start = previous = time.monotonic()
        while not glfw.window_should_close(window):
            glfw.poll_events()
            now = time.monotonic()
            if seconds and now - start >= seconds:
                break
            elapsed, previous = now - previous, now
            if not paused:
                elapsed_scene += elapsed
            if motion:
                data.time = min(elapsed_scene, DURATION_S)
                sample = motion.sample(data.time)
                set_armor_target_pose(data, mocap_id, sample.center_m, sample.yaw_rad)
            else:
                data.time = elapsed_scene
                set_cylinder_pose(data, *cylinder_motion(elapsed_scene, paused=paused))
            mujoco.mj_forward(model, data)

            captured = glfw.get_input_mode(window, glfw.CURSOR) == glfw.CURSOR_DISABLED
            if captured and glfw.get_window_attrib(window, glfw.FOCUSED):
                cursor = glfw.get_cursor_pos(window)
                if last_cursor is not None:
                    fly.look(cursor[0] - last_cursor[0], cursor[1] - last_cursor[1])
                last_cursor = cursor
                fly.move(pressed(glfw.KEY_W) - pressed(glfw.KEY_S),
                         pressed(glfw.KEY_D) - pressed(glfw.KEY_A),
                         pressed(glfw.KEY_E) - pressed(glfw.KEY_Q), min(elapsed, 0.05))
            else:
                last_cursor = None
            fly.apply(camera)

            width, height = glfw.get_framebuffer_size(window)
            if not width or not height:
                glfw.wait_events_timeout(0.05)
                continue
            viewport = mujoco.MjrRect(0, 0, width, height)
            mujoco.mjv_updateScene(model, data, option, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
            mujoco.mjr_render(viewport, scene, context)
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                               viewport, "Mouse\nWASD\nE / Q\nSpace\nR\nT\nEsc",
                               ("Look" if captured else "Click to look") +
                               "\nMove\nRise / descend\n" + ("Resume" if paused else "Pause") +
                               "\nRestart\nToggle state\nRelease mouse", context)
            if show_snapshots:
                draw_state(data, viewport, context, motion)
            glfw.swap_buffers(window)
    finally:
        if context is not None:
            context.free()
        glfw.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=0.0, help="Close after this many seconds (0 keeps it open).")
    parser.add_argument("--scenario", choices=PRESETS, help="Show one moving chassis in place of the pair.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the selected motion scenario.")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds < 0:
        parser.error("--seconds must be finite and nonnegative")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.scenario:
        motion = target_motion(np.random.default_rng(args.seed), PRESETS[args.scenario], DURATION_S)
        view(build_armor_target_spec().compile(), args.seconds, motion)
    else:
        view(build_cylinder_spec().compile(), args.seconds)


if __name__ == "__main__":
    main()
