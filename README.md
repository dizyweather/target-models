# Repeatable robot motion for reinforcement learning

When two policies run on different trajectories, an easier path can look like a better policy. We built a MuJoCo simulation that lets us replay the same motion for each policy. A scenario, a random seed, and a duration specify the run.

## Why we created a separate repository

Our main repository connects directly to the auto-aim system we use in competition. We created this public version for our final project so we can share our simulation and learning methods without giving other teams access to our competition code, configuration, or development history.

This version includes the motion models, a desktop viewer, tests, and the reusable parts of our reinforcement learning experiments. [How we ran the experiments](docs/experiments.md) explains how the pieces fit together. The original task environment, robot integrations, and trained weights are omitted, so this repository does not reproduce the full training run.

![Two simulated chassis with blue and amber panels rotating in opposite directions in the MuJoCo viewer](docs/viewer.png)

## Try the simulation

Use Python 3.12 in a virtual environment on a desktop with OpenGL. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python scripts/view_plate_cylinders.py
```

The two chassis rotate in opposite directions. For a single chassis, compare two ten-second runs. The first isolates rotation. The second adds translation.

```sh
python scripts/view_plate_cylinders.py --scenario spin-sampled --seed 7
python scripts/view_plate_cylinders.py --scenario combined-sampled --seed 7
```

A scenario holds its last pose at ten seconds. Press **R** to restart from the same pose, **Space** to pause, or **T** to toggle the readings. Click to look around, move with **WASD**, and use **E/Q** to rise or descend. **Esc** releases the mouse.

## How we modeled motion

1. **Build the chassis.** [The scene builder](python/robot_sim/plate_scene.py) attaches four panels to one rigid body. Each panel moves with the chassis. The [XML models](models/armor-plates) store box half-extents in meters. The demo uses the small panel.
2. **Choose what moves.** [The presets](python/robot_sim/scenarios.py) separate translation from rotation. A stationary case gives us a simple starting point. The two single-motion cases isolate each change before we combine them.
3. **Generate the path.** [The motion code](python/robot_sim/motion.py) returns position, velocity, yaw, and spin at a requested time. The viewer reads this state, so changing the frame rate or moving the camera leaves the trajectory unchanged.
4. **Compare policies.** [The training wrapper](python/robot_sim/training.py) scales observations and rewards. [The evaluation helper](python/robot_sim/evaluation.py) pairs each scenario with held-out seeds so every policy sees the same cases.

| Motion | Smooth profile | Sampled profile |
| --- | --- | --- |
| Fixed pose | `stationary` | `stationary-sampled` |
| Translation only | `translation` | `translation-sampled` |
| Rotation only | `spin` | `spin-sampled` |
| Both | `combined` | `combined-sampled` |

The smooth profile combines sinusoids and ramps up from rest. The sampled profile draws a line or an arc and changes speed during the run. We limit acceleration and deceleration, so a direction change takes time. Sampled rotation can start at speed. The speed ranges are team estimates. We did not calibrate them against measured robot motion.

## Run the tests

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The [tests](tests/python) run without a window. They check repeatability, path bounds, rates, panel placement, seed separation, and the training wrapper. The wrapper test uses a small counter environment to check the data passed to and from Gymnasium.
