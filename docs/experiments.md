# How we ran the experiments

Our first question was whether two runs could face exactly the same motion. Only after we could reproduce a run did we use it to compare policies.

## One episode

The original simulator ran on a fixed clock. A single decision covered twenty 1 ms simulation ticks. We sampled the state at the end of each 20 ms interval. Rendering ran separately, which let us collect episodes without opening a window.

The public motion code is independent of that loop. From the repository root, start Python and run this example to inspect the first three samples of one trajectory.

```python
import sys
sys.path.insert(0, "python")

import numpy as np
from robot_sim.motion import target_motion
from robot_sim.scenarios import PRESETS

motion = target_motion(np.random.default_rng(7), PRESETS["combined-sampled"], 10.0)
print(motion.parameters()["path"])
for t in (0.0, 0.020, 0.040):
    print(t, motion.sample(t))
```

Positions are in meters in a fixed world frame. Yaw is in radians about the vertical axis. The sampled generator uses constant acceleration over each 5 ms interval. It can then compute the pose between grid points. We saved the sampled parameters along with each seed so we could inspect the actual path and changes of speed.

## From simulation to learning

We used Gymnasium to separate the simulation from the learning algorithm. The policy received a fixed history of observations. We kept diagnostic state separate so a policy could only learn from its declared inputs.

```mermaid
flowchart LR
    A[Preset and seed] --> B[Simulation]
    B --> C[Observation and reward]
    C --> D[Gymnasium wrapper]
    D --> E[PPO policy]
    E -->|Action| B
    B --> F[Episode record]
    E --> G[Checkpoints]
```

[TrainingEnv and PPOSettings](../python/robot_sim/training.py) show the parts we could separate from the task. The wrapper takes a caller-supplied environment factory and observation scales. It flattens the fields in a fixed order and scales the reward for training while retaining the original value for reporting. Each worker draws its own stream of training seeds.

We trained a feedforward actor and critic with Proximal Policy Optimization (PPO) in RLlib. Each network had two 256-unit layers with tanh activations. We used one environment per worker process. Our starting configuration collected 4,000 steps per batch, used minibatches of 256, and ran 10 epochs per update. The code records the other settings in `PPOSettings`.

The stationary run was our initial check. The planned progression used a checkpoint from that stage to initialize rotation in place, followed by combined motion. The configuration helper illustrates the RLlib setup. It requires Ray with RLlib and PyTorch, which the viewer and tests do not need.

## What made a comparison fair

We kept separate seed pools for fitting, choosing a checkpoint, and reporting an evaluation.

| Pool | Seeds | Use |
| --- | --- | --- |
| Training | 0–999 | Sample episodes during PPO updates |
| Validation | 10,000–10,063 | Compare checkpoints from one run |
| Evaluation | 20,000–20,063 | Compare the selected checkpoint and baseline on paired cases |

We chose a checkpoint on validation cases before running the final comparison. The [case generator](../python/robot_sim/evaluation.py) shows how each scenario and seed forms a pair that can be reused across policies. We reported success frequency alongside completion time for successful episodes. Looking at completion time alone can reward a policy that succeeds only on easy cases.

## How we checked replay

For an episode with *T* actions we saved *T + 1* observations, including the initial and final states. Each transition carried its timestamp, reward, and two separate flags for task termination and time-limit truncation. To check a recording, we reset with the same configuration and seed, replayed the actions, and compared those values at each step.

The complete task and its recordings are outside this project. [Motion tests](../tests/python/test_scenarios.py) check identical draws for repeated seeds and compare position changes with reported velocities. [Scene tests](../tests/python/test_plate_scene.py) check that the four panel centers follow the chassis through every preset.
