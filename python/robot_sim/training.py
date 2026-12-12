"""Task-independent excerpts from the PPO experiment.

A caller supplies a Gymnasium environment factory and the per-field scales.
The project-specific task and saved weights are outside this example.
"""

from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from .evaluation import SEED_SPLITS


@dataclass(frozen=True)
class PPOSettings:
    """Starting hyperparameters for the stationary experiment."""

    hidden_layers: tuple = (256, 256)
    activation: str = "tanh"
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_param: float = 0.2
    entropy_coeff: float = 0.01
    vf_loss_coeff: float = 0.5
    train_batch_size: int = 4000
    minibatch_size: int = 256
    num_epochs: int = 10
    reward_scale: float = 0.05


class ObservationEncoder:
    """Flatten a task observation in space order and apply the fixed scales."""

    def __init__(self, observation_space, scales):
        self.space = observation_space
        self.scales = {
            key: np.asarray(value, dtype=np.float32) for key, value in scales.items()}
        self.flat_space = gym.spaces.flatten_space(observation_space)

    def __call__(self, observation):
        scaled = {key: value / self.scales[key] if key in self.scales else value
                  for key, value in observation.items()}
        return gym.spaces.flatten(self.space, scaled).astype(np.float32)


class TrainingEnv(gym.Env):
    """Scale observations and rewards and draw a separate stream of seeds per runner."""

    def __init__(self, env_config):
        self._env = env_config["make_env"]()
        self._encode = ObservationEncoder(self._env.observation_space, env_config["observation_scales"])
        self._reward_scale = float(env_config["reward_scale"])
        self._seeds = SEED_SPLITS["train"]
        worker = getattr(env_config, "worker_index", 0), getattr(env_config, "vector_index", 0)
        self._rng = np.random.default_rng([int(env_config["seed"]), *worker])
        self.observation_space = self._encode.flat_space
        self.action_space = self._env.action_space

    def reset(self, *, seed=None, options=None):
        episode_seed = int(self._rng.choice(self._seeds)) if seed is None else seed
        observation, _ = self._env.reset(seed=episode_seed, options=options)
        return self._encode(observation), {"episode_seed": episode_seed}

    def step(self, action):
        observation, reward, terminated, truncated, info = self._env.step(action)
        # Keep infos small because they travel between processes with every sampled episode.
        slim = {"environment_return_step": reward}
        if "episode" in info:
            slim["episode"] = info["episode"]
        return self._encode(observation), reward * self._reward_scale, terminated, truncated, slim

    def close(self):
        self._env.close()


def ppo_config(make_env, observation_space, action_space, scales, *, settings=PPOSettings(), env_runners=8, seed=0):
    """Return the experiment configuration for a caller-supplied environment."""
    from ray.rllib.algorithms.ppo import PPOConfig
    from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig

    encoder = ObservationEncoder(observation_space, scales)
    scales = {key: value.tolist() for key, value in encoder.scales.items()}
    config = (
        PPOConfig()
        .environment(TrainingEnv, env_config={"make_env": make_env, "reward_scale": settings.reward_scale,
                                              "seed": seed, "observation_scales": scales},
                     observation_space=encoder.flat_space, action_space=action_space)
        .env_runners(num_env_runners=env_runners, num_envs_per_env_runner=1, create_local_env_runner=False,
                     num_cpus_per_env_runner=1, rollout_fragment_length="auto", sample_timeout_s=600)
        .learners(num_learners=0)
        .training(lr=settings.learning_rate, gamma=settings.gamma, lambda_=settings.gae_lambda,
                  clip_param=settings.clip_param, entropy_coeff=settings.entropy_coeff,
                  vf_loss_coeff=settings.vf_loss_coeff, train_batch_size_per_learner=settings.train_batch_size,
                  minibatch_size=settings.minibatch_size, num_epochs=settings.num_epochs)
        .rl_module(model_config=DefaultModelConfig(fcnet_hiddens=list(settings.hidden_layers),
                                                   fcnet_activation=settings.activation, vf_share_layers=False))
        .debugging(seed=seed)
    )
    return config
