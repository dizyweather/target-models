"""Test the public experiment helpers with a minimal, unrelated Gymnasium task."""

import gymnasium as gym
import numpy as np
import pytest

from robot_sim.evaluation import SEED_SPLITS, benchmark_jobs
from robot_sim.scenarios import PRESETS
from robot_sim.training import TrainingEnv


def test_separate_splits_and_matched_cases():
    train, validation, evaluation = (set(SEED_SPLITS[k]) for k in ("train", "validation", "evaluation"))
    assert len(train) == 1000 and len(validation) == len(evaluation) == 64
    assert train.isdisjoint(validation | evaluation) and validation.isdisjoint(evaluation)
    jobs = benchmark_jobs(count=64, scenarios=("stationary", "combined-sampled"))
    assert len({job.case_id for job in jobs}) == 128
    assert [j.seed for j in jobs[:64]] == [j.seed for j in jobs[64:]] == list(SEED_SPLITS["evaluation"])
    for job in jobs:
        assert job.configuration == PRESETS[job.scenario].to_dict()
    with pytest.raises(ValueError):
        benchmark_jobs(split="validation", count=65)


class Counter(gym.Env):
    observation_space = gym.spaces.Dict({"value": gym.spaces.Box(0, 10, (1,), dtype=np.float32)})
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return {"value": np.array([2], dtype=np.float32)}, {}

    def step(self, action):
        return {"value": np.array([4], dtype=np.float32)}, 2.0, False, True, {}


def test_training_wrapper_preserves_flags_and_unscaled_reward():
    config = dict(make_env=Counter, reward_scale=0.05, observation_scales={"value": 10}, seed=7)
    first, second = TrainingEnv(config), TrainingEnv(config)
    for _ in range(16):
        obs, info = first.reset()
        assert info == second.reset()[1]
        assert info["episode_seed"] in SEED_SPLITS["train"]
        np.testing.assert_allclose(obs, [0.2])
        obs, reward, terminated, truncated, info = first.step(0)
        np.testing.assert_allclose(obs, [0.4])
        assert reward == pytest.approx(0.1)
        assert info["environment_return_step"] == 2.0
        assert not terminated and truncated
    first.close()
    second.close()
