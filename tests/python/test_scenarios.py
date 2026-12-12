"""Check the motion presets, repeatability, bounds and rates."""

from dataclasses import replace
import json
import math

import numpy as np
import pytest

from robot_sim.motion import ArmorTargetMotion, MOTION_GRID_S, SampledTargetMotion, target_motion
from robot_sim.scenarios import HARMONIC_PRESETS, PRESETS, ScenarioConfig

STEP_S = 0.020


def test_presets_have_expected_motion_and_smooth_start():
    for name in HARMONIC_PRESETS:
        config = PRESETS[name]
        motion = ArmorTargetMotion(np.random.default_rng(0), config)
        samples = [motion.sample(t) for t in np.linspace(0, 3, 301)]
        assert samples[0].velocity_m_s == (0, 0) and samples[0].spin_rad_s == 0
        assert all(1 <= np.linalg.norm(sample.center_m) <= 5.6 for sample in samples)
        translating = any(np.linalg.norm(sample.velocity_m_s) > 0.01 for sample in samples)
        spinning = any(abs(sample.spin_rad_s) > 0.01 for sample in samples)
        assert translating == (name in ("translation", "combined"))
        assert spinning == (name in ("spin", "combined"))
        assert np.linalg.norm(samples[1].velocity_m_s) < 0.05
    with pytest.raises(ValueError):
        ScenarioConfig(distance_m=6)
    with pytest.raises(ValueError):
        ScenarioConfig(ramp_s=0)


def test_harmonic_presets_keep_their_motion_and_configuration():
    for name in ("stationary", "translation", "spin", "combined"):
        built = target_motion(np.random.default_rng(5), PRESETS[name], 10.0)
        legacy = ArmorTargetMotion(np.random.default_rng(5), PRESETS[name])
        assert all(built.sample(t) == legacy.sample(t) for t in np.linspace(0, 10, 51))
        assert set(PRESETS[name].to_dict()) == {"motion", "distance_m", "translation_scale", "spin_scale",
                                                "speed_scale", "ramp_s"}
        assert ScenarioConfig(**PRESETS[name].to_dict()) == PRESETS[name]


def test_sampled_presets_vary_only_their_motion_and_stay_in_range():
    families = set()
    for name in ("stationary-sampled", "translation-sampled", "spin-sampled", "combined-sampled"):
        config = PRESETS[name]
        assert ScenarioConfig(**json.loads(json.dumps(config.to_dict()))) == config
        for seed in range(12):
            motion = target_motion(np.random.default_rng(seed), config, 10.0)
            parameters = motion.parameters()
            assert parameters == target_motion(np.random.default_rng(seed), config, 10.0).parameters()
            assert json.loads(json.dumps(parameters)) == parameters
            assert 2.5 <= parameters["start_distance_m"] <= 5.0
            samples = [motion.sample(t) for t in np.arange(0, 10.0, 0.01)]
            assert samples[0].velocity_m_s == (0, 0)
            distances = [np.linalg.norm(sample.center_m) for sample in samples]
            assert 1 <= min(distances) and max(distances) <= 5.6
            translating = config.motion in ("translation", "combined")
            spinning = config.motion in ("spin", "combined")
            assert (parameters["path"] is not None) == translating and (parameters["spin"] is not None) == spinning
            assert max(np.linalg.norm(sample.velocity_m_s) for sample in samples) <= 2.0 + 1e-9
            assert max(abs(sample.spin_rad_s) for sample in samples) <= 4 * math.pi + 1e-9
            if translating:
                families.add(parameters["path"]["family"])
                assert any(np.linalg.norm(sample.velocity_m_s) > 0.3 for sample in samples)
                if parameters["path"]["family"] == "arc":
                    np.testing.assert_allclose(distances, parameters["start_distance_m"])
                else:
                    low, high = parameters["path"]["distance_band_m"]
                    assert low - 1e-6 <= min(distances) and max(distances) <= high + 1e-6
            else:
                assert all(sample.velocity_m_s == (0.0, 0.0) for sample in samples)
            if spinning:
                # Already spinning at the first drawn speed (0.25-2 rev/s) and direction.
                spin = parameters["spin"]
                assert 0.5 * math.pi <= spin["initial_speed_rad_s"] == spin["segments"][0][1] <= 4 * math.pi
                assert samples[0].spin_rad_s == pytest.approx(spin["initial_direction"] * spin["initial_speed_rad_s"])
            else:
                assert all(sample.spin_rad_s == 0 for sample in samples)
    assert families == {"line", "arc"}


def test_spin_can_start_from_rest_and_older_sampled_configurations_do():
    config = replace(PRESETS["spin-sampled"], spin_starts_at_speed=False)
    motion = target_motion(np.random.default_rng(3), config, 10.0)
    assert motion.sample(0.0).spin_rad_s == 0 and motion.parameters()["spin"]["initial_speed_rad_s"] == 0
    # Sampled configurations saved before the option existed started from rest.
    row = PRESETS["spin-sampled"].to_dict()
    del row["spin_starts_at_speed"]
    assert ScenarioConfig.from_dict(row) == config
    assert ScenarioConfig.from_dict(PRESETS["spin-sampled"].to_dict()) == PRESETS["spin-sampled"]
    assert ScenarioConfig.from_dict(PRESETS["spin"].to_dict()) == PRESETS["spin"]
    with pytest.raises(ValueError, match="spin_starts_at_speed"):
        ScenarioConfig(profile="sampled", spin_starts_at_speed=1)


def test_sampled_speed_profiles_respect_limits_and_reverse():
    config = ScenarioConfig(motion="combined", profile="sampled", path_families=("line",),
                            start_distance_m=(4.0, 4.0), distance_band_m=(1.0, 1.0),
                            linear_speed_m_s=(1.5, 1.5), linear_accel_m_s2=(2.0, 2.0), linear_decel_m_s2=(4.0, 4.0),
                            linear_hold_s=(5.0, 5.0), linear_reversal_probability=0.0,
                            spin_speed_rad_s=(4.0, 4.0), spin_accel_rad_s2=(8.0, 8.0), spin_decel_rad_s2=(5.0, 5.0),
                            spin_hold_s=(2.0, 2.0), spin_reversal_probability=1.0)
    motion = SampledTargetMotion(np.random.default_rng(2), config, 6.0)
    times = np.arange(0, 6.0, MOTION_GRID_S)
    samples = [motion.sample(t) for t in times]
    spin = np.array([sample.spin_rad_s for sample in samples])
    rates = np.diff(spin) / MOTION_GRID_S
    speeding = np.abs(spin[1:]) > np.abs(spin[:-1]) + 1e-12
    assert np.max(np.abs(rates[speeding])) <= 8.0 + 1e-6 and np.max(np.abs(rates[~speeding])) <= 5.0 + 1e-6
    assert np.max(np.abs(spin)) == pytest.approx(4.0)
    # At 5 rad/s^2 the spin crosses zero 0.8 s after each reversal at 2 s and 4 s.
    crossings = times[1:][np.diff(np.sign(spin)) != 0]
    crossings = crossings[crossings > 0.1]
    np.testing.assert_allclose(crossings, [2.8, 4.8], atol=2 * MOTION_GRID_S)
    # A single 5 s segment without reversals still turns around at the ends of the line.
    path = motion.parameters()["path"]
    s_low, s_high = path["bounds_m"]
    heading = np.array([np.cos(path["heading_rad"]), np.sin(path["heading_rad"])])
    start = np.array(samples[0].center_m)
    along = np.array([(np.array(sample.center_m) - start) @ heading for sample in samples])
    assert s_low - 1e-3 <= along.min() and along.max() <= s_high + 1e-3
    velocity = np.array([np.array(sample.velocity_m_s) @ heading for sample in samples])
    assert np.count_nonzero(np.diff(np.sign(velocity[np.abs(velocity) > 0.2])) != 0) >= 1
    assert np.max(np.abs(np.diff(velocity))) / MOTION_GRID_S <= 4.0 + 1e-6
    with pytest.raises(ValueError, match="outside its generated horizon"):
        motion.sample(7.0)


def test_sampled_configuration_validation():
    for overrides in ({"profile": "spline"}, {"path_families": ()}, {"path_families": ("line", "line")},
                      {"path_families": ("zigzag",)}, {"start_distance_m": (0.5, 3.0)}, {"start_distance_m": (3, 6)},
                      {"linear_speed_m_s": (2.0, 1.0)}, {"spin_accel_rad_s2": (0.0, 1.0)},
                      {"spin_hold_s": (1.0,)}, {"linear_reversal_probability": 1.5}):
        with pytest.raises(ValueError):
            ScenarioConfig(**{"profile": "sampled", **overrides})


def test_seeded_motion_stays_in_range_with_continuous_rates():
    for seed in range(8):
        motion = ArmorTargetMotion(np.random.default_rng(seed))
        samples = [motion.sample(step * STEP_S) for step in range(1_001)]
        assert samples[0].velocity_m_s == (0.0, 0.0)
        assert samples[0].spin_rad_s == 0.0
        assert np.linalg.norm(np.ptp([sample.center_m for sample in samples], axis=0)) > 2.0
        assert np.ptp([sample.spin_rad_s for sample in samples]) > 1.0
        assert all(2.4 - 1e-12 <= math.hypot(*sample.center_m) <= 5.6 + 1e-12 for sample in samples)

        centers = np.array([sample.center_m for sample in samples])
        velocities = np.array([sample.velocity_m_s for sample in samples])
        angles = np.array([sample.yaw_rad for sample in samples])
        rates = np.array([sample.spin_rad_s for sample in samples])
        np.testing.assert_allclose((centers[2:] - centers[:-2]) / (2 * STEP_S), velocities[1:-1], atol=0.002)
        np.testing.assert_allclose((angles[2:] - angles[:-2]) / (2 * STEP_S), rates[1:-1], atol=0.002)
        assert np.max(np.linalg.norm(np.diff(velocities, axis=0), axis=1)) < 0.36
        assert np.max(np.abs(np.diff(rates))) < 0.18
