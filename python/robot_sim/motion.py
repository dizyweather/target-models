"""Planar translation and chassis rotation on a shared clock in seconds."""

from dataclasses import dataclass
import math

import numpy as np

from .scenarios import MAX_DISTANCE_M, MIN_DISTANCE_M, ScenarioConfig


def _harmonics(rng, *amplitude_and_rate):
    return tuple((amplitude, rate, rng.uniform(0, math.tau)) for amplitude, rate in amplitude_and_rate)


def _oscillation(time_s, harmonics):
    value = rate = 0.0
    for amplitude, frequency, phase in harmonics:
        angle = frequency * time_s + phase
        value += amplitude * math.sin(angle)
        rate += amplitude * frequency * math.cos(angle)
    return value, rate


@dataclass(frozen=True)
class ArmorTargetSample:
    center_m: tuple[float, float]
    velocity_m_s: tuple[float, float]
    yaw_rad: float
    spin_rad_s: float


class ArmorTargetMotion:
    """Seeded planar motion around the origin with independent chassis yaw."""

    def __init__(self, rng, config=None):
        self.config = ScenarioConfig() if config is None else config
        # Amplitudes are meters for radius and radians for the angles. Frequencies are rad/s.
        self._radius = _harmonics(rng, (1.0, 0.49), (0.6, 0.83))
        self._orbit = _harmonics(rng, (0.48, 0.64), (0.22, 1.12))
        self._spin = _harmonics(rng, (2.7, 0.76), (0.75, 1.37))
        # Start near the positive x-axis, then roam around the origin.
        self._azimuth = rng.uniform(-0.45, 0.45) - _oscillation(0.0, self._orbit)[0]
        self._orbit_drift = rng.choice((-1.0, 1.0)) * rng.uniform(0.20, 0.35)
        self._yaw = rng.uniform(-math.pi, math.pi)
        self._spin_drift = rng.uniform(-0.7, 0.7)
        translation = self.config.translation_scale if self.config.motion in ("translation", "combined") else 0.0
        spin = self.config.spin_scale if self.config.motion in ("spin", "combined") else 0.0
        self._radius = tuple((a * translation, f, p) for a, f, p in self._radius)
        orbit_start = _oscillation(0.0, self._orbit)[0]
        self._orbit = tuple((a * translation, f, p) for a, f, p in self._orbit)
        # Preserve the sampled starting azimuth, including when motion is disabled.
        self._azimuth += orbit_start - _oscillation(0.0, self._orbit)[0]
        self._orbit_drift *= translation
        self._spin = tuple((a * spin, f, p) for a, f, p in self._spin)
        self._spin_drift *= spin

    def sample(self, time_s):
        # Ease the trajectory clock in from rest. Its derivative ramps from 0 to 1.
        clock_rate = -math.expm1(-time_s / self.config.ramp_s)
        time = (time_s - self.config.ramp_s * clock_rate) * self.config.speed_scale
        clock_rate *= self.config.speed_scale
        radius_offset, radial_rate = _oscillation(time, self._radius)
        orbit_offset, orbit_rate = _oscillation(time, self._orbit)
        spin_offset, spin_rate = _oscillation(time, self._spin)
        radius = self.config.distance_m + radius_offset
        azimuth = self._azimuth + self._orbit_drift * time + orbit_offset
        yaw = self._yaw + self._spin_drift * time + spin_offset
        c, s = math.cos(azimuth), math.sin(azimuth)
        tangential_rate = radius * (self._orbit_drift + orbit_rate)
        return ArmorTargetSample(
            (radius * c, radius * s),
            (clock_rate * (radial_rate * c - tangential_rate * s),
             clock_rate * (radial_rate * s + tangential_rate * c)),
            yaw,
            clock_rate * (self._spin_drift + spin_rate),
        )

    def parameters(self):
        return {"profile": "harmonic", "azimuth_rad": float(self._azimuth), "yaw_rad": float(self._yaw),
                "orbit_drift_rad_s": float(self._orbit_drift), "spin_drift_rad_s": float(self._spin_drift)}


MOTION_GRID_S = 0.005  # Acceleration is constant over each interval, so samples are exact at any time.


def _uniform(rng, bounds):
    low, high = bounds
    return float(rng.uniform(low, high)) if high > low else float(low)


def _speed_segments(rng, horizon_s, speeds, accels, decels, holds, reversal_probability):
    """Draw [start s, target speed, reverse, accel, decel] rows covering the horizon."""
    segments, time_s = [], 0.0
    while time_s < horizon_s:
        reverse = bool(segments) and bool(rng.random() < reversal_probability)
        segments.append([time_s, _uniform(rng, speeds), reverse, _uniform(rng, accels), _uniform(rng, decels)])
        time_s += _uniform(rng, holds)
    return segments


class _Axis:
    """One coordinate driven toward piecewise speed targets with acceleration limits.

    The target direction flips at a segment marked reverse, and before a bound
    once the deceleration limit can just stop the axis there.
    """

    def __init__(self, segments, direction, horizon_s, bounds=None, initial_speed=0.0):
        steps = math.ceil(horizon_s / MOTION_GRID_S)
        self.horizon_s = steps * MOTION_GRID_S
        position, velocity, acceleration = [0.0], [direction * initial_speed], []
        index, dt = -1, MOTION_GRID_S
        # Braking for a bound may span segments, so plan it with the weakest deceleration limit.
        bound_decel = min(segment[4] for segment in segments)
        for step in range(steps):
            while index + 1 < len(segments) and segments[index + 1][0] <= step * dt + 1e-12:
                index += 1
                direction = -direction if segments[index][2] else direction
            _, speed, _, accel, decel = segments[index]
            x, v = position[-1], velocity[-1]

            def change_toward(direction):
                target = direction * speed
                rate = accel if target * v >= 0 and abs(target) > abs(v) else decel
                return min(max(target - v, -rate * dt), rate * dt)

            change = change_toward(direction)
            if bounds is not None:
                # Turn back now if the state after this step could no longer stop before the bound.
                after_x, after_v = x + v * dt + 0.5 * change * dt, v + change
                ahead = bounds[1] - after_x if direction > 0 else after_x - bounds[0]
                closing = max(0.0, after_v * direction)
                if ahead <= closing * closing / (2 * bound_decel) + 1e-9:
                    direction = -direction
                    change = change_toward(direction)
            acceleration.append(change / dt)
            position.append(x + v * dt + 0.5 * change * dt)
            velocity.append(v + change)
        self._position, self._velocity, self._acceleration = position, velocity, acceleration

    def sample(self, time_s):
        if not -1e-9 <= time_s <= self.horizon_s + 1e-9:
            raise ValueError("Motion sampled outside its generated horizon.")
        index = min(max(int(time_s / MOTION_GRID_S), 0), len(self._acceleration) - 1)
        tau = time_s - index * MOTION_GRID_S
        a = self._acceleration[index]
        return (self._position[index] + self._velocity[index] * tau + 0.5 * a * tau * tau,
                self._velocity[index] + a * tau)


class SampledTargetMotion:
    """Target motion drawn from a ScenarioConfig's ranges.

    The center starts at rest. The chassis starts at rest or, with
    ``spin_starts_at_speed``, already spinning at its first target speed. The center travels along a line (within a band
    of distances from the origin) or an arc (at constant distance), and its
    chassis spins, each under piecewise speed targets with acceleration limits.
    All draws come from one child generator in a fixed order, and
    ``parameters()`` records them.
    """

    def __init__(self, rng, config, horizon_s):
        config = ScenarioConfig(profile="sampled") if config is None else config
        self.config = config
        rng = np.random.default_rng(int(rng.integers(0, 2**63)))
        self._distance = _uniform(rng, config.start_distance_m)
        self._bearing = float(rng.uniform(-0.45, 0.45))  # Near the positive x-axis, as the presets.
        self._yaw = float(rng.uniform(-math.pi, math.pi))
        self._path = self._linear = self._spin = None
        if config.motion in ("translation", "combined"):
            family = config.path_families[int(rng.integers(len(config.path_families)))]
            if family == "line":
                self._path = self._line(rng, config)
            else:
                extent, fraction = _uniform(rng, config.arc_extent_rad), float(rng.random())
                self._path = {"family": "arc", "extent_rad": extent,
                              "bounds_m": [-extent * fraction * self._distance, extent * (1 - fraction) * self._distance]}
            direction = 1 if rng.random() < 0.5 else -1
            segments = _speed_segments(rng, horizon_s, config.linear_speed_m_s, config.linear_accel_m_s2,
                                       config.linear_decel_m_s2, config.linear_hold_s,
                                       config.linear_reversal_probability)
            self._linear = {"initial_direction": direction, "segments": segments}
            self._travel = _Axis(segments, direction, horizon_s, bounds=self._path["bounds_m"])
        if config.motion in ("spin", "combined"):
            direction = 1 if rng.random() < 0.5 else -1
            segments = _speed_segments(rng, horizon_s, config.spin_speed_rad_s, config.spin_accel_rad_s2,
                                       config.spin_decel_rad_s2, config.spin_hold_s, config.spin_reversal_probability)
            initial_speed = segments[0][1] if config.spin_starts_at_speed else 0.0
            self._spin = {"initial_direction": direction, "initial_speed_rad_s": initial_speed, "segments": segments}
            self._turn = _Axis(segments, direction, horizon_s, initial_speed=initial_speed)

    def _line(self, rng, config):
        heading = float(rng.uniform(-math.pi, math.pi))
        width, fraction = _uniform(rng, config.distance_band_m), float(rng.random())
        low = max(MIN_DISTANCE_M, self._distance - width * fraction)
        high = min(MAX_DISTANCE_M, low + width)
        # Keep a small margin inside the band for braking discretization.
        inner_low, inner_high = min(low + 0.02, self._distance), max(high - 0.02, self._distance)
        # |p0 + s u|^2 = s^2 + 2 B s + d0^2, with B = p0 . u.
        b = self._distance * math.cos(heading - self._bearing)
        root = math.sqrt(max(0.0, b * b - self._distance ** 2 + inner_high ** 2))
        lower, upper = -b - root, -b + root
        disc = b * b - self._distance ** 2 + inner_low ** 2
        if disc > 0:  # Stop where the line first meets the inner circle.
            near, far = -b - math.sqrt(disc), -b + math.sqrt(disc)
            lower, upper = (lower, min(upper, near)) if near >= 0 else (max(lower, far), upper)
        return {"family": "line", "heading_rad": heading, "distance_band_m": [low, high],
                "bounds_m": [min(lower, 0.0), max(upper, 0.0)]}

    def sample(self, time_s):
        x0, y0 = self._distance * math.cos(self._bearing), self._distance * math.sin(self._bearing)
        center, velocity = (x0, y0), (0.0, 0.0)
        if self._path is not None:
            s, v = self._travel.sample(time_s)
            if self._path["family"] == "line":
                ux, uy = math.cos(self._path["heading_rad"]), math.sin(self._path["heading_rad"])
                center, velocity = (x0 + s * ux, y0 + s * uy), (v * ux, v * uy)
            else:
                angle = self._bearing + s / self._distance
                c, sn = math.cos(angle), math.sin(angle)
                center, velocity = (self._distance * c, self._distance * sn), (-v * sn, v * c)
        yaw, spin = self._yaw, 0.0
        if self._spin is not None:
            turned, spin = self._turn.sample(time_s)
            yaw += turned
        return ArmorTargetSample(center, velocity, yaw, spin)

    def parameters(self):
        return {"profile": "sampled", "start_distance_m": self._distance, "bearing_rad": self._bearing,
                "yaw_rad": self._yaw, "path": self._path, "linear": self._linear, "spin": self._spin}


def target_motion(rng, config, horizon_s):
    """Build the configured profile's motion. ``horizon_s`` bounds sampled motion."""
    if config is not None and config.profile == "sampled":
        return SampledTargetMotion(rng, config, horizon_s)
    return ArmorTargetMotion(rng, config)
