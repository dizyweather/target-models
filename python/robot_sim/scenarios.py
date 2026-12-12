"""Motion presets for repeatable simulations.

Harmonic motion combines sinusoids with seeded phases. Sampled motion draws
a path, speed changes, acceleration limits and reversals. A range with two
equal endpoints fixes the corresponding value. SampledTargetMotion.parameters()
returns the draws so a run can be inspected alongside its configuration.
"""

from dataclasses import dataclass, fields
import math

MOTIONS = ("stationary", "translation", "spin", "combined")
PATH_FAMILIES = ("line", "arc")
MIN_DISTANCE_M, MAX_DISTANCE_M = 1.0, 5.6  # Target center, keeping the chassis within 6 m.

_HARMONIC_FIELDS = ("motion", "distance_m", "translation_scale", "spin_scale", "speed_scale", "ramp_s")
_RANGES = ("start_distance_m", "distance_band_m", "arc_extent_rad",
           "linear_speed_m_s", "linear_accel_m_s2", "linear_decel_m_s2", "linear_hold_s",
           "spin_speed_rad_s", "spin_accel_rad_s2", "spin_decel_rad_s2", "spin_hold_s")


@dataclass(frozen=True)
class ScenarioConfig:
    motion: str = "combined"
    # Harmonic profile.
    distance_m: float = 4.0
    translation_scale: float = 1.0
    spin_scale: float = 1.0
    speed_scale: float = 1.0
    ramp_s: float = 0.65
    profile: str = "harmonic"
    # Sampled profile. Distances in meters from the origin, angles in radians.
    path_families: tuple = PATH_FAMILIES
    start_distance_m: tuple = (2.5, 5.0)
    # Width of the distance band the line path stays in. The start lies at a uniform point inside it.
    distance_band_m: tuple = (0.5, 2.0)
    # Total azimuth an arc (constant radius) may cover. The start lies at a uniform point inside it.
    arc_extent_rad: tuple = (0.3, 1.2)
    # Draw a new speed and direction for travel along the path every hold
    # interval, reversing with the given probability, and reached at the drawn
    # acceleration (speeding up) or deceleration (slowing down) limit. The target
    # also reverses, braking at its deceleration limit, at the ends of its path.
    linear_speed_m_s: tuple = (0.5, 2.0)
    linear_accel_m_s2: tuple = (1.0, 4.0)
    linear_decel_m_s2: tuple = (2.0, 6.0)
    linear_hold_s: tuple = (0.4, 1.5)
    linear_reversal_probability: float = 0.5
    # Chassis spin, with the same scheme and no bounds. 0.25-2 rev/s, reached in
    # about 0.5-2 s. These ranges are estimates.
    spin_speed_rad_s: tuple = (0.5 * math.pi, 4.0 * math.pi)
    spin_accel_rad_s2: tuple = (6.0, 25.0)
    spin_decel_rad_s2: tuple = (6.0, 25.0)
    spin_hold_s: tuple = (0.5, 2.0)
    spin_reversal_probability: float = 0.3
    # False starts the spin from rest.
    spin_starts_at_speed: bool = True

    def __post_init__(self):
        if self.motion not in MOTIONS:
            raise ValueError("Unknown target motion.")
        if self.profile not in ("harmonic", "sampled"):
            raise ValueError("Unknown motion profile.")
        values = (self.distance_m, self.translation_scale, self.spin_scale, self.speed_scale, self.ramp_s)
        if not all(math.isfinite(value) and value >= 0 for value in values) or min(self.speed_scale, self.ramp_s) <= 0:
            raise ValueError("Expected finite motion scales and positive speed/ramp duration.")
        # Convert JSON lists to tuples so configurations compare and hash alike.
        families = tuple(self.path_families) if isinstance(self.path_families, (list, tuple)) else ()
        object.__setattr__(self, "path_families", families)
        if not families or len(set(families)) != len(families) or any(family not in PATH_FAMILIES for family in families):
            raise ValueError("Expected distinct path families from line and arc.")
        for name in _RANGES:
            value = getattr(self, name)
            pair = tuple(value) if isinstance(value, (list, tuple)) else ()
            if (len(pair) != 2 or any(type(end) not in (int, float) or not math.isfinite(end) for end in pair)
                    or not 0 <= pair[0] <= pair[1]):
                raise ValueError(f"Expected a nonnegative (low, high) range for {name}.")
            object.__setattr__(self, name, tuple(float(end) for end in pair))
        if type(self.spin_starts_at_speed) is not bool:
            raise ValueError("Expected a boolean spin_starts_at_speed.")
        for name in ("linear_reversal_probability", "spin_reversal_probability"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"Expected a probability for {name}.")
        for name in ("linear_accel_m_s2", "linear_decel_m_s2", "linear_hold_s",
                     "spin_accel_rad_s2", "spin_decel_rad_s2", "spin_hold_s"):
            if getattr(self, name)[0] <= 0:
                raise ValueError(f"Expected a positive range for {name}.")
        if self.profile == "harmonic":
            excursion = 1.6 * self.translation_scale if self.motion in ("translation", "combined") else 0
            low, high = self.distance_m - excursion, self.distance_m + excursion
        else:
            low, high = self.start_distance_m
        if low < MIN_DISTANCE_M or high > MAX_DISTANCE_M:
            raise ValueError("Target center must stay 1–5.6 m away, keeping the chassis within 6 m.")

    @classmethod
    def from_dict(cls, row):
        """Inverse of ``to_dict``. Sampled configurations saved before
        ``spin_starts_at_speed`` existed started from rest."""
        row = dict(row)
        if row.get("profile") == "sampled":
            row.setdefault("spin_starts_at_speed", False)
        return cls(**row)

    def to_dict(self):
        """JSON form. Harmonic configurations keep their original keys, for backwards compatibility."""
        row = {field.name: getattr(self, field.name) for field in fields(self)}
        if self.profile == "harmonic":
            return {key: row[key] for key in _HARMONIC_FIELDS}
        return {key: list(value) if isinstance(value, tuple) else value for key, value in row.items()}


PRESETS = {
    "stationary": ScenarioConfig(motion="stationary"),
    "translation": ScenarioConfig(motion="translation"),
    "spin": ScenarioConfig(motion="spin"),
    "combined": ScenarioConfig(),
    # Sampled cases vary starting distance and bearing even in the stationary preset.
    "stationary-sampled": ScenarioConfig(motion="stationary", profile="sampled"),
    "translation-sampled": ScenarioConfig(motion="translation", profile="sampled"),
    "spin-sampled": ScenarioConfig(motion="spin", profile="sampled"),
    "combined-sampled": ScenarioConfig(motion="combined", profile="sampled"),
}
HARMONIC_PRESETS = ("stationary", "translation", "spin", "combined")
