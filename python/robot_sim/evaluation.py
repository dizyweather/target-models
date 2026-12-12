"""Build matched motion cases for evaluating different policies."""

from dataclasses import dataclass

from .scenarios import HARMONIC_PRESETS, PRESETS


SEED_SPLITS = {"train": tuple(range(1000)), "validation": tuple(range(10_000, 10_064)),
               "evaluation": tuple(range(20_000, 20_064))}


@dataclass(frozen=True)
class EpisodeJob:
    case_id: str
    split: str
    seed: int
    scenario: str
    configuration: dict


def benchmark_jobs(*, split="evaluation", count=2, scenarios=HARMONIC_PRESETS):
    """Return one case per (scenario, seed). Reuse the same cases across policies."""
    if (split not in SEED_SPLITS or type(count) is not int or not 1 <= count <= len(SEED_SPLITS[split])
            or not scenarios or len(set(scenarios)) != len(scenarios) or any(name not in PRESETS for name in scenarios)):
        raise ValueError("Invalid split, seed count or scenario selection.")
    jobs = []
    for scenario in scenarios:
        for seed in SEED_SPLITS[split][:count]:
            case_id = f"{scenario}-s{seed}"
            jobs.append(EpisodeJob(case_id, split, seed, scenario, PRESETS[scenario].to_dict()))
    return jobs
