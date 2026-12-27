"""Select training windows without changing the eligible episode view."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from random import Random

from nexuml.core.types import EpisodeSamplingSpec


@dataclass(frozen=True)
class EpisodeSchedule:
    """Local draw order and aggregate eligibility for one epoch."""

    draws: list[tuple[str, list[int]]]
    requested: dict[str, int]
    eligible: dict[str, tuple[int, int]]

    def summarize_consumption(
        self, epoch_windows: Mapping[int, int], *, start_window: int = 0
    ) -> dict[str, dict[str, int]]:
        """Count completed and partial draws from the first epoch's restored cursor.

        Returns:
            Per-task counts of eligible, requested, scheduled and consumed units.

        Raises:
            ValueError: If an epoch consumed more windows than the schedule contains.
        """
        counts = {
            task: {
                "eligible_episodes": self.eligible.get(task, (0, 0))[0],
                "eligible_windows": self.eligible.get(task, (0, 0))[1],
                "requested_draws_per_epoch": self.requested.get(task, 0),
                "scheduled_draws_per_epoch": 0,
                "completed_draws": 0,
                "partial_draws": 0,
                "consumed_windows": 0,
            }
            for task in sorted(self.eligible.keys() | self.requested.keys())
        }
        for task, _ in self.draws:
            counts[task]["scheduled_draws_per_epoch"] += 1
        width = sum(len(windows) for _, windows in self.draws)
        if (
            type(start_window) is not int
            or start_window < 0
            or (start_window and start_window >= width)
        ):
            raise ValueError("Episode cursor is outside the scheduled epoch")
        for index, (_, consumed) in enumerate(sorted(epoch_windows.items())):
            start = start_window if index == 0 else 0
            if type(consumed) is not int or consumed < 0 or start + consumed > width:
                raise ValueError("Weighted fit consumed windows outside its scheduled draws")
            stop = start + consumed
            position = 0
            for task, windows in self.draws:
                if position >= stop:
                    break
                end = position + len(windows)
                visited = min(end, stop) - max(position, start)
                if visited > 0:
                    counts[task]["consumed_windows"] += visited
                    counts[task][
                        "completed_draws" if visited == len(windows) else "partial_draws"
                    ] += 1
                position = end
        return counts


def build_episode_schedule(meta, spec: EpisodeSamplingSpec) -> EpisodeSchedule:
    """Resolve seeded task quotas over split-relative units with largest remainders.

    Returns:
        Draws in visit order; each episode draw retains its recorded window order.

    Raises:
        ValueError: If metadata, task mass or the requested draw budget is invalid.
    """
    columns = ["source_dataset", "episode_index", "task", "split"]
    if meta is None or not set(columns) <= set(meta):
        raise ValueError("Episode sampling requires split, source, episode and task metadata")
    if meta[columns].isna().any().any() or set(meta["split"]) != {"train"}:
        raise ValueError("Episode sampling requires complete training metadata")

    episodes = {}
    for index, (source, episode, task, _split) in enumerate(
        meta[columns].itertuples(index=False, name=None)
    ):
        if not isinstance(task, str) or not task.strip():
            raise ValueError("An episode requires a named task")
        expected, windows = episodes.setdefault((source, episode), (task, []))
        if task != expected:
            raise ValueError("An episode cannot belong to multiple tasks")
        windows.append(index)

    pools = defaultdict(list)
    eligible = {}
    for task, windows in episodes.values():
        episodes_count, windows_count = eligible.get(task, (0, 0))
        eligible[task] = (episodes_count + 1, windows_count + len(windows))
        if spec.unit == "episode":
            pools[task].append(windows)
        else:
            pools[task].extend([window] for window in windows)
    weights = {task: Fraction(str(value)) for task, value in spec.weights.items() if value}
    if missing := weights.keys() - pools.keys():
        raise ValueError(
            f"No eligible {spec.unit} units for positive-weight tasks: {sorted(missing)}"
        )
    total = sum(weights.values())
    quotas = {task: spec.draws * weight / total for task, weight in weights.items()}
    counts = {task: int(quota) for task, quota in quotas.items()}
    remainder = spec.draws - sum(counts.values())
    for task in sorted(quotas, key=lambda task: (counts[task] - quotas[task], task))[:remainder]:
        counts[task] += 1

    rng = Random(spec.seed)
    units = []
    for task in sorted(counts):
        pool, count = pools[task], counts[task]
        if spec.replacement == "with":
            chosen = rng.choices(pool, k=count)
        else:
            if count > len(pool) and spec.shortfall == "error":
                raise ValueError(
                    f"Task {task!r} cannot meet its {spec.unit} quota without replacement"
                )
            chosen = rng.sample(pool, k=min(count, len(pool)))
        units.extend((task, windows) for windows in chosen)
    rng.shuffle(units)
    return EpisodeSchedule(units, {task: counts.get(task, 0) for task in spec.weights}, eligible)
