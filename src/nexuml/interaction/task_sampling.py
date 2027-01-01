"""Task selection for a bounded fit inside one installed simulator scene."""

from dataclasses import dataclass
from fractions import Fraction
import math
from random import Random
from typing import Annotated, Literal

import torch
from pydantic import Field, FiniteFloat, StrictInt, field_validator, model_validator

from nexuml.core.types import SpecModel


class EnvironmentSamplingSpec(SpecModel):
    """Relative mass per authorized task in resets or physical transitions."""

    unit: Literal["transition", "reset"]
    weights: dict[str, Annotated[FiniteFloat, Field(ge=0)]]
    rounding: Literal["exact", "largest_remainder"] = "exact"
    planned_lanes: dict[str, Annotated[StrictInt, Field(ge=0)]] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @field_validator("weights")
    @classmethod
    def _positive_task_mass(cls, weights: dict[str, float]) -> dict[str, float]:
        if any(not task.strip() for task in weights) or not any(weights.values()):
            raise ValueError("Environment sampling requires named tasks with positive total weight")
        return weights

    @model_validator(mode="after")
    def _check_rounding(self):
        if self.unit == "reset" and self.rounding != "exact":
            raise ValueError("Reset sampling draws at episode start and does not round quotas")
        if self.planned_lanes is not None and (
            self.unit != "transition"
            or self.planned_lanes.keys() != self.weights.keys()
            or any(count and not self.weights[name] for name, count in self.planned_lanes.items())
        ):
            raise ValueError("Planned lanes require a transition assignment to matching tasks")
        return self


class SceneTaskContract(SpecModel):
    """The installed task names and their one-hot slice in an actor observation."""

    choices: tuple[str, ...] = Field(min_length=1)
    observation: str = Field(min_length=1, pattern=r"\S")
    offset: Annotated[StrictInt, Field(ge=0)]

    @field_validator("choices")
    @classmethod
    def _unique_choices(cls, choices):
        if any(not name.strip() for name in choices) or len(set(choices)) != len(choices):
            raise ValueError("Scene task choices must be distinct nonempty names")
        return choices


def allocate_task_quotas(weights: dict[str, float], units: int, *, exact: bool) -> dict[str, int]:
    """Allocate whole units; ties favor task names in lexical order.

    Returns:
        The allocated count per requested task, including zero-weight choices.

    Raises:
        ValueError: If exact allocation cannot realize the requested proportions.
    """
    mass = {task: Fraction(str(value)) for task, value in weights.items()}
    total = sum(mass.values())
    quotas = {task: units * weight / total for task, weight in mass.items()}
    counts = {task: int(quota) for task, quota in quotas.items()}
    remaining = units - sum(counts.values())
    if exact and remaining:
        raise ValueError("Requested task mix cannot be realized in whole rollout units")
    ranked = sorted(mass, key=lambda task: (counts[task] - quotas[task], task))
    for task in ranked[:remaining]:
        counts[task] += 1
    return counts


@dataclass(frozen=True)
class SceneTaskPlan:
    """Only numeric assignment data crosses into the installed native task factory."""

    choices: tuple[str, ...]
    seed: int
    weights: tuple[float, ...]
    slots: tuple[int, ...] | None


def scene_lane_quotas(spec: EnvironmentSamplingSpec, width: int) -> dict[str, int]:
    """Allocate or validate the scene's per-task lane counts.

    Returns:
        The lane count for each task.

    Raises:
        ValueError: If planned lanes do not match the scene width.
    """
    if spec.planned_lanes is None:
        return allocate_task_quotas(spec.weights, width, exact=spec.rounding == "exact")
    if sum(spec.planned_lanes.values()) != width:
        raise ValueError("Planned lanes must account for the entire scene width")
    return spec.planned_lanes


class SceneTaskSampling:
    """Validate one scene's task assignments and measure actual resets and transitions."""

    def __init__(
        self, contract: SceneTaskContract, spec: EnvironmentSamplingSpec, width: int, seed: int
    ):
        if spec.weights.keys() - set(contract.choices):
            raise ValueError("Environment sampling requests an unauthorized scene task")
        weights = tuple(spec.weights.get(task, 0.0) for task in contract.choices)
        slots = None
        if spec.unit == "transition":
            quotas = scene_lane_quotas(spec, width)
            order = [
                i for i, task in enumerate(contract.choices) for _ in range(quotas.get(task, 0))
            ]
            Random(seed).shuffle(order)
            slots = tuple(order)
        else:
            # Scaling avoids overflow when the reset sampler sums the finite masses.
            maximum = max(weights)
            weights = tuple(weight / maximum for weight in weights)
        self._initialize_recorder(
            contract, width, SceneTaskPlan(contract.choices, seed, weights, slots)
        )

    @classmethod
    def _from_plan(cls, contract: SceneTaskContract, width: int, plan: SceneTaskPlan):
        if (
            plan.choices != contract.choices
            or type(plan.seed) is not int
            or not 0 <= plan.seed < 2**32
            or len(plan.weights) != len(plan.choices)
            or not any(plan.weights)
            or any(
                type(weight) is not float or not math.isfinite(weight) or weight < 0
                for weight in plan.weights
            )
        ):
            raise ValueError("Invalid precomputed scene task plan")
        if plan.slots is not None and (
            len(plan.slots) != width
            or any(
                type(slot) is not int
                or not 0 <= slot < len(plan.weights)
                or plan.weights[slot] == 0
                for slot in plan.slots
            )
        ):
            raise ValueError("Invalid precomputed scene lane allocation")
        sampling = cls.__new__(cls)
        sampling._initialize_recorder(contract, width, plan)
        return sampling

    def _initialize_recorder(self, contract: SceneTaskContract, width: int, plan: SceneTaskPlan):
        self.plan = plan
        self._width = width
        self._observation = contract.observation
        self._offset = contract.offset
        self._active = None
        self._counts = None
        self._allowed = None
        self._expected = None

    def _selection(self, observations):
        assert self._allowed is not None
        choices = len(self.plan.choices)
        assignment = observations[self._observation][:, self._offset : self._offset + choices]
        selected = assignment == 1
        if (
            selected.shape != (self._width, choices)
            or not torch.all((assignment == 0) | selected)
            or not torch.all(selected.sum(dim=1) == 1)
            or torch.any(selected & ~self._allowed)
        ):
            raise ValueError("Native scene did not report an authorized one-hot task per slot")
        if self._expected is not None and not torch.equal(selected, self._expected):
            raise ValueError("Native scene did not follow its fixed transition allocation")
        return selected

    def reset(self, observations, mask) -> None:
        """Record a real native reset, after excluding cached reset acknowledgments."""
        if self._counts is None:
            device = mask.device
            self._counts = torch.zeros(
                (3, len(self.plan.choices)), dtype=torch.int64, device=device
            )
            self._allowed = torch.tensor([w > 0 for w in self.plan.weights], device=device)
            if self.plan.slots is not None:
                selectors = torch.arange(len(self.plan.choices), device=device)
                self._expected = torch.tensor(self.plan.slots, device=device)[:, None] == selectors
        self._record_selection(observations, mask)

    def _record_selection(self, observations, mask):
        assert self._counts is not None
        selected = self._selection(observations)
        if self._active is not None and torch.any((self._active != selected) & ~mask[:, None]):
            raise ValueError("Native scene changed a task before its episode reset")
        self._counts[0].add_((selected & mask[:, None]).sum(dim=0))
        self._active = selected

    def step(self, observations, done) -> None:
        """Count endings against the previous task and resets against the new one."""
        assert self._counts is not None and self._active is not None
        self._counts[1].add_(self._active.sum(dim=0))
        self._counts[2].add_((self._active & done[:, None]).sum(dim=0))
        self._record_selection(observations, done)

    def receipt(self, frames: int, episodes: int) -> dict[str, dict[str, int]]:
        """Check measured task totals against the learner and return aggregate counts.

        Returns:
            Per-task resets, physical transitions and completed episodes.

        Raises:
            ValueError: If the readout disagrees with collected work or fixed allocation.
        """
        if self._counts is None:
            raise ValueError("Scheduled scene returned no task counts")
        resets, transitions, completions = self._counts.tolist()
        if sum(transitions) != frames or sum(completions) != episodes:
            raise ValueError("Scene task counts do not match the collected rollout totals")
        receipt = {}
        for i, name in enumerate(self.plan.choices):
            task = dict(resets=resets[i], frames=transitions[i], completed_episodes=completions[i])
            if self.plan.slots is not None:
                task["planned_frames"] = self.plan.slots.count(i) * (frames // self._width)
                if task["frames"] != task["planned_frames"]:
                    raise ValueError("Scene did not meet its planned transition quota")
            receipt[name] = task
        return receipt
