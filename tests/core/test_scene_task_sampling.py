import pytest
import torch

from nexuml.interaction.task_sampling import (
    EnvironmentSamplingSpec,
    SceneTaskContract,
    SceneTaskSampling,
)


CONTRACT = SceneTaskContract(choices=("short", "long", "unused"), observation="goal", offset=1)


def _observations(*choices):
    encoding = torch.zeros(len(choices), 4)
    encoding[torch.arange(len(choices)), torch.tensor(choices) + 1] = 1
    return {"goal": encoding}


def test_reset_counts_follow_new_tasks_and_completions_follow_ending_tasks():
    sampling = SceneTaskSampling(
        CONTRACT, EnvironmentSamplingSpec(unit="reset", weights={"short": 1, "long": 1}), 2, 4
    )
    sampling.reset(_observations(0, 1), torch.tensor([True, True]))
    sampling.step(_observations(1, 1), torch.tensor([True, False]))
    sampling.step(_observations(1, 1), torch.tensor([False, False]))
    assert sampling.receipt(4, 1) == {
        "short": {"resets": 1, "frames": 1, "completed_episodes": 1},
        "long": {"resets": 2, "frames": 3, "completed_episodes": 0},
        "unused": {"resets": 0, "frames": 0, "completed_episodes": 0},
    }


def test_transition_weights_assign_whole_slots_before_any_reset():
    weights = {"short": 80, "long": 10, "unused": 10}
    request = EnvironmentSamplingSpec(unit="transition", weights=weights)
    with pytest.raises(ValueError, match="whole rollout units"):
        SceneTaskSampling(CONTRACT, request, 8, 7)
    sampling = SceneTaskSampling(CONTRACT, request, 10, 7)
    assert sampling.plan == SceneTaskSampling(CONTRACT, request, 10, 7).plan
    assert sampling.plan.slots is not None
    initial = _observations(*sampling.plan.slots)
    sampling.reset(initial, torch.ones(10, dtype=torch.bool))
    sampling.step(initial, torch.zeros(10, dtype=torch.bool))
    assert [row["frames"] for row in sampling.receipt(10, 0).values()] == [8, 1, 1]


def test_scene_uses_assigned_lanes_and_checks_the_width(monkeypatch):
    request = EnvironmentSamplingSpec(
        unit="transition",
        weights={"short": 95, "long": 3, "unused": 2},
        rounding="largest_remainder",
        planned_lanes={"short": 8, "long": 0, "unused": 0},
    )
    with pytest.raises(ValueError, match="entire scene width"):
        SceneTaskSampling(CONTRACT, request, 10, 7)

    def reallocates(*args, **kwargs):
        raise AssertionError("scene must use its assigned lanes")

    monkeypatch.setattr("nexuml.interaction.task_sampling.allocate_task_quotas", reallocates)
    sampling = SceneTaskSampling(CONTRACT, request, 8, 7)
    assert sampling.plan.slots == (0,) * 8
    initial = _observations(*sampling.plan.slots)
    sampling.reset(initial, torch.ones(8, dtype=torch.bool))
    sampling.step(initial, torch.zeros(8, dtype=torch.bool))
    assert [row["frames"] for row in sampling.receipt(8, 0).values()] == [8, 0, 0]


@pytest.mark.parametrize(
    ("next_choices", "message"),
    [((2, 1), "authorized one-hot"), ((1, 1), "before its episode reset")],
)
def test_native_scene_rejects_out_of_scope_or_mid_episode_changes(next_choices, message):
    sampling = SceneTaskSampling(
        CONTRACT, EnvironmentSamplingSpec(unit="reset", weights={"short": 1, "long": 1}), 2, 4
    )
    sampling.reset(_observations(0, 1), torch.tensor([True, True]))
    with pytest.raises(ValueError, match=message):
        sampling.step(_observations(*next_choices), torch.tensor([False, False]))
