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
    slots = sampling.plan.slots
    assert slots is not None
    initial = _observations(*slots)
    sampling.reset(initial, torch.ones(10, dtype=torch.bool))
    sampling.step(initial, torch.zeros(10, dtype=torch.bool))
    assert [row["frames"] for row in sampling.receipt(10, 0).values()] == [8, 1, 1]


def test_planned_lanes_are_authorized_and_counted_without_resampling():
    request = EnvironmentSamplingSpec(
        unit="transition",
        weights={"short": 9, "long": 1},
        planned_lanes={"short": 1, "long": 1},
    )
    sampling = SceneTaskSampling(CONTRACT, request, 2, 7)
    slots = sampling.plan.slots
    assert slots is not None
    assert sorted(slots) == [0, 1]
    initial = _observations(*slots)
    sampling.reset(initial, torch.ones(2, dtype=torch.bool))
    sampling.step(initial, torch.zeros(2, dtype=torch.bool))
    assert [row["frames"] for row in sampling.receipt(2, 0).values()] == [1, 1, 0]
    with pytest.raises(ValueError, match="entire scene width"):
        SceneTaskSampling(CONTRACT, request, 3, 7)
    with pytest.raises(ValueError, match="matching tasks"):
        EnvironmentSamplingSpec(
            unit="transition",
            weights={"short": 1, "long": 0},
            planned_lanes={"short": 1, "long": 1},
        )
    with pytest.raises(ValueError, match="matching tasks"):
        EnvironmentSamplingSpec(unit="reset", weights={"short": 1}, planned_lanes={"short": 1})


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
