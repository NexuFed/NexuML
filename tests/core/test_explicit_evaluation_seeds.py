import pytest
from pydantic import ValidationError

from nexuml.core.config import ResolvedConfig
from nexuml.core.types import PolicyEvaluationSpec, PolicyVideoSpec
from nexuml.evaluation.policy import evaluate_policy
from nexuml_library.scenarios.reinforcement.gymnasium import cartpole_ppo
from test_rl_evaluation import FakeEnvironment, FakePolicy, FakeRuntime


@pytest.mark.parametrize(("explicit", "expected"), [(None, [7, 8, 9]), ((7, 101, 9), [7, 101, 9])])
def test_evaluation_seeds_reach_resets_reports_and_media(monkeypatch, explicit, expected):
    FakeEnvironment.instances.clear()
    monkeypatch.setattr(FakeEnvironment, "factory", FakeRuntime)
    scenario = cartpole_ppo(total_frames=32, frames_per_batch=16)
    scenario.interaction.environment = FakeEnvironment()
    scenario.policy_evaluation = PolicyEvaluationSpec(
        episodes=3,
        seed=7,
        episode_seeds=explicit,
        max_steps_per_episode=2,
        video=PolicyVideoSpec(enabled=True, fps=10, max_frames=2),
    )
    scenario = ResolvedConfig.from_yaml(
        ResolvedConfig.from_scenario(scenario).to_yaml()
    ).to_scenario()
    reports, media = [], []
    evaluate_policy(
        FakePolicy(),
        scenario,
        episode_report_sink=reports.append,
        media_sink=lambda frames, metadata: media.append(metadata),
    )
    runtimes = FakeEnvironment.instances
    assert len(runtimes) == (1 if explicit is None else len(expected))
    assert [seed for runtime in runtimes for seed in runtime.resets] == expected
    assert [row["seed"] for row in reports[0]["episodes"]] == expected
    assert media[0]["seeds"] == expected
    assert all(row["steps"] == 2 for row in reports[0]["episodes"])


def test_explicit_seed_count_must_match():
    with pytest.raises(ValidationError, match="episode_seeds must match episodes"):
        PolicyEvaluationSpec(episodes=2, episode_seeds=(7,))
