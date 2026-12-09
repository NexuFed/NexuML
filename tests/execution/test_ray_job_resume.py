"""Worker-side frozen-resume validation, without loading a learner or simulator."""

import pytest
import torch

from nexuml.core.config import ResolvedConfig
from nexuml.core.serialization import lower_model
from nexuml.core.types import ScenarioSpec
from nexuml.execution.ray_job import _validate_remote_resume
from nexuml_library.environments.isaaclab import ViserSpec, isaac_task_config
from nexuml_library.scenarios.reinforcement.isaaclab import isaac_cartpole_learning_ppo


def test_matching_worker_resume_uses_original_checkpoint_path(monkeypatch, tmp_path):
    scenario = ScenarioSpec(name="frozen-resume")
    config = tmp_path / "request.yaml"
    ResolvedConfig.from_scenario(scenario).save(config)
    seen = []
    monkeypatch.setattr(
        "nexuml.training.lightning.load_scenario_from_trainer_checkpoint",
        lambda checkpoint, **kwargs: seen.append(checkpoint) or scenario,
    )
    _validate_remote_resume(config, "/worker only/saved ; checkpoint.ckpt")
    assert seen == ["/worker only/saved ; checkpoint.ckpt"]


@pytest.mark.parametrize(
    "field", ["pipeline", "training", "interaction", "policy", "policy_evaluation"]
)
def test_changed_worker_resume_semantics_fail_before_allocation(monkeypatch, tmp_path, field):
    scenario = ScenarioSpec(name="frozen-resume")
    saved = scenario.model_copy(update={field: object()})
    config = tmp_path / "request.yaml"
    ResolvedConfig.from_scenario(scenario).save(config)
    monkeypatch.setattr(
        "nexuml.training.lightning.load_scenario_from_trainer_checkpoint",
        lambda *_args, **_kwargs: saved,
    )
    monkeypatch.setattr(
        "nexuml.training.lightning.NexuSession",
        lambda *_args, **_kwargs: pytest.fail("constructed learner before resume admission"),
    )
    with pytest.raises(ValueError, match=f"unchanged checkpoint {field}"):
        _validate_remote_resume(config, "/worker/partial.ckpt")


def test_worker_rl_resume_ignores_viewer_port_but_checks_task_and_algorithm(tmp_path):
    scenario = isaac_cartpole_learning_ppo()
    environment = scenario.interaction.environment.model_copy(
        update={"viewer": ViserSpec(port=8080)}
    )
    scenario.interaction.environment = environment
    checkpoint = tmp_path / "partial.ckpt"
    torch.save(
        {
            "hyper_parameters": {"scenario": lower_model(scenario)},
            "rl_interaction_contract": lower_model(environment.describe()),
            "rl_task_identity": environment.checkpoint_identity(),
        },
        checkpoint,
    )
    config = tmp_path / "request.yaml"
    scenario.interaction.environment = environment.model_copy(
        update={"viewer": ViserSpec(port=8081)}
    )
    ResolvedConfig.from_scenario(scenario).save(config)
    _validate_remote_resume(config, str(checkpoint))

    original = scenario.training.algorithm
    scenario.training.algorithm = original.model_copy(update={"actor_lr": 0.0001})
    ResolvedConfig.from_scenario(scenario).save(config)
    with pytest.raises(ValueError, match="unchanged task configuration"):
        _validate_remote_resume(config, str(checkpoint))
    scenario.training.algorithm = original

    scenario.interaction.environment = environment.model_copy(update={"physics": "isaacsim_physx"})
    ResolvedConfig.from_scenario(scenario).save(config)
    with pytest.raises(ValueError, match="unchanged task configuration"):
        _validate_remote_resume(config, str(checkpoint))


def test_worker_rl_resume_rejects_task_source_change(tmp_path, monkeypatch):
    from importlib import import_module

    monkeypatch.syspath_prepend(str(tmp_path))
    source = tmp_path / "resume_task_source.py"
    source.write_text("def configure(cfg: object) -> None:\n    cfg.episode_length_s = 2.0\n")
    task = import_module("resume_task_source")
    scenario = isaac_cartpole_learning_ppo()
    environment = scenario.interaction.environment.model_copy(
        update={"task_config": isaac_task_config(task.configure)}
    )
    scenario.interaction.environment = environment
    checkpoint = tmp_path / "partial.ckpt"
    torch.save(
        {
            "hyper_parameters": {"scenario": lower_model(scenario)},
            "rl_task_identity": environment.checkpoint_identity(),
        },
        checkpoint,
    )
    config = tmp_path / "request.yaml"
    ResolvedConfig.from_scenario(scenario).save(config)
    _validate_remote_resume(config, str(checkpoint))
    source.write_text("def configure(cfg: object) -> None:\n    cfg.episode_length_s = 3.0\n")
    with pytest.raises(ValueError, match="unchanged task configuration"):
        _validate_remote_resume(config, str(checkpoint))
