"""Capture fit-device metadata using fake hook owners; never construct a model."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nexuml.core.types import PolicyEvaluationSpec, ReinforcementLearningSpec
from nexuml.training.lightning import NexuLightningModule
from nexuml.training.reinforcement import NexuRLLightningModule
from nexuml_library.reinforcement.algorithms.ppo import PPO


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("kind", ["supervised", "reinforcement"])
def test_fit_hook_captures_device_before_teardown_without_changing_state(kind, device, monkeypatch):
    owner = Mock(device=device, fit_device=None)
    validate = Mock()
    if kind == "supervised":
        NexuLightningModule.on_fit_start(owner)
    else:
        from nexuml.tracking import logger

        monkeypatch.setattr(logger, "preflight_evaluation_media", Mock())
        owner.scenario.interaction.environment.validate_training = validate
        owner.training_spec = ReinforcementLearningSpec(algorithm=PPO())
        owner.evaluation_spec = PolicyEvaluationSpec(episodes=0)
        owner._resume_world_size = None
        owner._rank_guard.return_value = nullcontext()
        owner._fit_training.return_value = owner.training_spec
        owner.trainer = SimpleNamespace(loggers=[], world_size=1, is_global_zero=True)
        NexuRLLightningModule.on_fit_start(owner)
    owner.device = "cpu"  # Simulated Lightning teardown, not the recorded fit placement.
    assert owner.fit_device == device
    if kind == "supervised":
        owner.pipeline.call_layer_hook.assert_called_once_with("on_fit_start")
    else:
        assert validate.call_args.kwargs["device"] == device
