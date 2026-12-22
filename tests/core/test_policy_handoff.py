"""Verify package defaults resolve only installed evaluation scenarios."""

import pytest

from nexuml.cli.policy_handoff import resolve_handoff
from nexuml.core.scenario_registry import get_scenario_registry
from nexuml_library.scenarios.reinforcement.gymnasium import cartpole_ppo


def test_policy_handoff_selects_declared_parameters(monkeypatch, tmp_path):
    def installed(*, task: str):
        return cartpole_ppo().model_copy(update={"name": task})

    registry = get_scenario_registry()
    monkeypatch.setattr(registry, "_loaded", True)
    monkeypatch.setitem(registry._registry, "test-evaluation-scenario", installed)
    recipe = tmp_path / "recipe.py"
    recipe.write_text("raise AssertionError('package file must not run')")
    metadata = {
        "policy_handoff": {
            "evaluation_file": str(recipe),
            "evaluation_scenario": "test-evaluation-scenario",
            "parameters": {"task": "first"},
            "tasks": ["first", "second"],
        }
    }
    scenario, _ = resolve_handoff(metadata, ["task=second"])
    assert scenario is not None
    assert scenario.name == "second" and scenario.scenario_parameters == {"task": "second"}
    with pytest.raises(ValueError, match="Unknown policy task"):
        resolve_handoff(metadata, ["task=other"])
    metadata["policy_handoff"]["evaluation_scenario"] = "missing"
    with pytest.raises(ValueError, match="--scenario-file"):
        resolve_handoff(metadata)
