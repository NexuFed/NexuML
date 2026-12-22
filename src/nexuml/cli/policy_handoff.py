"""Use installed scenario registrations for policy CLI defaults."""

from pathlib import Path

from nexuml.core.scenario_loader import _bind_parameters
from nexuml.core.scenario_registry import get_scenario_registry
from nexuml.core.types import PolicyHandoffSpec, ScenarioSpec


def resolve_handoff(
    metadata: dict, parameters: list[str] | None = None
) -> tuple[ScenarioSpec | None, PolicyHandoffSpec | None]:
    """Resolve a declared default without loading a file from the package.

    Returns:
        The installed scenario and its declaration, when available.

    Raises:
        ValueError: If a requested scenario or task cannot be selected.
    """
    data = metadata.get("policy_handoff")
    if data is None and not parameters:
        return None, None
    if data is None:
        raise ValueError(
            "This package has no scenario default; supply --scenario-file with --param."
        )
    handoff = PolicyHandoffSpec.model_validate(data)
    explicit = f"pass --scenario-file {handoff.evaluation_file!r} with the matching parameters"
    if handoff.evaluation_scenario is None:
        if parameters:
            raise ValueError(f"No installed scenario default; {explicit}.")
        return None, handoff
    try:
        factory = get_scenario_registry().get(handoff.evaluation_scenario)
    except KeyError:
        raise ValueError(
            f"Scenario {handoff.evaluation_scenario!r} is unavailable; {explicit}."
        ) from None
    overrides = {}
    for parameter in parameters or ():
        key, separator, value = parameter.partition("=")
        if not key or not separator or key in overrides:
            raise ValueError(f"Expected a unique NAME=VALUE parameter: {parameter!r}")
        overrides[key] = value
    merged = {**handoff.parameters, **overrides}
    if handoff.tasks and merged.get("task") not in handoff.tasks:
        raise ValueError(f"Unknown policy task {merged.get('task')!r}; choose from {handoff.tasks}")
    values, recorded = _bind_parameters(factory, [f"{k}={v}" for k, v in merged.items()])
    scenario = factory(**values)
    if scenario.interaction is None or scenario.policy_evaluation is None:
        raise ValueError(f"Installed scenario has no policy evaluation; {explicit}.")
    scenario.scenario_parameters = recorded
    return scenario, handoff


def package_run_root(path: Path) -> Path | None:
    """Use a neighboring named run without trusting a packaged filesystem path.

    Returns:
        The neighboring named run directory, or no directory if it is absent.
    """
    directory = (path if path.is_dir() else path.parent).resolve()
    root = directory.parent
    return root if (root / ".experiments").is_dir() else None
