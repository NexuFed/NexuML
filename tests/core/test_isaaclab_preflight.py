"""Training entry points reject unsupported Isaac settings before native allocation."""

import builtins

import pytest
import torch
import lightning as L

from nexuml.core.components import EnvironmentDefinition
from nexuml.core.types import RLEvaluationSchedule, RLEvaluationSpec, ReinforcementLearningSpec
from nexuml.execution.definitions import RayClusterExecution
from nexuml.execution.semantics import ExecutionError, preflight_rl_training
from nexuml.reinforcement.collector import build_collector
from nexuml.training.lightning import NexuSession
from nexuml.training.reinforcement import NexuRLLightningModule
from nexuml_library.environments.gymnasium import GymnasiumEnvironment
from nexuml_library.environments.isaaclab import IsaacLabEnvironment
from nexuml_library.environments.isaaclab_config import ViserSpec
from nexuml_library.reinforcement.algorithms.ppo import PPO
from nexuml_library.scenarios.reinforcement.gymnasium import cartpole_ppo
from nexuml_library.scenarios.reinforcement.isaaclab import (
    isaac_cartpole_ppo,
    isaac_franka_reach_ppo,
)


def forbidden(*args, **kwargs):
    raise AssertionError("preflight must precede runtime or learner allocation")


@pytest.fixture(autouse=True)
def no_native_runtime(monkeypatch):
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        root = name.split(".")[0]
        if root.startswith(("isaaclab", "isaacsim")) or root in {"omni", "pxr"}:
            raise AssertionError(f"preflight must not import {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(IsaacLabEnvironment, "build", forbidden)
    monkeypatch.setattr(torch.cuda, "init", forbidden)
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)


@pytest.mark.parametrize("entry", ["module", "session", "collector"])
@pytest.mark.parametrize(
    "section,changes,match",
    [
        ("collector", {"backend": "process"}, "synchronous direct collector"),
        ("collector", {"backend": "ray"}, "synchronous direct collector"),
        ("collector", {"sync": False}, "synchronous direct collector"),
        ("collector", {"num_collectors": 2}, "num_collectors=1"),
        ("collector", {"env_device": "cpu"}, "CUDA device for collector.env_device"),
        ("collector", {"storing_device": "cpu"}, "CUDA device for collector.storing_device"),
        ("collector", {"policy_device": "cuda:1"}, "explicit learner CUDA device index"),
        (None, {"devices": 0}, "positive count"),
        (None, {"strategy": "fsdp"}, "strategy='auto' or 'ddp'"),
        (None, {"frames_per_batch": 1_025}, "frames_per_batch must be divisible"),
    ],
)
def test_invalid_training_fails_before_allocation(
    entry, section, changes, match, tmp_path, monkeypatch
):
    scenario = isaac_cartpole_ppo()
    training = scenario.training
    if section is None:
        scenario.training = training.model_copy(update=changes)
    else:
        setattr(training, section, getattr(training, section).model_copy(update=changes))
    monkeypatch.setattr(PPO, "build", forbidden)
    if entry == "module":
        monkeypatch.setattr("nexuml.training.reinforcement.compile", forbidden)
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "torchrl.collectors":
            raise AssertionError("preflight must precede TorchRL collector imports")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(ValueError, match=match):
        if entry == "module":
            NexuRLLightningModule(scenario)
        elif entry == "session":
            session = NexuSession(scenario, log_dir=tmp_path, enable_loggers=False)
            session.build_runtime()
        else:
            build_collector(scenario.interaction.environment, scenario.training, None, "cuda:0")


@pytest.fixture
def ray_newton_scenario():
    scenario = isaac_cartpole_ppo(total_frames=2048, frames_per_batch=1024)
    scenario.interaction.environment = scenario.interaction.environment.model_copy(
        update={"physics": "newton_mjwarp", "viewer": ViserSpec(train_rank=1)}
    )
    scenario.training.collector = scenario.training.collector.model_copy(
        update={
            "backend": "process",
            "env_device": "cuda",
            "storing_device": "cuda",
        }
    )
    return scenario


def test_ray_train_viser_accepts_synchronous_newton_process_without_allocation(ray_newton_scenario):
    execution = RayClusterExecution(workers=2, resources_per_worker={"CPU": 1, "GPU": 1})
    assert execution.preflight(ray_newton_scenario) == {}


@pytest.mark.parametrize(
    "changes",
    [
        {"backend": "ray"},
        {"num_collectors": 2},
        {"sync": False},
        {"policy_sync_interval_batches": 2},
    ],
)
def test_ray_train_viser_rejects_unsupported_collectors_before_allocation(
    ray_newton_scenario, changes
):
    ray_newton_scenario.training.collector = ray_newton_scenario.training.collector.model_copy(
        update=changes
    )
    execution = RayClusterExecution(workers=2, resources_per_worker={"CPU": 1, "GPU": 1})
    with pytest.raises(ValueError, match="one synchronous rank-local collector"):
        execution.preflight(ray_newton_scenario)


@pytest.mark.parametrize(
    "physics,backend,viewer,match",
    [
        ("newton_mjwarp", "direct", ViserSpec(train_rank=1), "Viser requires.*process collector"),
        ("isaacsim_physx", "process", ViserSpec(train_rank=1), "explicit Kit-less"),
        ("newton_vbd", "process", ViserSpec(train_rank=1), "single-agent Newton/MJWarp"),
    ],
)
def test_ray_train_rejects_unqualified_isaac_topology_before_allocation(
    ray_newton_scenario, physics, backend, viewer, match
):
    scenario = ray_newton_scenario
    scenario.interaction.environment = scenario.interaction.environment.model_copy(
        update={"physics": physics, "viewer": viewer}
    )
    scenario.training.collector.backend = backend
    execution = RayClusterExecution(workers=2, resources_per_worker={"CPU": 1, "GPU": 1})
    with pytest.raises(ValueError, match=match):
        execution.preflight(scenario)


def test_ray_train_allows_headless_newton_direct_collector(ray_newton_scenario):
    scenario = ray_newton_scenario
    scenario.interaction.environment = scenario.interaction.environment.model_copy(
        update={"viewer": None}
    )
    scenario.training.collector.backend = "direct"
    execution = RayClusterExecution(workers=2, resources_per_worker={"CPU": 1, "GPU": 1})
    assert execution.preflight(scenario) == {}


def test_ray_train_allows_play_only_viewer_with_direct_collector(ray_newton_scenario):
    scenario = ray_newton_scenario
    scenario.interaction.environment = scenario.interaction.environment.model_copy(
        update={"viewer": ViserSpec(purposes=("play",))}
    )
    scenario.training.collector.backend = "direct"
    execution = RayClusterExecution(workers=2, resources_per_worker={"CPU": 1, "GPU": 1})
    assert execution.preflight(scenario) == {}


@pytest.mark.parametrize("rank", [None, 2])
def test_ray_train_rejects_missing_or_out_of_range_viser_rank(ray_newton_scenario, rank):
    scenario = ray_newton_scenario
    scenario.interaction.environment = scenario.interaction.environment.model_copy(
        update={"viewer": ViserSpec(train_rank=rank)}
    )
    execution = RayClusterExecution(workers=2, resources_per_worker={"CPU": 1, "GPU": 1})
    with pytest.raises(ExecutionError, match="explicit in-range train_rank"):
        execution.preflight(scenario)


@pytest.mark.requires_optional("torchrl")
@pytest.mark.parametrize("factory", [isaac_cartpole_ppo, isaac_franka_reach_ppo])
def test_valid_defaults_construct_cpu_module_but_reject_cpu_fit(factory, monkeypatch):
    module = NexuRLLightningModule(factory())
    assert module.device == torch.device("cpu")
    assert all(parameter.device.type == "cpu" for parameter in module.parameters())
    assert module._collector is None
    monkeypatch.setattr("nexuml.tracking.logger.preflight_evaluation_media", forbidden)
    monkeypatch.setattr(module, "evaluate_current_policy", forbidden)
    module.trainer = L.Trainer(accelerator="cpu", devices=1)
    with pytest.raises(ValueError, match="CUDA device for learner device"):
        module.on_fit_start()


@pytest.mark.requires_optional("torchrl")
def test_cpu_session_fit_rejects_resolved_device_before_media(tmp_path, monkeypatch):
    session = NexuSession(
        isaac_cartpole_ppo(),
        accelerator="cpu",
        devices=1,
        log_dir=tmp_path,
        enable_loggers=False,
        enable_progress_bar=False,
    )
    monkeypatch.setattr("nexuml.tracking.logger.preflight_evaluation_media", forbidden)
    with pytest.raises(ValueError, match="CUDA device for learner device"):
        session.fit()
    assert session.lightning_module._collector is None


def test_explicit_learner_device_is_distinct_from_device_count():
    from nexuml.core.config import ResolvedConfig

    scenario = isaac_cartpole_ppo()
    training = scenario.training
    training.devices = "1,"
    training.collector.env_device = "cuda:1"
    training.collector.policy_device = "cuda:1"
    training.collector.storing_device = "cuda:1"
    restored = ResolvedConfig.from_yaml(
        ResolvedConfig.from_scenario(scenario).to_yaml()
    ).to_scenario()
    assert isinstance(restored.training, ReinforcementLearningSpec)
    assert restored.training.devices == "1,"
    assert restored.interaction is not None
    restored.interaction.environment.validate_training(restored.training, device="cuda:1")
    with pytest.raises(ValueError, match="selected CUDA device index"):
        restored.interaction.environment.validate_training(restored.training, device="cuda:0")
    restored.training.collector.env_device = "cuda:0"
    restored.training.collector.storing_device = "cuda:0"
    restored.interaction.environment.validate_training(restored.training, device="cuda:1")
    with pytest.raises(ValueError, match="gpu or cuda accelerator"):
        ReinforcementLearningSpec.validate_learner_devices("1,", "cpu")
    with pytest.raises(ValueError, match="positive count"):
        ReinforcementLearningSpec.validate_learner_devices("0,1", "gpu")


def test_rollout_device_is_checked_before_build(tmp_path, monkeypatch):
    scenario = cartpole_ppo()
    training = scenario.training
    training.collector.storing_device = "cuda:4"
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(GymnasiumEnvironment, "build", forbidden)
    assert scenario.interaction is not None
    with pytest.raises(
        ValueError, match="collector.storing_device CUDA device 'cuda:4' is unavailable"
    ):
        build_collector(scenario.interaction.environment, training, None, "cpu")


@pytest.mark.parametrize("backend,num_collectors", [("direct", 1), ("process", 2), ("ray", 2)])
def test_generic_batch_geometry_does_not_depend_on_the_provider(backend, num_collectors):
    from nexuml.core.types import CollectorSpec

    class PortableEnvironment(EnvironmentDefinition):
        describe = build = forbidden

    definition = PortableEnvironment()
    training = ReinforcementLearningSpec(
        algorithm=PPO(),
        collector=CollectorSpec(
            backend=backend, num_collectors=num_collectors, num_envs_per_collector=2
        ),
        frames_per_batch=8,
    )
    preflight_rl_training(definition, training)
    training.frames_per_batch = 0
    with pytest.raises(ValueError, match="frames_per_batch and total_frames must be positive"):
        build_collector(definition, training, None, "cpu")
    with pytest.raises(ValueError, match="does not support simulated playback"):
        definition.validate_playback("headless")
    with pytest.raises(ValueError, match="does not support interactive local fit"):
        definition.validate_local_fit()


@pytest.mark.requires_optional("torchrl")
def test_fit_start_revalidates_mutated_training(monkeypatch):
    module = NexuRLLightningModule(isaac_cartpole_ppo())
    module.training_spec.collector.sync = False
    module.trainer = L.Trainer(accelerator="cpu", devices=1)
    monkeypatch.setattr("nexuml.tracking.logger.preflight_evaluation_media", forbidden)
    with pytest.raises(ValueError, match="synchronous direct collector"):
        module.on_fit_start()
    assert module._collector is None


@pytest.mark.requires_optional("torchrl")
@pytest.mark.parametrize(
    "field,value,match",
    [
        ("frames_per_batch", 1_025, "frames_per_batch must be divisible"),
    ],
)
def test_collector_revalidates_postconstructor_mutations(field, value, match, monkeypatch):
    module = NexuRLLightningModule(isaac_cartpole_ppo())
    setattr(module.training_spec, field, value)
    assert module.scenario.interaction is not None
    monkeypatch.setattr("nexuml.reinforcement.collector.EnvironmentFactory.__call__", forbidden)
    with pytest.raises(ValueError, match=match):
        build_collector(
            module.scenario.interaction.environment,
            module.training_spec,
            module.algorithm.rollout_policy,
            torch.device("cuda:0"),
        )
    assert module._collector is None


@pytest.mark.requires_optional("torchrl")
@pytest.mark.requires_optional("gymnasium")
def test_gymnasium_keeps_optional_noop_validation_and_evaluation_defaults(tmp_path):
    assert GymnasiumEnvironment.validate_training is EnvironmentDefinition.validate_training
    session = NexuSession(
        cartpole_ppo(total_frames=32, frames_per_batch=16),
        accelerator="cpu",
        devices=1,
        log_dir=tmp_path,
        enable_loggers=False,
        enable_progress_bar=False,
    )
    module = session.lightning_module
    assert isinstance(module, NexuRLLightningModule)
    assert isinstance(module.training_spec, ReinforcementLearningSpec)
    module.trainer = session.trainer
    module.on_fit_start()
    assert module.training_spec.evaluation == RLEvaluationSchedule()
    assert module.evaluation_spec == RLEvaluationSpec()
    assert module._collector is None
