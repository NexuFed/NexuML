"""Finite-frame CPU integration, portability, synchronization and cleanup."""

import copy
import json
import multiprocessing
import os
import signal
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from pydantic import ValidationError
from torch import nn
from tensordict import TensorDict

from nexuml.core.components import EnvironmentBuildContext
from nexuml.core.config import ResolvedConfig
from nexuml.core.export import (
    export_package,
    load_package,
    load_inference_package,
    load_package_for_training,
)
from nexuml.core.types import (
    CollectorSpec,
    LayerSpec,
    PipelineSpec,
    PolicySpec,
    RLEvaluationSpec,
    ReinforcementLearningSpec,
    ScenarioSpec,
    TensorFieldContract,
)
from nexuml.reinforcement.collector import (
    EnvironmentFactory,
    RolloutDataset,
    build_collector,
    synchronize_policy,
)
from nexuml.training.lightning import NexuSession, create_runtime_artifacts
from nexuml.training.reinforcement import NexuRLLightningModule
from nexuml.training.reinforcement import evaluate_policy
from nexuml_library.action_adapters.adapters import CategoricalActionAdapter
from nexuml_library.environments.gymnasium import GymnasiumEnvironment
from nexuml_library.reinforcement.algorithms.ppo import PPO
from nexuml_library.reinforcement.policies import PolicyHead, continuous_policy_mlp
from nexuml_library.scenarios.reinforcement.gymnasium import cartpole_ppo, pendulum_ppo


def smoke_scenario(factory):
    scenario = factory(total_frames=32, frames_per_batch=16)
    assert isinstance(scenario.training, ReinforcementLearningSpec)
    scenario.training.algorithm = PPO(update_epochs=1, minibatch_size=8)
    scenario.policy_evaluation = RLEvaluationSpec(episodes=2, max_steps_per_episode=10, seed=3)
    return scenario


@pytest.mark.requires_optional("torchrl")
@pytest.mark.requires_optional("gymnasium")
def test_ppo_actor_parameters_log_prob_and_gradients_match_compiled_rgb_policy(tmp_path):
    scenario = smoke_scenario(pendulum_ppo)
    environment = scenario.interaction.environment
    contract = environment.describe()
    state = contract.observations["observation"]
    contract = contract.model_copy(
        update={
            "observations": {
                **contract.observations,
                "rgb": TensorFieldContract(shape=(3, 32, 32), dtype="float32", modality="image"),
            },
            "critic_observations": {"privileged": state},
        }
    )
    scenario.interaction.environment = environment.model_copy(update={"contract": contract})
    scenario.pipeline = continuous_policy_mlp(tuple(contract.observations), hidden_dims=(8,))
    module = NexuRLLightningModule(scenario).eval()
    policy = module.policy
    actor = module.algorithm.rollout_policy
    adapter = cast(Any, policy.action_adapter)
    assert module.algorithm.critic.in_keys == ["privileged"]
    observation = TensorDict(
        {
            "observation": torch.randn(4, *state.shape),
            "rgb": torch.rand(4, 3, 32, 32),
            "privileged": torch.randn(4, *state.shape),
        },
        batch_size=[4],
    )
    untouched = observation.clone()

    def inplace_image_preprocess(_pipeline, args):
        args[0]["rgb"].mul_(0.5)

    preprocess = policy.pipeline.register_forward_pre_hook(inplace_image_preprocess)
    parameters = policy.forward_parameters(observation)
    rollout = actor(observation.clone())
    for key in adapter.parameter_keys.values():
        torch.testing.assert_close(rollout[key], parameters[key], rtol=0, atol=0)
    action = rollout["action"].detach()
    log_prob = adapter.distribution_class(
        **{name: parameters[key] for name, key in adapter.parameter_keys.items()},
        **adapter.distribution_kwargs,
    ).log_prob(action)
    torch.testing.assert_close(rollout["action_log_prob"], log_prob)
    weights = tuple(policy.pipeline.parameters())
    assert list(actor.parameters()) == list(weights)
    actual = actor.get_dist(observation.clone()).log_prob(action)
    for actual_grad, expected_grad in zip(
        torch.autograd.grad(actual.sum(), weights),
        torch.autograd.grad(log_prob.sum(), weights),
        strict=True,
    ):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
    torch.testing.assert_close(observation, untouched, rtol=0, atol=0)

    # Export an ordinary graph; the in-place hook above only probes input ownership.
    preprocess.remove()
    package = export_package(policy, tmp_path / "policy")
    actor_input = observation.select(*contract.observations)
    expected_action = policy(actor_input)["action"].detach()
    inputs = tmp_path / "actor-input.pt"
    torch.save((actor_input.to_dict(), expected_action), inputs)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys, torch
from tensordict import TensorDict
from nexuml.core.export import load_inference_package
policy, _, _ = load_inference_package(sys.argv[1])
observation, expected = torch.load(sys.argv[2], weights_only=True)
torch.set_float32_matmul_precision(sys.argv[3])
torch.testing.assert_close(policy(TensorDict(observation, [4]))['action'], expected, rtol=0, atol=0)
""",
            str(package),
            str(inputs),
            torch.get_float32_matmul_precision(),
        ],
        check=True,
    )


@pytest.mark.requires_optional("gymnasium")
@pytest.mark.requires_optional("torchrl")
def test_ppo_rejects_batch_aware_temporal_graph_before_collecting(monkeypatch):
    scenario = smoke_scenario(cartpole_ppo)
    scenario.policy.batch_mode = "preserve"

    def unexpected_build(*args, **kwargs):
        pytest.fail("launched an environment for an unsupported learner layout")

    monkeypatch.setattr(GymnasiumEnvironment, "build", unexpected_build)
    with pytest.raises(ValueError, match="PPO requires independent transitions"):
        NexuRLLightningModule(scenario)


@pytest.mark.requires_optional("gymnasium")
@pytest.mark.requires_optional("torchrl")
def test_online_distillation_uses_visited_states_and_keeps_teacher_frozen(tmp_path, monkeypatch):
    from lightning.pytorch.callbacks import Callback

    from nexuml_library.environments.gymnasium import _GymnasiumRuntime
    from nexuml_library.reinforcement.algorithms.distillation import (
        OnlineDistillation,
        _DistillationRuntime,
    )

    options: dict[str, Any] = dict(
        accelerator="cpu",
        log_dir=tmp_path / "logs",
        enable_loggers=False,
        enable_progress_bar=False,
    )
    teacher_scenario = smoke_scenario(pendulum_ppo)
    teacher = NexuSession.from_scenario(teacher_scenario, **options).fit()
    teacher_path = tmp_path / "teacher"
    assert teacher.runtime.policy is not None
    export_package(teacher.runtime.policy, teacher_path)

    student_scenario = smoke_scenario(pendulum_ppo)
    student_scenario.training.algorithm = OnlineDistillation(
        teacher_package=str(teacher_path),
        teacher_inputs={"observation": "privileged"},
    )
    definition = student_scenario.interaction.environment
    contract = definition.describe()
    student_scenario.interaction.environment = definition.model_copy(
        update={
            "contract": contract.model_copy(
                update={"critic_observations": {"privileged": contract.observations["observation"]}}
            )
        }
    )
    observe = _GymnasiumRuntime._observation

    def observe_with_privilege(runtime, env, value):
        state = observe(runtime, env, value)
        if runtime.context.purpose == "train":
            state["privileged"] = state["observation"].clone()
        return state

    monkeypatch.setattr(_GymnasiumRuntime, "_observation", observe_with_privilege)
    checkpoint = tmp_path / "partial-distillation.ckpt"
    visits = []

    class SaveAfterFirstBatch(Callback):
        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            visits.append(batch["privileged"].clone())

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            trainer.save_checkpoint(checkpoint)
            raise RuntimeError("interrupt after one update")

    student = NexuSession.from_scenario(student_scenario, **options)
    algorithm = cast(_DistillationRuntime, student.lightning_module.algorithm)
    assert algorithm.rollout_policy.in_keys == ["observation"]
    frozen = {key: value.clone() for key, value in algorithm.teacher.state_dict().items()}
    assert student.runtime.policy is not None
    before = (
        torch.nn.utils.parameters_to_vector(student.runtime.policy.parameters()).detach().clone()
    )
    getattr(student.trainer, "callbacks").append(SaveAfterFirstBatch())
    with pytest.raises(RuntimeError, match="interrupt after one update"):
        student.fit()
    assert len(visits) == 1 and visits[0].shape == (16, 3)

    resumed = NexuSession.from_trainer_checkpoint(checkpoint, **options).fit()
    assert int(cast(torch.Tensor, resumed.lightning_module.frames)) == 32
    assert resumed.trainer.global_step == 2
    policy = resumed.runtime.policy
    assert policy is not None
    assert not torch.equal(before, torch.nn.utils.parameters_to_vector(policy.parameters()))
    resumed_algorithm = cast(_DistillationRuntime, resumed.lightning_module.algorithm)
    for key, value in resumed_algorithm.teacher.state_dict().items():
        torch.testing.assert_close(value, frozen[key], rtol=0, atol=0)
    assert all(not parameter.requires_grad for parameter in algorithm.teacher.parameters())

    student_path = tmp_path / "student"
    export_package(policy, student_path)
    teacher_path.rename(tmp_path / "teacher-unavailable")
    restored, _, _ = load_inference_package(student_path)
    observation = TensorDict({"observation": visits[0]}, [16])
    with torch.inference_mode():
        torch.testing.assert_close(restored(observation)["action"], policy(observation)["action"])


def test_rl_configuration_requires_interaction_and_nested_components_round_trip():
    with pytest.raises(ValidationError, match="interaction and policy"):
        ScenarioSpec(name="invalid", training=ReinforcementLearningSpec(algorithm=PPO()))
    with pytest.raises(ValidationError):
        CollectorSpec(policy_sync_interval_batches=0)
    with pytest.raises(ValidationError):
        ReinforcementLearningSpec(algorithm=PPO(), total_frames=0)
    scenario = smoke_scenario(cartpole_ppo)
    assert isinstance(scenario.training, ReinforcementLearningSpec)
    scenario.training.algorithm = PPO(
        critic=PipelineSpec(
            stages={
                "value": [
                    LayerSpec(
                        component=PolicyHead(),
                        keys_in=["observation"],
                        keys_out=["state_value"],
                    )
                ]
            }
        )
    )
    text = ResolvedConfig.from_scenario(scenario).to_yaml()
    restored = ResolvedConfig.from_yaml(text).to_scenario()
    assert isinstance(restored.training, ReinforcementLearningSpec)
    assert isinstance(restored.training.algorithm, PPO)
    assert restored.training.algorithm.critic is not None
    assert isinstance(restored.training.algorithm.critic.stages["value"][0].component, PolicyHead)
    assert isinstance(restored.policy, PolicySpec)
    assert isinstance(restored.policy.action_adapter, CategoricalActionAdapter)
    assert "mode: reinforcement" in text


@pytest.mark.requires_optional("gymnasium")
@pytest.mark.requires_optional("torchrl")
@pytest.mark.parametrize("build", [NexuRLLightningModule, create_runtime_artifacts])
def test_policy_build_probes_once_and_worker_checks_native_bounds(build, tmp_path, monkeypatch):
    from gymnasium import spaces
    import numpy as np

    opened, closed = [], []
    make = GymnasiumEnvironment._make

    def tracked_make(self):
        env = make(self)
        if opened:
            env.action_space = spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
        original_close = env.close

        def close():
            closed.append(env)
            original_close()

        env.close = close
        opened.append(env)
        return env

    monkeypatch.setattr(GymnasiumEnvironment, "_make", tracked_make)
    scenario = pendulum_ppo(total_frames=32, frames_per_batch=16)
    policy = build(scenario).policy
    assert policy.contract is policy.pipeline.interaction_contract
    assert opened == closed and len(opened) == 1
    package = export_package(policy, tmp_path / "policy")
    _, _, metadata = load_inference_package(package)
    assert metadata["interaction_contract"] == policy.contract.model_dump(mode="json")
    assert len(opened) == 1

    worker = EnvironmentFactory(
        scenario.interaction.environment,
        EnvironmentBuildContext(purpose="train"),
        contract=policy.contract,
    )
    with pytest.raises(ValueError, match="action.*field 'action'.*incompatible"):
        worker()
    assert opened == closed and len(opened) == 2


@pytest.mark.requires_optional("gymnasium")
@pytest.mark.requires_optional("torchrl")
@pytest.mark.parametrize("filename", ["state_dict.pt", "action_adapter_state.pt"])
def test_policy_reload_rejects_modified_weights(tmp_path, filename):
    scenario = pendulum_ppo(total_frames=32, frames_per_batch=16)
    policy = NexuRLLightningModule(scenario).policy
    package = export_package(policy, tmp_path / "policy")
    if filename == "state_dict.pt":
        (package / "pipeline.package").unlink()  # Read the raw actor instead of the archive.
    torch.save({"changed": torch.tensor(1.0)}, package / filename)
    with pytest.raises(ValueError, match=f"integrity check failed for {filename}"):
        load_package(package)


@pytest.mark.requires_optional("gymnasium")
@pytest.mark.requires_optional("torchrl")
def test_resume_rejects_another_learner_world_size_before_collection():
    module = NexuRLLightningModule(pendulum_ppo(total_frames=32, frames_per_batch=16))
    module.on_load_checkpoint({"hyper_parameters": dict(module.hparams), "rl_world_size": 2})
    setattr(module, "trainer", SimpleNamespace(world_size=1))
    with pytest.raises(ValueError, match="saved learner world size"):
        module.on_fit_start()
    assert module._collector is None


def test_copied_policy_synchronization_changes_rollout_weights():
    learner = nn.Linear(2, 1)

    class FakeCollector:
        def __init__(self):
            self.policy = copy.deepcopy(learner)

        def update_policy_weights_(self, weights):
            weights.to_module(self.policy)

    collector = FakeCollector()
    old_weight = collector.policy.weight.detach().clone()
    with torch.no_grad():
        learner.weight.add_(1)
    assert torch.equal(collector.policy.weight, old_weight)
    synchronize_policy(collector, learner)
    assert torch.equal(collector.policy.weight, learner.weight)
    assert not torch.equal(collector.policy.weight, old_weight)


@pytest.mark.requires_optional("torchrl")
def test_ray_collector_transform_option_reaches_workers_without_ray(monkeypatch):
    synchronized = []

    class RayCollector:
        def __init__(self, factories, **kwargs):
            assert all(isinstance(factory, EnvironmentFactory) for factory in factories)
            assert "auto_register_policy_transforms" not in kwargs
            assert kwargs["collector_kwargs"]["auto_register_policy_transforms"] is False

        def update_policy_weights_(self, weights):
            synchronized.append(weights)

    module = ModuleType("nexuml.reinforcement.ray_collector")
    setattr(module, "_GracefulRayCollector", RayCollector)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    training = ReinforcementLearningSpec(
        algorithm=PPO(),
        collector=CollectorSpec(backend="ray", num_collectors=2),
        total_frames=32,
        frames_per_batch=16,
    )
    collector = build_collector(GymnasiumEnvironment(), training, nn.Linear(4, 2), "cpu")
    assert isinstance(collector, RayCollector) and len(synchronized) == 1


@pytest.mark.requires_optional("torchrl")
@pytest.mark.requires_optional("gymnasium")
@pytest.mark.parametrize("factory", [pendulum_ppo, cartpole_ppo])
@pytest.mark.filterwarnings("error:The env passed to .*missing transforms required:FutureWarning")
def test_cpu_fit_evaluate_checkpoint_and_worker_local_materialization(
    factory, tmp_path, monkeypatch
):
    builds = []
    original = GymnasiumEnvironment.build

    def traced_build(self, context):
        runtime = original(self, context)
        builds.append((context, runtime))
        return runtime

    monkeypatch.setattr(GymnasiumEnvironment, "build", traced_build)
    session = NexuSession(
        smoke_scenario(factory),
        log_dir=tmp_path,
        enable_loggers=False,
        enable_progress_bar=False,
    )
    runtime = session.runtime
    assert runtime.data_module is None
    assert isinstance(runtime.lightning_module, NexuRLLightningModule)
    assert runtime.lightning_module._collector is None and not builds
    before = {key: value.clone() for key, value in session.pipeline.state_dict().items()}
    result = session.run()
    assert isinstance(result.lightning_module, NexuRLLightningModule)
    assert result.policy is not None
    assert result.validation_results == [] and result.test_results == []
    assert int(result.lightning_module.frames) == 32
    assert int(result.lightning_module.algorithm.updates) >= 1
    assert result.trainer.optimizers and result.trainer.global_step > 0
    assert {
        "train/rl/loss_objective",
        "train/rl/loss_critic",
        "train/rl/loss_entropy",
        "train/rl/clip_fraction",
        "train/rl/reward",
        "train/rl/frames",
    } <= set(result.trainer.logged_metrics)
    assert any(
        not torch.equal(value, session.pipeline.state_dict()[key]) for key, value in before.items()
    )
    assert result.interaction_results["eval/rl/length_mean"] <= 10
    assert all(
        torch.isfinite(torch.as_tensor(value)) for value in result.interaction_results.values()
    )
    assert all(torch.isfinite(value) for value in result.trainer.logged_metrics.values())
    assert [context.purpose for context, _ in builds] == ["train", "eval"]
    assert all(not environment.envs for _, environment in builds)
    checkpoint = tmp_path / "resume.ckpt"
    result.trainer.save_checkpoint(checkpoint)
    restored = NexuSession.from_trainer_checkpoint(checkpoint, enable_loggers=False)
    assert isinstance(restored.lightning_module, NexuRLLightningModule)
    assert int(restored.lightning_module.frames) == 32
    assert restored.lightning_module._collector is None
    for key, value in result.lightning_module.algorithm.critic.state_dict().items():
        assert torch.equal(value, restored.lightning_module.algorithm.critic.state_dict()[key])
    payload = torch.load(checkpoint, weights_only=False)
    assert len(payload["optimizer_states"]) == 2
    assert any(key.startswith("algorithm.critic.") for key in payload["state_dict"])
    export_dir = export_package(result.policy, tmp_path / "policy", trainer=result.trainer)
    assert not (export_dir / "training_state.pt").exists()
    assert not (export_dir / "lightning.ckpt").exists()
    state = torch.load(export_dir / "state_dict.pt", weights_only=True)
    assert set(state) == set(result.pipeline.state_dict())
    metadata = json.loads((export_dir / "metadata.json").read_text())
    assert metadata["training_mode"] == "reinforcement"
    assert metadata["algorithm"]["type"] == "PPO"
    assert metadata["environment"]["type"] == "GymnasiumEnvironment"
    assert len(metadata["interaction_contract_hash"]) == 64
    assert metadata["training_state_available"] is False
    observation = TensorDict(
        {
            key: torch.zeros((2, *field.shape), dtype=getattr(torch, field.dtype))
            for key, field in result.policy.contract.observations.items()
        },
        batch_size=[2],
    )
    expected = result.policy(observation)["action"].detach()
    torch.save(observation.to_dict(), tmp_path / "observation.pt")
    torch.save(expected, tmp_path / "expected.pt")
    for loader in (load_package, load_inference_package):
        policy, _, _ = loader(export_dir)
        assert hasattr(policy, "action_adapter")
        assert torch.equal(policy(observation)["action"], expected)
    training_reload = load_package_for_training(export_dir)
    assert isinstance(training_reload.lightning_module, NexuRLLightningModule)
    assert training_reload.lightning_module._collector is None
    assert training_reload.report.matched
    with pytest.raises(ValueError, match="complete CompiledPolicy"):
        export_package(result.pipeline, tmp_path / "incomplete")
    code = """
import importlib.abc, sys, torch
from pathlib import Path
from tensordict import TensorDict
class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {
            "torchrl", "gymnasium", "rclpy", "mujoco", "carla",
            "PIL", "imageio", "imageio_ffmpeg", "moviepy"
        }:
            raise ImportError("optional runtime blocked: " + fullname)
sys.meta_path.insert(0, BlockOptional())
from nexuml.core.export import load_package, load_inference_package, infer
root = Path(sys.argv[1])
observation = TensorDict(torch.load(root / "observation.pt", weights_only=True), batch_size=[2])
expected = torch.load(root / "expected.pt", weights_only=True)
for loader in (load_package, load_inference_package):
    policy, config, metadata = loader(root / "policy")
    assert torch.equal(infer(policy, observation)["action"], expected)
    assert metadata["training_state_available"] is False
    assert not any(name.split(".")[0] in {"torchrl", "gymnasium", "rclpy"} for name in sys.modules)
"""
    root = Path(__file__).resolve().parents[2]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(root / "src"), str(root / "library/src"))),
    }
    completed = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)], env=env, capture_output=True, text=True
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.requires_optional("torchrl")
@pytest.mark.requires_optional("gymnasium")
@pytest.mark.parametrize("total_frames, frames_per_batch, num_envs", [(32, 16, 1), (9, 4, 3)])
def test_lightning_collects_only_after_the_previous_learner_update(
    tmp_path,
    monkeypatch,
    total_frames,
    frames_per_batch,
    num_envs,
):
    collected_after_batches = []
    sample_ids = []
    rollout_sizes = []
    spec = smoke_scenario(cartpole_ppo)
    assert isinstance(spec.training, ReinforcementLearningSpec)
    spec.training.total_frames = total_frames
    spec.training.frames_per_batch = frames_per_batch
    spec.training.collector = CollectorSpec(num_envs_per_collector=num_envs)
    spec.training.algorithm = PPO(update_epochs=1, minibatch_size=4)
    session = NexuSession(
        spec,
        log_dir=tmp_path,
        enable_loggers=False,
        enable_progress_bar=False,
    )

    def traced_iteration(self):
        for rollout in self.collector:
            collected_after_batches.append(int(session.lightning_module.get_buffer("batches")))
            rollout_sizes.append(rollout.numel())
            sample_ids.append([])
            rollout["transition_id"] = torch.arange(rollout.numel()).reshape(rollout.batch_size)
            original = rollout.clone()
            yield rollout
            torch.testing.assert_close(rollout, original, rtol=0, atol=0)

    def trace_minibatch(_loss, args):
        (samples,) = args
        assert samples.names == ["sample"]
        sample_ids[-1].extend(samples["transition_id"].tolist())

    monkeypatch.setattr(RolloutDataset, "__iter__", traced_iteration)
    module = session.lightning_module
    assert isinstance(module, NexuRLLightningModule)
    module.algorithm.loss.register_forward_pre_hook(trace_minibatch)
    session.fit()
    assert collected_after_batches == [0, 1]
    assert [sorted(ids) for ids in sample_ids] == [list(range(size)) for size in rollout_sizes]


@pytest.mark.requires_optional("torchrl")
@pytest.mark.requires_optional("gymnasium")
def test_environment_is_closed_when_learning_raises(tmp_path, monkeypatch):
    environments = []
    original = GymnasiumEnvironment.build

    def build(self, context):
        runtime = original(self, context)
        environments.append(runtime)
        return runtime

    monkeypatch.setattr(GymnasiumEnvironment, "build", build)
    session = NexuSession(smoke_scenario(cartpole_ppo), log_dir=tmp_path, enable_loggers=False)

    def fail(*args, **kwargs):
        raise RuntimeError("test update failure")

    monkeypatch.setattr(session.lightning_module.algorithm, "update", fail)
    with pytest.raises(RuntimeError, match="test update failure"):
        session.fit()
    assert environments and all(not environment.envs for environment in environments)
    assert session.lightning_module._collector is None


@pytest.mark.requires_optional("torchrl")
@pytest.mark.requires_optional("gymnasium")
@pytest.mark.parametrize("name", ["Pendulum-v1", "CartPole-v1"])
def test_vectorized_tensor_shapes_and_reset_masks(name):
    from nexuml.reinforcement.torchrl_env import _TorchRLEnvironmentAdapter
    from torchrl.envs.utils import check_env_specs

    runtime = GymnasiumEnvironment(env_name=name).build(
        EnvironmentBuildContext(purpose="train", num_envs=2)
    )
    env = _TorchRLEnvironmentAdapter(runtime)
    try:
        check_env_specs(env)
        assert env.rollout(3).batch_size == torch.Size((2, 3))
        observation = runtime.reset(seed=5)
        partial = runtime.reset(seed=7, mask=torch.tensor([True, False]))
        assert torch.equal(partial["observation"][1], observation["observation"][1])
    finally:
        env.close()


@pytest.mark.requires_optional("torchrl")
@pytest.mark.requires_optional("gymnasium")
def test_evaluation_override_is_fresh_deterministic_and_always_closed(tmp_path, monkeypatch):
    scenario = smoke_scenario(pendulum_ppo)
    assert scenario.interaction is not None
    override = GymnasiumEnvironment(env_name="Pendulum-v1", kwargs={"max_episode_steps": 2})
    scenario.interaction.evaluation_environment = override
    session = NexuSession(scenario, log_dir=tmp_path, enable_loggers=False)
    policy = session.runtime.policy
    assert policy is not None
    environments = []
    original = GymnasiumEnvironment.build

    def build(self, context):
        assert self == override and context.purpose == "eval"
        runtime = original(self, context)
        environments.append(runtime)
        return runtime

    monkeypatch.setattr(GymnasiumEnvironment, "build", build)
    metrics = evaluate_policy(policy, scenario)
    assert metrics == evaluate_policy(policy, scenario)
    assert metrics["eval/rl/length_mean"] == 2
    assert metrics["eval/rl/truncated"] == 2
    assert metrics["eval/rl/terminated"] == 0
    assert all(not runtime.envs for runtime in environments)
    assert policy.training

    def fail(*args, **kwargs):
        raise ValueError("test policy failure")

    monkeypatch.setattr(policy, "forward", fail)
    with pytest.raises(ValueError, match="test policy failure"):
        evaluate_policy(policy, scenario)
    assert all(not runtime.envs for runtime in environments)
    assert policy.training


@pytest.mark.requires_optional("torchrl")
@pytest.mark.requires_optional("gymnasium")
@pytest.mark.parametrize("factory", [cartpole_ppo, pendulum_ppo])
@pytest.mark.parametrize("total_frames", [32, 64, 112])
def test_partial_checkpoint_resumes_remaining_frames_and_optimizer_state(
    tmp_path, factory, total_frames
):
    from lightning.pytorch.callbacks import Callback

    checkpoint = tmp_path / "partial.ckpt"

    class InterruptAfterCheckpoint(Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            trainer.save_checkpoint(checkpoint)
            raise RuntimeError("interrupted after checkpoint")

    scenario = smoke_scenario(factory)
    assert isinstance(scenario.training, ReinforcementLearningSpec)
    scenario.training.total_frames = total_frames
    session = NexuSession(
        scenario,
        log_dir=tmp_path / "first",
        enable_loggers=False,
        enable_progress_bar=False,
    )
    session.trainer.callbacks.append(InterruptAfterCheckpoint())  # ty: ignore[missing-attribute]
    with pytest.raises(RuntimeError, match="interrupted after checkpoint"):
        session.fit()
    assert isinstance(session.lightning_module, NexuRLLightningModule)
    assert int(session.lightning_module.frames) == 16
    assert session.lightning_module._collector is None
    checkpoint_data = torch.load(checkpoint, weights_only=False)
    # Cadence is optional when no evaluation was scheduled.
    checkpoint_data["hyper_parameters"]["scenario"]["training"].pop("evaluation")
    torch.save(checkpoint_data, checkpoint)
    optimizer_step = max(
        float(state["step"]) for state in checkpoint_data["optimizer_states"][0]["state"].values()
    )
    resumed = NexuSession.from_trainer_checkpoint(
        checkpoint,
        log_dir=tmp_path / "resumed",
        enable_loggers=False,
        enable_progress_bar=False,
    )
    assert isinstance(resumed.lightning_module, NexuRLLightningModule)
    assert int(resumed.lightning_module.frames) == 16
    assert isinstance(resumed.scenario.training, ReinforcementLearningSpec)
    assert resumed.scenario.policy_evaluation is not None
    assert not resumed.scenario.policy_evaluation.video.enabled
    assert not resumed.scenario.training.evaluation.at_start
    assert resumed.scenario.training.evaluation.every_n_frames is None
    result = resumed.run()
    assert int(resumed.lightning_module.frames) == total_frames
    assert int(resumed.lightning_module.batches) == total_frames // 16
    assert int(resumed.lightning_module.algorithm.updates) == total_frames // 8
    assert (
        max(float(state["step"]) for state in result.trainer.optimizers[0].state.values())
        > optimizer_step
    )


@pytest.mark.requires_optional("torchrl")
@pytest.mark.requires_optional("gymnasium")
@pytest.mark.filterwarnings("error:The env passed to .*missing transforms required:FutureWarning")
def test_process_collection_updates_and_closes_workers(tmp_path):
    existing_workers = {worker.pid for worker in multiprocessing.active_children()}
    scenario = smoke_scenario(cartpole_ppo)
    assert isinstance(scenario.training, ReinforcementLearningSpec)
    scenario.training.collector = CollectorSpec(backend="process", num_collectors=2)
    session = NexuSession(
        scenario,
        log_dir=tmp_path,
        enable_loggers=False,
        enable_progress_bar=False,
    )
    assert isinstance(session.lightning_module, NexuRLLightningModule)
    assert session.lightning_module._collector is None
    assert {worker.pid for worker in multiprocessing.active_children()} <= existing_workers
    result = session.run()
    assert int(session.lightning_module.frames) == 32
    assert int(session.lightning_module.algorithm.updates) == 4
    assert result.interaction_results
    assert session.lightning_module._collector is None
    assert {worker.pid for worker in multiprocessing.active_children()} <= existing_workers


@pytest.mark.requires_optional("torchrl")
@pytest.mark.requires_optional("gymnasium")
@pytest.mark.parametrize("name", ["pendulum-ppo", "cartpole-ppo"])
def test_cli_discovery_config_train_and_export_checkpoint(name, tmp_path, monkeypatch):
    monkeypatch.delenv("NEXUML_LOGS_ROOT", raising=False)
    from typer.testing import CliRunner
    from nexuml.cli.main import app
    from nexuml.core.scenario_registry import get_scenario_registry
    from nexuml.core.types import ExportSpec

    scenario = get_scenario_registry().get(name)()
    export_dir = tmp_path / "cli-policy"
    scenario.exports = [ExportSpec(output=str(export_dir))]
    config = tmp_path / "scenario.yaml"
    ResolvedConfig.from_scenario(scenario).save(config)
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "train",
            "--config",
            str(config),
            "-O",
            "training.total_frames=32",
            "-O",
            "training.frames_per_batch=16",
            "-O",
            "training.algorithm.update_epochs=1",
            "-O",
            "training.algorithm.minibatch_size=8",
            "-O",
            "policy_evaluation.episodes=2",
            "-O",
            "policy_evaluation.max_steps_per_episode=10",
        ],
    )
    assert result.exit_code == 0, result.output + repr(result.exception)
    assert "RL evaluation:" in result.output
    policy, _, _ = load_inference_package(export_dir)
    assert hasattr(policy, "action_adapter")
    checkpoint = next((tmp_path / ".experiments").rglob("*.ckpt"))
    exported = runner.invoke(
        app,
        [
            "export",
            name,
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(tmp_path / "checkpoint-policy"),
        ],
    )
    assert exported.exit_code == 0, exported.output + repr(exported.exception)
    restored, _, _ = load_package(tmp_path / "checkpoint-policy")
    assert hasattr(restored, "action_adapter")
    for key, value in policy.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key])

    resumed = runner.invoke(
        app, ["train", "--trainer-checkpoint", str(checkpoint), "-O", "training.total_frames=48"]
    )
    assert resumed.exit_code == 0, resumed.output + repr(resumed.exception)
    assert "Physical training frames: 48" in resumed.output


@pytest.mark.requires_optional("torchrl")
@pytest.mark.requires_optional("gymnasium")
@pytest.mark.parametrize("backend", ["direct", "process"])
@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_collector_failure_and_cancellation_close_owned_workers(
    backend, failure, tmp_path, monkeypatch
):
    existing = {worker.pid for worker in multiprocessing.active_children()}
    scenario = smoke_scenario(cartpole_ppo)
    scenario.training.collector = CollectorSpec(
        backend=backend, num_collectors=2 if backend == "process" else 1
    )
    session = NexuSession(
        scenario, log_dir=tmp_path, enable_loggers=False, enable_progress_bar=False
    )

    def fail(*args, **kwargs):
        raise failure("learner interrupted")

    monkeypatch.setattr(session.lightning_module.algorithm, "update", fail)
    handler = signal.getsignal(signal.SIGINT)
    try:
        with pytest.raises(SystemExit if failure is KeyboardInterrupt else failure):
            session.fit()
    finally:
        signal.signal(signal.SIGINT, handler)
    assert session.lightning_module._collector is None
    assert {worker.pid for worker in multiprocessing.active_children()} <= existing
