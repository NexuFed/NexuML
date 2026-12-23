"""Small synthetic unit fixtures, never native SO-101 demonstration evidence."""

from dataclasses import asdict
import hashlib
import importlib
import json
from pathlib import Path
from typing import Any, TypedDict

import pandas as pd
import pytest
import torch
from pydantic import ValidationError
from tensordict import TensorDict

from nexuml.core.compiler import compile
from nexuml.core.components import DataSourceDefinition, EnvironmentDefinition
from nexuml.core.discovery import data_source, layer
from nexuml.core.pipeline import CompiledPipeline
from nexuml.core.policy import CompiledPolicy
from nexuml.core.serialization import lower_model
from nexuml.core.types import (
    DataSpec,
    DatasetSpec,
    InteractionSpec,
    LayerSpec,
    PipelineSpec,
    PolicySpec,
    ReinforcementLearningSpec,
    ScenarioSpec,
    TrainingSpec,
)
from nexuml.data.dataset import NexuDataset
from nexuml.interaction.runtime import InteractionStep
from nexuml.training import EnvironmentSamplingSpec, local_fit, local_fit_manifest
from nexuml.training.local_fit import _check_recipe, _state_hash
from nexuml_library.action_adapters.adapters import DirectActionAdapter
from nexuml_library.environments.isaaclab import IsaacLabEnvironment
from nexuml_library.layers.head.regression_head import LatentRegressionHead
from nexuml_library.layers.loss.regression_loss import RegressionLoss
from physical_fixture import physical_environment, physical_ppo


@data_source("local-fit-unit-episodes")
class UnitEpisodes(DataSourceDefinition):
    root: str
    broken: str = ""
    robot: bool = False

    def build(self):
        return UnitDataset(self)


@layer("local-fit-unit-content-head")
class ContentHead(LatentRegressionHead):
    asset_path: str
    processors: dict[str, str] | None = None
    action_setting: str = "position"

    def content_identities(self):
        digest = hashlib.sha256(Path(self.asset_path).read_bytes()).hexdigest()
        identities = {"asset_path": digest}
        if self.processors:
            bindings = {
                name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                for name, path in self.processors.items()
            }
            identities["processors"] = hashlib.sha256(
                json.dumps(bindings, sort_keys=True).encode()
            ).hexdigest()
        return identities


@data_source("local-fit-unit-policy-semantics")
class SemanticEpisodes(UnitEpisodes):
    calibration_path: str
    control_period: float = 0.02

    def numeric_policy_semantics(self):
        return {
            "calibration": hashlib.sha256(Path(self.calibration_path).read_bytes()).hexdigest(),
            "control_period": self.control_period,
        }


class UnitDataset(NexuDataset):
    def __init__(self, source):
        self.robot = source.robot
        self.broken = source.broken
        meta = pd.DataFrame(
            [
                {
                    "episode_index": e,
                    "frame_index": f,
                    "timestamp": f / 30,
                    "split": ("train", "train", "val", "test")[e],
                }
                for e in range(4)
                for f in range(4)
            ]
        )
        if source.broken == "split":
            meta.loc[0, "split"] = "test"
        if source.broken == "clock":
            meta.loc[1, "timestamp"] = 0
        self.info = {
            "provenance": {"interaction_contract": lower_model(physical_environment().describe())}
        }
        if source.broken == "physical":
            self.info["provenance"]["interaction_contract"]["control_period_s"] = 0.1
        super().__init__(meta=meta, label_names=[])

    def __getitem__(self, index):
        assert self.meta is not None
        row = self.meta.iloc[index]
        value = torch.tensor([float(row.episode_index) / 10, float(row.frame_index) / 10])
        if self.robot:
            value = torch.cat((value, torch.zeros(13)))
            target = torch.zeros(5)
        else:
            target = value * 0.3
        if self.broken == "nan":
            target[0] = float("nan")
        return TensorDict({"observation": value}, []), TensorDict({"action": target}, [])


def _interactive_example():
    scenario = physical_ppo(total_frames=256, frames_per_batch=128, num_envs=8)
    actor = CompiledPolicy.from_pipeline(compile(scenario))
    return scenario, actor.state_dict()


class WeightedRequest(TypedDict):
    trusted_recipe: ScenarioSpec
    initial_tensors: dict[str, torch.Tensor]
    model_manifest: dict[str, Any]
    global_version: str
    budget: dict[str, int]
    seed: int
    environment_tasks: dict[str, EnvironmentDefinition]
    environment_sampling: EnvironmentSamplingSpec


def _weighted_interactive_request() -> WeightedRequest:
    scenario = physical_ppo(total_frames=256, frames_per_batch=128, num_envs=2)
    scenario.training.collector = scenario.training.collector.model_copy(
        update={"env_device": "cpu", "storing_device": "cpu", "policy_device": "cpu"}
    )
    provider = scenario.interaction.environment
    tasks = {
        "short": provider.model_copy(update={"task": "Synthetic-Short"}),
        "long": provider.model_copy(update={"task": "Synthetic-Long"}),
    }
    state = CompiledPolicy.from_pipeline(compile(scenario)).state_dict()
    return {
        "trusted_recipe": scenario,
        "initial_tensors": state,
        "model_manifest": local_fit_manifest(scenario, state, global_version="round-1"),
        "global_version": "round-1",
        "budget": {"frames": 256},
        "seed": 4,
        "environment_tasks": tasks,
        "environment_sampling": EnvironmentSamplingSpec(
            unit="transition", weights={"short": 1.0, "long": 1.0}
        ),
    }


@pytest.mark.parametrize("reason", ["units", "unknown", "placement", "budget", "rounding", "scope"])
def test_weighted_interactive_admission_precedes_environment_allocation(monkeypatch, reason):
    args = _weighted_interactive_request()
    recipe = args["trusted_recipe"]
    tasks = args["environment_tasks"]
    if reason == "units":
        contract = tasks["short"].describe()
        data = contract.model_dump()
        data["actions"]["action"]["physical"]["units"] = ("deg",)
        tasks["short"] = tasks["short"].model_copy(
            update={"contract": type(contract).model_validate(data)}
        )
        expected = "actions field"
    elif reason == "unknown":
        tasks.pop("short")
        expected = "unauthorized task"
    elif reason == "placement":
        training = recipe.training
        assert isinstance(training, ReinforcementLearningSpec)
        training.collector = training.collector.model_copy(update={"backend": "process"})
        expected = "fresh direct synchronous"
    elif reason == "budget":
        args["budget"] = {"frames": 192}
        expected = "whole rollouts"
    elif reason == "rounding":
        args["environment_sampling"] = EnvironmentSamplingSpec(
            unit="transition", weights={"short": 1.0, "long": 3.0}
        )
        expected = "cannot be realized"
    else:
        expected = "one task per native job scope"
    monkeypatch.setattr(IsaacLabEnvironment, "build", lambda *_: pytest.fail("allocated simulator"))
    monkeypatch.setattr(IsaacLabEnvironment, "validate_training", lambda *_, **kw: None)
    with pytest.raises(ValueError, match=expected):
        local_fit(**args)


def test_weighted_environment_rejects_empty_mass():
    with pytest.raises(ValidationError, match="positive total weight"):
        EnvironmentSamplingSpec(unit="transition", weights={"short": 0.0})


def test_weighted_environment_rounds_whole_batches_with_stable_ties(monkeypatch):
    from nexuml.training.local_fit import _environment_batches

    args = _weighted_interactive_request()
    recipe = args["trusted_recipe"]
    tasks = args["environment_tasks"]
    monkeypatch.setattr(IsaacLabEnvironment, "validate_training", lambda *_, **kw: None)
    monkeypatch.setattr(IsaacLabEnvironment, "validate_local_task_sequence", lambda *_: None)
    with_rounding = EnvironmentSamplingSpec(
        unit="transition", weights={"short": 0.1, "long": 0.3}, rounding="largest_remainder"
    )
    training = recipe.training.model_copy(update={"seed": args["seed"]})
    assert recipe.interaction is not None
    segments, frames = _environment_batches(
        recipe.interaction.environment, tasks, with_rounding, training, "cpu"
    )
    assert frames == {"short": 0, "long": 256}
    assert [(task, spec.total_frames) for task, spec in segments] == [("long", 256)]


@pytest.mark.parametrize("failure", [None, "setup", "step", "close"])
def test_weighted_interactive_fit_preserves_distinct_rollout_and_episode_counts(
    monkeypatch, failure
):
    from nexuml.evaluation.policy import evaluate_policy
    from nexuml.training.reinforcement import NexuRLLightningModule

    args = _weighted_interactive_request()
    remaining = set()
    events = []
    starts = []
    counts = {"Synthetic-Short": 0, "Synthetic-Long": 0}
    evaluation_steps = []

    class Runtime:
        def __init__(self, definition, context):
            if failure == "setup":
                raise RuntimeError("Injected setup failure")
            self.name = definition.task
            assert not remaining
            remaining.add(self.name)
            events.append(("build", self.name, context.seed))
            self.contract = definition.contract.model_copy(update={"num_envs": context.num_envs})
            self.shape = () if context.num_envs == 1 else (context.num_envs,)
            self.elapsed = torch.zeros(self.shape, dtype=torch.int64)
            self.duration = 2 if self.name.endswith("Short") else 4
            self.purpose = context.purpose

        def reset(self, *, seed=None, mask=None):
            if mask is None:
                self.elapsed.zero_()
            else:
                self.elapsed.masked_fill_(mask.reshape(self.shape), 0)
            return self.observation()

        def observation(self):
            state = self.elapsed.unsqueeze(-1).float().expand(*self.shape, 15) / self.duration
            return TensorDict({"observation": state.clone()}, self.shape)

        def step(self, action):
            if failure == "step":
                raise RuntimeError("Injected step failure")
            if self.purpose == "eval":
                evaluation_steps.append(self.name)
            else:
                counts[self.name] += self.elapsed.numel()
            self.elapsed.add_(1)
            return InteractionStep(
                observation=self.observation(),
                reward=1 - action["action"].square().mean(dim=-1, keepdim=True),
                terminated=(self.elapsed == self.duration).unsqueeze(-1),
                truncated=torch.zeros((*self.shape, 1), dtype=torch.bool),
            )

        def close(self):
            remaining.remove(self.name)
            events.append(("close", self.name))
            if failure == "close":
                raise RuntimeError("Injected close failure")

    training_step = NexuRLLightningModule.training_step

    def observe_start(module, rollout, batch_idx):
        if batch_idx == 0:
            assert module.trainer.global_step == int(module.algorithm.updates) == 0
            assert all(not optimizer.state for optimizer in module.trainer.optimizers)
            starts.append(_state_hash(module.policy.state_dict()))
        return training_step(module, rollout, batch_idx)

    monkeypatch.setattr(NexuRLLightningModule, "training_step", observe_start)
    monkeypatch.setattr(IsaacLabEnvironment, "validate_training", lambda *_, **kw: None)
    monkeypatch.setattr(IsaacLabEnvironment, "validate_local_task_sequence", lambda *_: None)
    monkeypatch.setattr(
        IsaacLabEnvironment, "build", lambda definition, ctx: Runtime(definition, ctx)
    )
    if failure:
        with pytest.raises(RuntimeError, match=f"Injected {failure} failure"):
            local_fit(**args)
        assert not remaining
        return
    result = local_fit(**args)
    assert not remaining
    assert [event[0] for event in events] == ["build", "close", "build", "close"]
    assert counts == {"Synthetic-Short": 128, "Synthetic-Long": 128}
    assert result.provenance["stop_reason"] == "transition_limit"
    short, long = (result.provenance["tasks"][name] for name in ("short", "long"))
    assert short["completed_episodes"] == 64 and long["completed_episodes"] == 32
    for task in (short, long):
        assert task["frames"] == task["planned_frames"] == 128
        assert task["rollout_batches"] == 1
        assert task["optimizer_steps"] > 0
    assert (
        result.provenance["optimizer_steps"] == short["optimizer_steps"] + long["optimizer_steps"]
    )
    assert result.episodes == 96
    assert set(result.updated_tensors) == set(args["initial_tensors"])
    evaluation = args["trusted_recipe"].model_copy(deep=True)
    assert evaluation.interaction is not None and evaluation.policy_evaluation is not None
    evaluation.interaction.evaluation_environment = args["environment_tasks"]["short"]
    evaluation.policy_evaluation = evaluation.policy_evaluation.model_copy(
        update={"episodes": 2, "seed": 122}
    )
    actor = CompiledPolicy.from_pipeline(compile(evaluation))
    actor.load_state_dict(result.updated_tensors)
    rng = torch.random.get_rng_state()
    metrics = evaluate_policy(actor, evaluation)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert _state_hash(actor.state_dict()) == result.provenance["updated_tensor_sha256"]
    assert metrics["eval/rl/length_mean"] == 2
    assert evaluation_steps == ["Synthetic-Short"] * 4
    assert not remaining
    successor = local_fit_manifest(
        args["trusted_recipe"], result.updated_tensors, global_version="round-2"
    )
    another_request: WeightedRequest = {
        **args,
        "initial_tensors": result.updated_tensors,
        "model_manifest": successor,
        "global_version": "round-2",
    }
    another = local_fit(**another_request)
    assert starts == [
        args["model_manifest"]["base"]["tensor_sha256"],
        successor["base"]["tensor_sha256"],
    ]
    assert starts[0] != starts[1]
    assert another.provenance["tasks"] == result.provenance["tasks"]
    assert counts == {"Synthetic-Short": 256, "Synthetic-Long": 256}
    assert not remaining


def test_state_hash_compares_values_not_singleton_strides():
    value = torch.tensor(0.5).expand(1)
    assert value.stride() == (0,)
    assert _state_hash({"action": value}) == _state_hash({"action": torch.tensor([0.5])})
    assert _state_hash({"action": value}) != _state_hash({"action": torch.tensor([-0.5])})


def test_shared_actor_manifest_matches_complete_policy_state(monkeypatch):
    def no_runtime(*args, **kwargs):
        pytest.fail("An actor manifest must not allocate a simulator")

    monkeypatch.setattr(IsaacLabEnvironment, "build", no_runtime)
    scenario, state = _interactive_example()
    manifest = local_fit_manifest(scenario, state, global_version="round-1")
    assert manifest["schema_version"] == 3
    assert manifest["update_kind"] == "full"
    assert manifest["scope"] == "actor"
    assert set(manifest["base"]) == {"global_version", "tensor_sha256"}
    assert set(manifest["manifest"]) == {"architecture_sha256", "actor_semantics", "tensors"}
    tensors = manifest["manifest"]["tensors"]
    assert set(tensors) == set(state)
    for name, value in state.items():
        assert tensors[name]["shape"] == list(value.shape)
        assert tensors[name]["dtype"] == str(value.dtype).removeprefix("torch.")
    assert json.loads(json.dumps(manifest)) == manifest


def test_shared_actor_manifest_excludes_local_provenance_but_not_calibration():
    scenario, state = _interactive_example()
    assert scenario.interaction is not None
    provider = scenario.interaction.environment
    data = provider.describe().model_dump()
    data["physical"].update(asset_id="alternate-asset", asset_source="alternate-provider")
    alternate = scenario.model_copy(deep=True)
    assert alternate.interaction is not None

    def manifest():
        alternate.interaction.environment = provider.model_copy(
            update={"contract": provider.describe().model_validate(data)}
        )
        return local_fit_manifest(alternate, state, global_version="round-1")

    original = local_fit_manifest(scenario, state, global_version="round-1")
    alternate.training.total_frames *= 2
    assert manifest() == original
    data["physical"]["calibration_id"] = "different-calibration"
    other = manifest()
    assert other["base"] == original["base"] and other["manifest"] != original["manifest"]


def test_shared_actor_manifest_accepts_explicit_nonaffine_joint_mapping():
    scenario, state = _interactive_example()
    environment = scenario.interaction.environment
    contract = environment.describe()
    action = contract.actions["action"]
    physical = action.physical.model_copy(
        update={"control_mode": None, "scale": None, "offset": None}
    )
    fields = action.model_copy(update={"physical": physical})

    def set_action(field):
        scenario.interaction.environment = environment.model_copy(
            update={"contract": contract.model_copy(update={"actions": {"action": field}})}
        )

    set_action(fields)
    with pytest.raises(ValueError, match="typed single-actor physical semantics"):
        local_fit_manifest(scenario, state)

    fields = fields.model_copy(update={"mapping_id": "test/joint-mapping/v1"})
    set_action(fields.model_copy(update={"physical": physical.model_copy(update={"joints": ()})}))
    with pytest.raises(ValueError, match="typed single-actor physical semantics"):
        local_fit_manifest(scenario, state)

    set_action(fields)
    manifest = local_fit_manifest(scenario, state)
    declared = manifest["manifest"]["actor_semantics"]["actions"]["action"]
    assert declared["mapping_id"] == fields.mapping_id and declared["physical"]["scale"] is None
    assert declared["physical"]["joints"] == list(physical.joints)


@pytest.mark.parametrize(
    "reason",
    [
        "version",
        "base",
        "semantics",
        "buffer",
        "nan",
        "budget",
        "dataset",
        "provider",
        "scope",
        "state_scope",
        "role",
    ],
)
def test_interactive_local_fit_preflight_does_not_allocate_or_optimize(reason, monkeypatch):
    import copy

    from nexuml.training.reinforcement import NexuRLLightningModule
    from nexuml_library.scenarios.reinforcement.ros2_joint_reach_task import (
        Ros2JointReachEnvironment,
    )

    scenario, state = _interactive_example()
    manifest = local_fit_manifest(scenario, state, global_version="round-1")
    assert scenario.interaction is not None
    manifest = copy.deepcopy(manifest)
    args: dict[str, Any] = {"global_version": "round-1", "budget": {"frames": 128}}
    weight = next(iter(state))
    if reason == "version":
        args["global_version"] = "round-0"
    elif reason == "base":
        state[weight] = state[weight] + 1
    elif reason == "nan":
        state[weight].fill_(torch.nan)
    elif reason == "semantics":
        manifest["manifest"]["actor_semantics"]["control_period_s"] = 0.1
    elif reason == "buffer":
        state["action_adapter.high"].mul_(2)
    elif reason == "budget":
        args["budget"] = {"frames": 384}
    elif reason == "dataset":
        args["local_data"] = DataSpec()
    elif reason == "provider":
        scenario.interaction.environment = Ros2JointReachEnvironment()
    elif reason == "state_scope":
        args["state_scope"] = "pipeline"
    elif reason == "role":
        manifest["manifest"]["tensors"][weight]["role"] = "frozen_buffer"
    else:
        args["trainable_names"] = ("action_adapter.high",)

    def forbidden(*args, **kwargs):
        pytest.fail("Unauthorized fit allocated a runtime or optimizer")

    monkeypatch.setattr(IsaacLabEnvironment, "build", forbidden)
    monkeypatch.setattr(Ros2JointReachEnvironment, "build", forbidden)
    monkeypatch.setattr(NexuRLLightningModule, "configure_optimizers", forbidden)
    match = {
        "buffer": "immutable",
        "nan": "finiteness",
        "budget": "frame budget",
        "dataset": "dataset",
        "provider": "does not support",
        "scope": "trainable parameter",
        "state_scope": "complete actor state",
    }.get(reason, "manifest or approved base")
    monkeypatch.setattr(IsaacLabEnvironment, "validate_training", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match=match):
        local_fit(
            trusted_recipe=scenario, initial_tensors=state, model_manifest=manifest, seed=0, **args
        )


def test_local_fit_requires_registered_local_execution(tmp_path):
    from nexuml.execution.definitions import RayJobsSDKExecution

    scenario = recipe(tmp_path)
    _check_recipe(scenario)
    scenario.execution = RayJobsSDKExecution()
    with pytest.raises(ValueError, match="fresh local session"):
        _check_recipe(scenario)


def recipe(root, *, robot=False, broken=""):
    env = physical_environment()
    return ScenarioSpec(
        name="unit-local-fit",
        data=DataSpec(
            datasets=[
                DatasetSpec(
                    source=UnitEpisodes(root=str(root), robot=robot, broken=broken),
                    split_type="keep",
                )
            ],
            input_shapes={"observation": [15 if robot else 2]},
            input_contracts=env.describe().observations if robot else {},
        ),
        pipeline=PipelineSpec(
            stages={
                "actor": [
                    LayerSpec(
                        component=LatentRegressionHead(num_outputs=5 if robot else 2),
                        keys_in=["observation"],
                        keys_out=["prediction"],
                    )
                ],
                "loss": [
                    LayerSpec(
                        component=RegressionLoss(),
                        keys_in=["prediction"],
                        keys_out=["bc_loss"],
                        label_key="action",
                    )
                ],
            }
        ),
        training=TrainingSpec(batch_size=4, lr=0.01, loss_keys={"bc_loss": 1}),
        interaction=InteractionSpec(environment=env) if robot else None,
        policy=PolicySpec(action_adapter=DirectActionAdapter(source_key="prediction"))
        if robot
        else None,
    )


def request(root, **kwargs) -> dict[str, Any]:
    scenario = recipe(root, **kwargs)
    state = {name: value.detach().clone() for name, value in compile(scenario).state_dict().items()}
    return dict(
        trusted_recipe=scenario,
        initial_tensors=state,
        model_manifest=local_fit_manifest(scenario, state),
        local_data=scenario.data,
        budget={"steps": 3},
        seed=7,
    )


def test_two_external_initial_states_are_used_repeatably_and_inputs_remain_private(
    tmp_path, monkeypatch
):
    from nexuml.training.lightning import NexuSession

    starts = []
    original_fit = NexuSession.fit

    def checked_fit(session):
        starts.append(
            {name: value.clone() for name, value in session.pipeline.state_dict().items()}
        )
        assert not session.trainer.optimizers
        return original_fit(session)

    monkeypatch.setattr(NexuSession, "fit", checked_fit)
    first = request(tmp_path)
    original = {name: value.clone() for name, value in first["initial_tensors"].items()}
    a = local_fit(**first)
    a_again = local_fit(**first)
    second: dict[str, Any] = {
        **first,
        "initial_tensors": {name: value + 0.25 for name, value in original.items()},
    }
    second["model_manifest"] = local_fit_manifest(
        second["trusted_recipe"], second["initial_tensors"]
    )
    b = local_fit(**second)
    b_again = local_fit(**second)
    for actual, expected in zip(
        starts,
        [original, original, second["initial_tensors"], second["initial_tensors"]],
        strict=True,
    ):
        assert all(torch.equal(actual[name], expected[name]) for name in original)
    assert a.train_windows == b.train_windows == 8 and a.episodes == b.episodes == 2
    assert a.metrics["optimizer_steps"] == b.metrics["optimizer_steps"] == 3
    assert a.metrics["consumed_windows"] == 12
    assert a.provenance["model_manifest"]["base"] != b.provenance["model_manifest"]["base"]
    for name in original:
        assert torch.equal(first["initial_tensors"][name], original[name])
        assert torch.equal(a.updated_tensors[name], a_again.updated_tensors[name])
        assert torch.equal(b.updated_tensors[name], b_again.updated_tensors[name])
        assert not torch.equal(a.updated_tensors[name], original[name])
        assert not torch.equal(a.updated_tensors[name], b.updated_tensors[name])
        assert a.updated_tensors[name].device.type == "cpu"
        assert not a.updated_tensors[name].requires_grad
    public = asdict(a)
    del public["updated_tensors"]
    assert str(tmp_path) not in json.dumps(public)
    assert set(a.metrics) <= {"train/loss", "val/loss", "optimizer_steps", "consumed_windows"}


def test_epoch_budget_uses_existing_session(tmp_path):
    args = request(tmp_path)
    args["budget"] = {"epochs": 2}
    result = local_fit(**args)
    assert result.metrics["optimizer_steps"] == 4
    assert result.metrics["consumed_windows"] == 16


@pytest.mark.parametrize("bad", ["missing", "unexpected", "shape", "dtype", "nan", "pickle"])
def test_reject_invalid_tensor_state_before_dataset_build(tmp_path, monkeypatch, bad):
    args = request(tmp_path)
    state = dict(args["initial_tensors"])
    name = next(iter(state))
    if bad == "missing":
        state.pop(name)
    elif bad == "unexpected":
        state["unexpected"] = torch.zeros(1)
    elif bad == "shape":
        state[name] = state[name].reshape(-1)
    elif bad == "dtype":
        state[name] = state[name].double()
    elif bad == "nan":
        state[name] = state[name] * float("nan")
    else:
        state[name] = b"not a tensor or pickle update"
    monkeypatch.setattr(UnitEpisodes, "build", lambda *_: pytest.fail("unauthorized build"))
    args["initial_tensors"] = state
    with pytest.raises(ValueError, match="tensor|state"):
        local_fit(**args)


@pytest.mark.parametrize("change", ["manifest", "data", "optimizer", "remote_recipe", "seed"])
def test_reject_contract_source_or_state_requests_before_build(tmp_path, monkeypatch, change):
    args = request(tmp_path, robot=True)
    if change == "manifest":
        args["model_manifest"]["manifest"]["actor_semantics"]["control_period_s"] = 0.1
    elif change == "data":
        args["local_data"] = recipe(tmp_path / "unauthorized").data
    elif change == "optimizer":
        args["optimizer_mode"] = "continue"
    elif change == "seed":
        args["seed"] = True
    else:
        args["trusted_recipe"] = "https://untrusted/remote.py"
    monkeypatch.setattr(UnitEpisodes, "build", lambda *_: pytest.fail("unauthorized build"))
    with pytest.raises(ValueError):
        local_fit(**args)


@pytest.mark.parametrize(
    "budget",
    [{}, {"steps": 0}, {"steps": True}, {"epochs": -1}, {"steps": 1, "epochs": 2}, {"steps": 1.5}],
)
def test_reject_unbounded_or_ambiguous_budget(tmp_path, budget):
    with pytest.raises(ValueError, match="budget"):
        local_fit(**{**request(tmp_path), "budget": budget})


@pytest.mark.parametrize("broken", ["split", "clock", "nan", "physical"])
def test_reject_invalid_episode_or_physical_data_before_fit(tmp_path, monkeypatch, broken):
    args = request(tmp_path, robot=True, broken=broken)
    monkeypatch.setattr(
        "nexuml.training.lightning.NexuSession.fit", lambda *_: pytest.fail("fit called")
    )
    with pytest.raises(ValueError):
        local_fit(**args)


def test_same_shapes_wrong_control_period_rejected(tmp_path):
    args = request(tmp_path, robot=True)
    other = json.loads(json.dumps(args["model_manifest"]))
    other["manifest"]["actor_semantics"]["control_period_s"] = 0.1
    with pytest.raises(ValueError, match="physical"):
        local_fit(**{**args, "model_manifest": other})


def test_offline_fit_uses_complete_actor_base_and_preserves_owned_buffers(tmp_path):
    interactive, base = _interactive_example()
    offline = recipe(tmp_path, robot=True)
    offline.policy = interactive.policy
    loss = offline.pipeline.stages["loss"][0]
    loss.keys_in = ["action_loc"]
    offline.pipeline.stages = {**interactive.pipeline.stages, "loss": [loss]}
    scope = tuple(name for name in base if name.endswith("model.4.bias"))
    assert scope
    manifest = local_fit_manifest(
        offline, base, trainable_names=scope, global_version="round-1", state_scope="actor"
    )
    assert manifest == local_fit_manifest(
        interactive, base, trainable_names=scope, global_version="round-1", state_scope="actor"
    )
    result = local_fit(
        trusted_recipe=offline,
        initial_tensors=base,
        model_manifest=manifest,
        local_data=offline.data,
        budget={"steps": 2},
        seed=7,
        trainable_names=scope,
        global_version="round-1",
        state_scope="actor",
    )
    assert (result.train_windows, result.episodes) == (8, 2)
    assert result.metrics["optimizer_steps"] == 2 and result.metrics["consumed_windows"] == 8
    assert "frames" not in result.provenance
    assert result.provenance["updated_tensor_sha256"] == _state_hash(result.updated_tensors)
    assert set(result.updated_tensors) == set(base)
    for name in base:
        assert torch.equal(result.updated_tensors[name], base[name]) == (name not in scope)
    actor = CompiledPolicy.from_pipeline(compile(interactive))
    actor.load_state_dict(result.updated_tensors, strict=True)
    assert torch.isfinite(actor(TensorDict({"observation": torch.zeros(15)}, []))["action"]).all()
    successor = local_fit_manifest(
        interactive, actor.state_dict(), trainable_names=scope, global_version="round-2"
    )
    assert successor["manifest"] == manifest["manifest"]
    assert successor["base"]["tensor_sha256"] == result.provenance["updated_tensor_sha256"]


@pytest.mark.parametrize("old_version", [1, 2])
def test_hash_only_manifest_cannot_authorize_fit(tmp_path, monkeypatch, old_version):
    args = request(tmp_path)
    args["model_manifest"] = {"schema_version": old_version, "recipe_hash": "0" * 64}
    monkeypatch.setattr(UnitEpisodes, "build", lambda *_: pytest.fail("unauthorized build"))
    with pytest.raises(ValueError, match="trusted ordered recipe and verified base tensors"):
        local_fit(**args)


@pytest.mark.parametrize("role", ["loss", "metric"])
def test_metric_rename_preserves_manifest_and_update(tmp_path, role):
    baseline = request(tmp_path, robot=True)
    original = baseline["trusted_recipe"]
    if role == "metric":
        original.pipeline.stages["loss"].append(
            original.pipeline.stages["loss"][0].model_copy(update={"keys_out": ["local_metric"]})
        )
        original.training.metric_keys = ["local_metric"]
        baseline["model_manifest"] = local_fit_manifest(original, baseline["initial_tensors"])
    renamed = original.model_copy(deep=True)
    renamed.pipeline.stages["loss"][-1].keys_out = ["independent"]
    if role == "loss":
        renamed.training.loss_keys = {"independent": 1}
    else:
        renamed.training.metric_keys = ["independent"]

    assert local_fit_manifest(renamed, baseline["initial_tensors"]) == baseline["model_manifest"]
    before = local_fit(**baseline)
    after = local_fit(**{**baseline, "trusted_recipe": renamed})
    assert before.provenance["fit_config_hash"] != after.provenance["fit_config_hash"]
    assert before.updated_tensors.keys() == after.updated_tensors.keys()
    for name, tensor in before.updated_tensors.items():
        assert torch.equal(tensor, after.updated_tensors[name])


def test_manifest_keeps_loss_alias_that_would_overwrite_policy_route(tmp_path):
    baseline = request(tmp_path, robot=True)
    original = baseline["trusted_recipe"]
    renamed = original.model_copy(deep=True)
    renamed.pipeline.stages["loss"][0].keys_out = ["prediction"]
    renamed.training.loss_keys = {"prediction": 1}

    changed = local_fit_manifest(renamed, baseline["initial_tensors"])
    assert changed["manifest"]["tensors"] == baseline["model_manifest"]["manifest"]["tensors"]
    assert changed["manifest"] != baseline["model_manifest"]["manifest"]


def test_manifest_preserves_executable_stage_order(tmp_path):
    from nexuml import nn_module

    scenario = recipe(tmp_path)
    scenario.pipeline = PipelineSpec(
        stages={
            "linear": [
                LayerSpec(
                    component=nn_module(torch.nn.Linear, 2, 2),
                    keys_in=["observation"],
                    keys_out=["observation"],
                )
            ],
            "relu": [
                LayerSpec(
                    component=nn_module(torch.nn.ReLU),
                    keys_in=["observation"],
                    keys_out=["observation"],
                )
            ],
        }
    )
    state = compile(scenario).state_dict()
    original = local_fit_manifest(scenario, state)
    scenario.pipeline.stages = dict(reversed(list(scenario.pipeline.stages.items())))
    reordered = local_fit_manifest(scenario, state)
    assert original["manifest"]["tensors"] == reordered["manifest"]["tensors"]
    assert original["base"] == reordered["base"]
    assert (
        original["manifest"]["architecture_sha256"] != reordered["manifest"]["architecture_sha256"]
    )
    with pytest.raises(ValueError, match="manifest"):
        local_fit(
            trusted_recipe=scenario,
            initial_tensors=state,
            model_manifest=original,
            local_data=scenario.data,
            budget={"steps": 1},
            seed=0,
        )

    scenario.pipeline.stages["relu"][0].component = nn_module(torch.nn.Sigmoid)
    changed_layer = local_fit_manifest(scenario, state)
    assert changed_layer["manifest"]["tensors"] == reordered["manifest"]["tensors"]
    assert (
        changed_layer["manifest"]["architecture_sha256"]
        != reordered["manifest"]["architecture_sha256"]
    )


def test_manifest_distinguishes_ordered_inputs_from_local_recipe_metadata(tmp_path, monkeypatch):
    import inspect

    from nexuml_library.layers.utility.identity import MergeLayer

    scenario = recipe(tmp_path)
    scenario.data.input_shapes = {"left": [1], "right": [1]}
    merge = LayerSpec(
        component=MergeLayer(dim=-1),
        keys_in={"first": "left", "second": "right"},
        keys_out=["observation"],
    )
    scenario.pipeline.stages["actor"].insert(0, merge)
    pipeline = compile(scenario)
    state = pipeline.state_dict()
    initial = local_fit_manifest(scenario, state)
    observation = TensorDict({"left": torch.tensor([[2.0]]), "right": torch.tensor([[7.0]])}, [1])
    assert pipeline(observation.clone())[0]["observation"].tolist() == [[2.0, 7.0]]

    scenario.data.input_shapes = {"right": [1], "left": [1]}
    scenario.data.datasets[0].source = UnitEpisodes(root=str(tmp_path / "another-source"))
    scenario.training.batch_size = 8
    monkeypatch.setattr(
        inspect, "getsource", lambda *_: pytest.fail("hashed installed source text")
    )
    assert local_fit_manifest(scenario, state) == initial

    merge.keys_in = {"second": "right", "first": "left"}
    assert compile(scenario)(observation.clone())[0]["observation"].tolist() == [[7.0, 2.0]]
    reversed_route = local_fit_manifest(scenario, state)
    assert reversed_route["base"] == initial["base"]
    assert reversed_route["manifest"]["tensors"] == initial["manifest"]["tensors"]
    assert (
        reversed_route["manifest"]["architecture_sha256"]
        != initial["manifest"]["architecture_sha256"]
    )


def test_manifest_content_identities_and_data_semantics(tmp_path):
    first, relocated = tmp_path / "first", tmp_path / "relocated"
    first.write_bytes(b"installed content")
    relocated.write_bytes(first.read_bytes())
    calibration = tmp_path / "calibration"
    calibration.write_bytes(b"calibration")
    scenario = recipe(tmp_path)
    scenario.pipeline.stages["actor"][0].component = ContentHead(
        num_outputs=2, asset_path=str(first)
    )
    scenario.data.datasets[0].source = SemanticEpisodes(
        root=str(tmp_path), calibration_path=str(calibration)
    )
    state = compile(scenario).state_dict()
    initial = local_fit_manifest(scenario, state)
    scenario.pipeline.stages["actor"][0].component = ContentHead(
        num_outputs=2, asset_path=str(relocated)
    )
    assert local_fit_manifest(scenario, state) == initial

    relocated.write_bytes(b"different content")
    assert local_fit_manifest(scenario, state)["manifest"] != initial["manifest"]
    relocated.write_bytes(first.read_bytes())
    scenario.pipeline.stages["actor"][0].component = ContentHead(
        num_outputs=2, asset_path=str(relocated), action_setting="velocity"
    )
    assert local_fit_manifest(scenario, state)["manifest"] != initial["manifest"]
    scenario.pipeline.stages["actor"][0].component = ContentHead(
        num_outputs=3, asset_path=str(relocated)
    )
    changed_state = compile(scenario).state_dict()
    assert local_fit_manifest(scenario, changed_state)["manifest"] != initial["manifest"]
    scenario.pipeline.stages["actor"][0].component = ContentHead(
        num_outputs=2, asset_path=str(relocated)
    )
    calibration.write_bytes(b"different calibration")
    assert local_fit_manifest(scenario, state)["manifest"] != initial["manifest"]
    calibration.write_bytes(b"calibration")
    scenario.data.datasets[0].source = SemanticEpisodes(
        root=str(tmp_path / "another"), calibration_path=str(calibration), control_period=0.1
    )
    assert local_fit_manifest(scenario, state)["manifest"] != initial["manifest"]


def test_manifest_keeps_named_content_routing(tmp_path):
    source, relocated = tmp_path / "source", tmp_path / "relocated"
    source.write_bytes(b"identical processor")
    relocated.write_bytes(source.read_bytes())
    scenario = recipe(tmp_path)
    layer = scenario.pipeline.stages["actor"][0]
    component = ContentHead(
        num_outputs=2,
        asset_path=str(source),
        processors={"front": str(source), "wrist": str(source)},
    )
    layer.component = component
    state = compile(scenario).state_dict()
    initial = local_fit_manifest(scenario, state)
    layer.component = component.model_copy(
        update={"processors": {"front": str(relocated), "wrist": str(relocated)}}
    )
    assert local_fit_manifest(scenario, state) == initial
    layer.component = component.model_copy(
        update={"processors": {"wrist": str(relocated), "front": str(relocated)}}
    )
    assert local_fit_manifest(scenario, state)["manifest"] != initial["manifest"]
    relocated.write_bytes(b"other processor")
    layer.component = component.model_copy(
        update={"processors": {"front": str(source), "wrist": str(relocated)}}
    )
    one = local_fit_manifest(scenario, state)["manifest"]
    layer.component = component.model_copy(
        update={"processors": {"front": str(relocated), "wrist": str(source)}}
    )
    assert local_fit_manifest(scenario, state)["manifest"] != one


def test_actor_manifest_binds_declared_data_semantics(tmp_path, monkeypatch):
    interactive, base = _interactive_example()
    offline = recipe(tmp_path, robot=True)
    offline.policy = interactive.policy
    loss = offline.pipeline.stages["loss"][0]
    loss.keys_in = ["action_loc"]
    offline.pipeline.stages = {**interactive.pipeline.stages, "loss": [loss]}
    calibration = tmp_path / "calibration"
    calibration.write_bytes(b"initial")
    offline.data.datasets[0].source = SemanticEpisodes(
        root=str(tmp_path), calibration_path=str(calibration)
    )
    initial = local_fit_manifest(offline, base, state_scope="actor")
    calibration.write_bytes(b"changed")
    assert local_fit_manifest(offline, base, state_scope="actor")["manifest"] != initial["manifest"]
    monkeypatch.setattr(
        SemanticEpisodes, "numeric_policy_semantics", lambda _: {"invalid": object()}
    )
    with pytest.raises(ValueError, match="numeric_policy_semantics"):
        local_fit_manifest(offline, base, state_scope="actor")


def test_bias_only_scope_is_applied_before_optimizer_and_repeats_exactly(tmp_path, monkeypatch):
    args = request(tmp_path)
    initial = args["initial_tensors"]
    scope = tuple(name for name in initial if name.endswith(".bias"))
    assert scope
    manifest = local_fit_manifest(args["trusted_recipe"], initial, trainable_names=scope)
    assert manifest != args["model_manifest"]
    original_optimizer = CompiledPipeline.create_optimizer
    optimizer_scopes = []

    def checked_optimizer(pipeline):
        selected = {name for name, param in pipeline.named_parameters() if param.requires_grad}
        assert selected == set(scope)
        optimizer_scopes.append(selected)
        return original_optimizer(pipeline)

    monkeypatch.setattr(CompiledPipeline, "create_optimizer", checked_optimizer)
    selected_args: dict[str, Any] = {**args, "trainable_names": scope, "model_manifest": manifest}
    result = local_fit(**selected_args)
    repeated = local_fit(**selected_args)
    assert len(optimizer_scopes) == 2
    assert result.train_windows == 8 and result.episodes == 2
    assert result.metrics["optimizer_steps"] == 3
    assert result.metrics["consumed_windows"] == 12
    assert result.provenance["model_manifest"] == manifest
    assert set(result.updated_tensors) == set(initial)
    for name, value in result.updated_tensors.items():
        role = manifest["manifest"]["tensors"][name]["role"]
        assert role == ("trainable_parameter" if name in scope else "frozen_parameter")
        assert torch.equal(value, repeated.updated_tensors[name])
        assert torch.equal(value, initial[name]) == (name not in scope)
        assert value.device.type == "cpu" and not value.requires_grad


def test_manifest_matches_equivalent_trainable_scopes(tmp_path):
    args = request(tmp_path)
    scenario, state = args["trusted_recipe"], args["initial_tensors"]
    assert local_fit_manifest(scenario, state, trainable_names=None) == args["model_manifest"]
    scope = tuple(state)
    explicit = local_fit_manifest(scenario, state, trainable_names=scope)
    assert explicit == args["model_manifest"]
    assert explicit == local_fit_manifest(scenario, state, trainable_names=tuple(reversed(scope)))


@pytest.mark.parametrize("bad", ["empty", "string", "list", "duplicate", "unknown", "type", "glob"])
def test_reject_invalid_scope_before_dataset_build(tmp_path, monkeypatch, bad):
    args = request(tmp_path)
    name = next(iter(args["initial_tensors"]))
    scope: Any = {
        "empty": (),
        "string": name,
        "list": [name],
        "duplicate": (name, name),
        "unknown": ("not_a_parameter",),
        "type": (name, []),
        "glob": ("*.bias",),
    }[bad]
    monkeypatch.setattr(UnitEpisodes, "build", lambda *_: pytest.fail("unauthorized build"))
    with pytest.raises(ValueError, match="scope"):
        local_fit_manifest(args["trusted_recipe"], args["initial_tensors"], trainable_names=scope)
    with pytest.raises(ValueError, match="scope"):
        local_fit(**{**args, "trainable_names": scope})


@pytest.mark.parametrize("bad", ["buffer", "frozen"])
def test_reject_ineligible_tensor_scope_before_dataset_build(tmp_path, monkeypatch, bad):
    args = request(tmp_path)
    name = "unit_buffer" if bad == "buffer" else next(iter(args["initial_tensors"]))

    def ineligible_pipeline(scenario):
        pipeline = compile(scenario)
        if bad == "buffer":
            pipeline.register_buffer(name, torch.zeros(1))
        else:
            pipeline.get_parameter(name).requires_grad_(False)
        return pipeline

    if bad == "buffer":
        args["initial_tensors"][name] = torch.zeros(1)
    args["trainable_names"] = (name,)
    module = importlib.import_module("nexuml.training.local_fit")
    monkeypatch.setattr(module, "compile", ineligible_pipeline)
    monkeypatch.setattr(UnitEpisodes, "build", lambda *_: pytest.fail("unauthorized build"))
    with pytest.raises(ValueError, match="originally trainable parameter"):
        local_fit(**args)


def test_reject_scope_manifest_mismatch_before_dataset_build(tmp_path, monkeypatch):
    args = request(tmp_path)
    scope = tuple(name for name in args["initial_tensors"] if name.endswith(".bias"))
    args["model_manifest"] = local_fit_manifest(
        args["trusted_recipe"], args["initial_tensors"], trainable_names=scope
    )
    monkeypatch.setattr(UnitEpisodes, "build", lambda *_: pytest.fail("unauthorized build"))
    with pytest.raises(ValueError, match="manifest"):
        local_fit(**args)


@pytest.mark.parametrize(
    "device", [None, 0, "auto", "cpu:0", "cuda", "gpu", "mps", "cuda:-1", "cuda:0,1", "cuda:01"]
)
def test_reject_ambiguous_or_unsupported_device_before_dataset_build(tmp_path, monkeypatch, device):
    args = request(tmp_path)
    monkeypatch.setattr(UnitEpisodes, "build", lambda *_: pytest.fail("unauthorized build"))
    monkeypatch.setattr(
        torch.cuda, "is_available", lambda: pytest.fail("ambiguous device must not query CUDA")
    )
    with pytest.raises(ValueError, match="device"):
        local_fit(**{**args, "device": device})


@pytest.mark.parametrize("available,count,device", [(False, 0, "cuda:0"), (True, 1, "cuda:1")])
def test_reject_unavailable_device_before_dataset_build(
    tmp_path, monkeypatch, available, count, device
):
    args = request(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)
    monkeypatch.setattr(UnitEpisodes, "build", lambda *_: pytest.fail("unauthorized build"))
    with pytest.raises(ValueError, match="not available"):
        local_fit(**{**args, "device": device})


def test_episode_receipt_describes_physical_contract_once_without_changing_hash(
    tmp_path, monkeypatch
):
    from nexuml.training.local_fit import _episode_receipt

    scenario = recipe(tmp_path, robot=True)
    dataset = UnitDataset(scenario.data.datasets[0].source)
    expected = _episode_receipt(dataset, scenario)
    original_describe = IsaacLabEnvironment.describe
    calls = []

    def counted_describe(environment):
        calls.append(environment)
        return original_describe(environment)

    monkeypatch.setattr(IsaacLabEnvironment, "describe", counted_describe)
    assert _episode_receipt(dataset, scenario) == expected
    assert len(calls) == 1


def test_repeated_fit_revalidates_changed_private_windows(tmp_path, monkeypatch):
    args = request(tmp_path)
    local_fit(**args)
    original_getitem = UnitDataset.__getitem__

    def changed_window(dataset, index):
        x, y = original_getitem(dataset, index)
        y["action"][0] = float("nan")
        return x, y

    monkeypatch.setattr(UnitDataset, "__getitem__", changed_window)
    monkeypatch.setattr(
        "nexuml.training.lightning.NexuSession.fit", lambda *_: pytest.fail("fit called")
    )
    with pytest.raises(ValueError, match="finite"):
        local_fit(**args)


def test_reject_changes_outside_selected_scope(tmp_path, monkeypatch):
    from nexuml.training.lightning import NexuSession

    args = request(tmp_path)
    scope = tuple(name for name in args["initial_tensors"] if name.endswith(".bias"))
    frozen = next(name for name in args["initial_tensors"] if name not in scope)
    args["trainable_names"] = scope
    args["model_manifest"] = local_fit_manifest(
        args["trusted_recipe"], args["initial_tensors"], trainable_names=scope
    )
    original_fit = NexuSession.fit

    def changed_frozen(session):
        result = original_fit(session)
        with torch.no_grad():
            session.pipeline.get_parameter(frozen).add_(1)
        return result

    monkeypatch.setattr(NexuSession, "fit", changed_frozen)
    with pytest.raises(ValueError, match="outside the shared trainable scope"):
        local_fit(**args)


@pytest.mark.requires_gpu
def test_explicit_single_cuda_fit_updates_on_gpu_and_returns_cpu_tensors(tmp_path, monkeypatch):
    from nexuml.training.lightning import NexuSession
    from nexuml.training.local_fit import _hash

    args = request(tmp_path)
    steps = []
    config_hashes = []
    original_optimizer = CompiledPipeline.create_optimizer
    original_fit = NexuSession.fit

    def checked_step(optimizer, step_args, step_kwargs):
        parameters = [param for group in optimizer.param_groups for param in group["params"]]
        assert parameters and all(param.device == torch.device("cuda:0") for param in parameters)
        gradients = [param.grad for param in parameters if param.grad is not None]
        assert gradients and all(grad.device == torch.device("cuda:0") for grad in gradients)
        steps.append(1)

    def checked_optimizer(pipeline):
        optimizer = original_optimizer(pipeline)
        optimizer.register_step_post_hook(checked_step)
        return optimizer

    def checked_fit(session):
        training = session.scenario.training
        assert training.accelerator == session.accelerator == "gpu"
        assert training.devices == session.devices == "0,"
        assert training.precision == "32-true" and training.deterministic
        config_hashes.append(_hash(lower_model(training)))
        return original_fit(session)

    monkeypatch.setattr(CompiledPipeline, "create_optimizer", checked_optimizer)
    monkeypatch.setattr(NexuSession, "fit", checked_fit)
    args["device"] = "cuda:0"
    result = local_fit(**args)
    assert len(steps) == result.metrics["optimizer_steps"] == 3
    assert result.provenance["fit_config_hash"] == config_hashes[0]
    assert result.provenance["model_manifest"] == args["model_manifest"]
    assert result.train_windows == 8 and result.episodes == 2
    for name, value in result.updated_tensors.items():
        assert value.device.type == "cpu" and not value.requires_grad
        assert not torch.equal(value, args["initial_tensors"][name])
