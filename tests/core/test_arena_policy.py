"""Hermetic Arena policy protocol checks with a synthetic physical contract."""

import json
import random
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from tensordict import TensorDict
from torch import nn

from nexuml.core.compiler import compile, compile_context_from_interaction, compile_pipeline
from nexuml.core.config import ResolvedConfig
from nexuml.core.policy import CompiledPolicy
from nexuml.core.torch_adapter import nn_module
from nexuml.core.types import (
    ActionChunkSpec,
    FactorySpec,
    LayerSpec,
    PipelineSpec,
    PolicyEvaluationSpec,
    PolicySpec,
    ProcessEvaluationSpec,
    SensorProcessingContract,
    TensorFieldContract,
)
from nexuml.evaluation.policy import evaluate_policy
from nexuml.evaluation import _process
from nexuml.training import NexuSession
from nexuml.training.local_fit import _state_hash
from nexuml_library.action_adapters.adapters import DirectActionAdapter
from nexuml_library.evaluation import arena
from nexuml_library.evaluation.arena import ArenaPolicy, run_arena_condition
from nexuml_library.layers.processing.sensor_history import SensorHistoryProcessor
from nexuml_library.scenarios.reinforcement.gymnasium import cartpole_ppo
from physical_fixture import physical_ppo


@pytest.fixture
def sample():
    scenario = physical_ppo()
    definition = scenario.interaction.environment
    contract = definition.describe()
    policy = CompiledPolicy.from_pipeline(compile(scenario), contract).eval()
    return policy, contract, definition.bindings


def native(num_envs=1, period=1 / 30):
    return SimpleNamespace(
        unwrapped=SimpleNamespace(
            num_envs=num_envs,
            step_dt=period,
            single_action_space=SimpleNamespace(shape=(5,), dtype="float32"),
            device="cpu",
        )
    )


def test_arena_bridge_decodes_the_synthetic_policy_without_remapping(sample):
    policy, contract, bindings = sample
    observations = torch.linspace(-0.35, 0.35, 30).reshape(2, 15)
    action_field = contract.actions["action"].model_copy(update={"description": "synthetic arm"})
    batch_contract = contract.model_copy(
        update={"num_envs": 2, "actions": {"action": action_field}}
    )
    adapter = ArenaPolicy(policy, batch_contract, bindings, deterministic=True)
    expected = policy(TensorDict({"observation": observations}, batch_size=[2]))["action"]
    action = adapter.get_action(native(2), {"policy": observations})
    assert action.shape == (2, 5)
    assert torch.equal(action, expected)
    assert len(adapter.action_ms) == 1 and adapter.action_ms[0] >= 0


def test_arena_watch_rejects_conflicting_outputs_before_native_launch(sample):
    policy, contract, bindings = sample
    scenario = physical_ppo()
    suite = arena.ArenaBenchmarkEnvironment(
        suite="synthetic",
        revision="1",
        contract=contract,
        bindings=bindings,
        factory=FactorySpec.from_factory(native),
        conditions={"start": 13},
    )
    scenario.interaction.evaluation_environment = suite.model_copy(update={"kit_viewer": True})
    scenario.policy_evaluation = PolicyEvaluationSpec(episodes=1)
    with pytest.raises(ValueError, match="Kit viewer"):
        evaluate_policy(policy, scenario, spectator_port=8081)
    scenario.interaction.evaluation_environment = suite
    scenario.policy_evaluation.video.enabled = True
    with pytest.raises(ValueError, match="generic replay video"):
        evaluate_policy(policy, scenario, spectator_port=8081)


def assessment(*, suite: str = "development"):
    scenario = physical_ppo()
    play = scenario.interaction.environment
    scenario.interaction.evaluation_environment = arena.ArenaBenchmarkEnvironment(
        suite=suite,
        revision="1",
        contract=play.describe(),
        bindings=play.bindings,
        factory=FactorySpec.from_factory(cartpole_ppo),
        conditions={"right": 41, "left": 35},
    )
    scenario.policy_evaluation = PolicyEvaluationSpec(episodes=2)
    return scenario


def test_snapshot_identity_binds_source_selection_and_order(tmp_path):
    source = "from test_arena_policy import assessment as scenario\n"
    first, second = tmp_path / "first", tmp_path / "second"
    for root in (first, second):
        root.mkdir()
        (root / "evaluation.py").write_text(source)

    def bind(root, suite):
        return NexuSession.from_file(
            "evaluation.py", project_root=root, parameters={"suite": suite}
        )

    evaluator = bind(first, "development")
    digest = evaluator.policy_evaluation_identity()
    assert bind(second, "development").policy_evaluation_identity() == digest
    assert bind(first, "validation").policy_evaluation_identity() != digest
    (second / "evaluation.py").write_text(source + "# New source revision.\n")
    assert bind(second, "development").policy_evaluation_identity() != digest
    conditions = evaluator.scenario.interaction.evaluation_environment.conditions
    conditions.clear()
    conditions.update({"left": 35, "right": 41})
    assert evaluator.policy_evaluation_identity() != digest


@pytest.mark.parametrize(
    "problem, expected",
    [
        ("identity", "identity differs"),
        ("play", "physical system identity"),
        ("scoring", "physical system identity"),
        ("snapshot", "approved base"),
        ("seed", "declared sampling and seeds"),
        ("task", "owns its evaluation budget, seeds and tasks"),
        ("budget", "owns its evaluation budget, seeds and tasks"),
    ],
)
def test_independent_snapshot_rejects_unapproved_inputs_before_preparing(
    monkeypatch, problem, expected
):
    def forbidden(*args, **kwargs):
        pytest.fail("The invalid snapshot reached evaluation preparation")

    monkeypatch.setattr(_process, "prepare_snapshot", forbidden)
    monkeypatch.setattr(arena.ArenaBenchmarkEnvironment, "job_scope", forbidden)
    learner = NexuSession(physical_ppo())
    start = learner.describe().start
    evaluator = assessment()
    if problem in ("play", "scoring"):
        field = "environment" if problem == "play" else "evaluation_environment"
        definition = getattr(evaluator.interaction, field)
        contract = definition.describe()
        physical = contract.physical.model_copy(update={"calibration_id": "other calibration"})
        invalid = contract.model_copy(update={"physical": physical})
        setattr(evaluator.interaction, field, definition.model_copy(update={"contract": invalid}))
    if problem == "snapshot":
        name, tensor = next(iter(start.tensors.items()))
        start = replace(start, tensors={**start.tensors, name: tensor + 1})
    identity: str | None = NexuSession(evaluator).policy_evaluation_identity()
    if problem == "identity":
        identity = "0" * 64
    elif problem in ("seed", "task", "budget"):
        identity = None
    with pytest.raises(ValueError, match=expected):
        learner.evaluate_snapshot(
            start,
            evaluation=evaluator,
            expected_evaluation_sha256=identity,
            seed=42 if problem == "seed" else None,
            scene_task="left" if problem == "task" else None,
            request=PolicyEvaluationSpec(episodes=4) if problem == "budget" else None,
        )


@pytest.mark.parametrize("changed", [None, "conditions", "factory", "receipt", "timeout"])
def test_independent_snapshot_worker_verifies_the_actor_and_frozen_suite(
    monkeypatch, tmp_path, changed
):
    learner = NexuSession(physical_ppo())
    original = learner.describe().start
    name, tensor = next(iter(original.tensors.items()))
    start = original.with_tensors({**original.tensors, name: tensor + 1})
    accepted_digest = start.manifest["base"]["tensor_sha256"]
    file = tmp_path / "evaluation.py"
    file.write_text("from test_arena_policy import assessment as scenario\n")
    evaluator = NexuSession.from_file(file.name, project_root=tmp_path)
    if changed == "timeout":
        policy_evaluation = evaluator.scenario.policy_evaluation
        assert policy_evaluation is not None
        policy_evaluation.process = ProcessEvaluationSpec(timeout_s=0.01)
    evaluator.scenario.run_dir = str(tmp_path / "private-owner-root")
    expected = evaluator.policy_evaluation_identity()
    launch = subprocess.Popen
    reached = tmp_path / "job-entered"
    worker_logs = []
    workers = []

    def verify_child(args, *pos, **kwargs):
        assert args[1:3] == ["-m", _process.__name__]
        assert args[-2:] == [expected, evaluator._source_sha256]
        if changed == "conditions":
            path = Path(args[3]) / "evaluation.yaml"
            altered = ResolvedConfig.load(path)
            assert altered.interaction is not None
            environment = altered.interaction.evaluation_environment
            assert isinstance(environment, arena.ArenaBenchmarkEnvironment)
            environment.conditions["right"] = 42
            altered.save(path)
        script = f"""
import runpy
import sys
from pathlib import Path
from nexuml.training.local_fit import _state_hash
from nexuml_library.evaluation.arena import ArenaBenchmarkEnvironment

if {changed == "factory"!r}:
    from nexuml_library.scenarios.reinforcement import gymnasium
    original = Path(gymnasium.__file__)
    alternate = Path({str(tmp_path)!r}) / "alternate_factory.py"
    alternate.write_bytes(original.read_bytes() + b'\\n# Different installed source.\\n')
    gymnasium.__file__ = str(alternate)

job_scope = ArenaBenchmarkEnvironment.job_scope

def observe_job_scope(self):
    Path({str(reached)!r}).touch()
    return job_scope(self)

def benchmark(self, actor, spec, **options):
    assert _state_hash(actor.state_dict()) == {accepted_digest!r}
    assert list(self.conditions.items()) == [('right', 41), ('left', 35)]
    assert spec.episodes == 2 and spec.seed is None
    assert not options
    return {{'eval/rl/episodes': float(len(self.conditions))}}, {{'private': {str(tmp_path)!r}}}

ArenaBenchmarkEnvironment.run_benchmark = benchmark
ArenaBenchmarkEnvironment.job_scope = observe_job_scope
runpy.run_module(sys.argv.pop(1), run_name='__main__')
"""
        worker = launch([args[0], "-B", "-c", script, *args[2:]], *pos, **kwargs)
        workers.append(worker)
        return worker

    read_result = _process._read_result
    receipts = []

    def observe(*args, **kwargs):
        try:
            receipt = read_result(*args, **kwargs)
        except RuntimeError:
            log = args[2]
            log.seek(0)
            worker_logs.append(log.read().decode())
            raise
        receipts.append(receipt)
        if changed == "receipt":
            return {**receipt, "evaluation_sha256": "0" * 64}
        return receipt

    def no_training(*args, **kwargs):
        pytest.fail("Independent evaluation entered training")

    monkeypatch.setattr(subprocess, "Popen", verify_child)
    monkeypatch.setattr(_process, "_read_result", observe)
    monkeypatch.setattr(NexuSession, "build_runtime", no_training)
    random_state, torch_state = random.getstate(), torch.random.get_rng_state()

    def evaluate():
        return learner.evaluate_snapshot(
            start, evaluation=evaluator, expected_evaluation_sha256=expected
        )

    if changed in ("conditions", "factory"):
        with pytest.raises(RuntimeError, match="without a result") as error:
            evaluate()
        assert str(tmp_path) not in str(error.value)
        assert "Worker policy evaluation identity differs" in worker_logs[0]
        assert not receipts and not reached.exists()
    elif changed == "timeout":
        with pytest.raises(RuntimeError, match="exceeded 0.01 s") as error:
            evaluate()
        assert str(tmp_path) not in str(error.value)
        assert not receipts and not reached.exists()
    else:
        if changed == "receipt":
            with pytest.raises(RuntimeError, match="unrelated evaluator provenance"):
                evaluate()
        else:
            measured = evaluate()
            assert measured.metrics == {"eval/rl/episodes": 2.0}
            assert measured.provenance == {
                "base": {"tensor_sha256": accepted_digest},
                "evaluation_sha256": expected,
            }
        (receipt,) = receipts
        assert receipt["evaluation_sha256"] == expected
        assert "episode_report" not in receipt and str(tmp_path) not in json.dumps(receipt)
    assert len(workers) == 1 and workers[0].poll() is not None
    assert _state_hash(start.tensors) == accepted_digest
    assert learner.describe().start.manifest == original.manifest
    policy_evaluation = learner.scenario.policy_evaluation
    assert policy_evaluation is not None and policy_evaluation.episodes == 0
    assert random.getstate() == random_state and torch.equal(
        torch.random.get_rng_state(), torch_state
    )


@pytest.mark.parametrize(
    "override",
    [
        "suite=benchmark",
        "revision=2",
        'conditions={"other":32}',
        "conditions.development-13=32",
        "factory.kwargs.perturbation=control",
    ],
)
def test_cli_cannot_override_arena_suite_identity(sample, tmp_path, override):
    from typer.testing import CliRunner

    from nexuml.cli.main import app
    from nexuml.core.export import export_package

    policy, contract, bindings = sample
    scenario = physical_ppo()
    scenario.interaction.evaluation_environment = arena.ArenaBenchmarkEnvironment(
        suite="development",
        revision="1",
        contract=contract,
        bindings=bindings,
        factory=FactorySpec.from_factory(native),
        conditions={"development-13": 13},
    )
    scenario.policy_evaluation = PolicyEvaluationSpec(episodes=1)
    config = tmp_path / "score.yaml"
    config.write_text(ResolvedConfig.from_scenario(scenario).to_yaml())
    package = export_package(policy, tmp_path / "policy")
    result = CliRunner().invoke(
        app,
        [
            "evaluate",
            str(package),
            "--config",
            str(config),
            "-O",
            f"interaction.evaluation_environment.{override}",
        ],
    )
    assert result.exit_code != 0 and "Field is frozen" in result.output


def test_arena_suite_timing_and_uncertainty():
    rows = [{"success": i < 45, "episode_length": 2} for i in range(50)]
    metrics = arena._suite_metrics(rows, list(reversed(range(1, 101))), 4)
    assert metrics["eval/rl/steps_per_second"] == 25
    assert metrics["eval/rl/action_p95_ms"] == 95
    assert metrics["eval/rl/action_p99_ms"] == 99
    assert metrics["eval/rl/success_wilson95_low"] == pytest.approx(0.7864, abs=1e-4)
    assert metrics["eval/rl/success_wilson95_high"] == pytest.approx(0.9565, abs=1e-4)
    declared = assessment().interaction.evaluation_environment.evaluation_metric_keys()
    assert declared == metrics.keys() | {"eval/rl/peak_torch_cuda_bytes", "eval/rl/wall_seconds"}
    assert {"eval/rl/return_mean", "eval/rl/truncated"}.isdisjoint(declared)
    assert arena._suite_metrics(rows[-3:], [1], 1)["eval/rl/success_wilson95_low"] == 0
    assert arena._suite_metrics(rows[:3], [1], 1)["eval/rl/success_wilson95_high"] == 1


@pytest.mark.parametrize("mismatch", ["joints", "mode", "period", "processing", "observation"])
def test_arena_bridge_rejects_equal_width_but_different_semantics(sample, mismatch):
    policy, contract, bindings = sample
    action = contract.actions["action"]
    observation = contract.observations["observation"]
    if mismatch == "joints":
        assert action.physical is not None
        action = action.model_copy(
            update={
                "physical": action.physical.model_copy(
                    update={"joints": action.physical.joints[::-1]}
                )
            }
        )
    if mismatch == "mode":
        assert action.physical is not None
        action = action.model_copy(
            update={
                "physical": action.physical.model_copy(update={"control_mode": "relative_position"})
            }
        )
    if mismatch == "period":
        contract = contract.model_copy(update={"control_period_s": 1 / 60})
        action = action.model_copy(update={"rate_hz": 60.0})
    if mismatch == "observation":
        observation = observation.model_copy(update={"description": "reordered arm state"})
    if mismatch == "processing":
        bindings = bindings.model_copy(update={"processing": "raw"})
    contract = contract.model_copy(
        update={"actions": {"action": action}, "observations": {"observation": observation}}
    )
    with pytest.raises(ValueError, match="Evaluation|Arena"):
        ArenaPolicy(policy, contract, bindings, deterministic=True)


def test_arena_bridge_rejects_wrong_native_clock_and_missing_tensors(sample):
    policy, contract, bindings = sample
    adapter = ArenaPolicy(policy, contract, bindings, deterministic=True)
    with pytest.raises(ValueError, match="control period"):
        adapter.get_action(native(period=1 / 60), {"policy": torch.zeros(1, 15)})
    with pytest.raises(ValueError, match="missing binding"):
        adapter.get_action(native(), {})
    with pytest.raises(ValueError, match="declared tensor"):
        adapter.get_action(native(), {"policy": torch.zeros(15)})


def test_arena_bridge_resets_only_the_streams_requested_by_arena(sample):
    _, contract, bindings = sample

    class Stateful:
        processor = object()
        stateful = True

        def __init__(self):
            self.contract = contract

        def initialize_state(self, batch, *, device):
            return TensorDict({"counter": torch.zeros(batch, device=device)}, batch_size=batch)

        def step(self, observation, state, *, deterministic):
            assert not deterministic
            counter = state["counter"] + 1
            return (
                TensorDict({"action": counter[:, None].expand(-1, 5)}, batch_size=[2]),
                TensorDict({"counter": counter}, batch_size=[2], device=state.device),
            )

        def reset_state(self, state, mask):
            assert torch.equal(mask, torch.tensor([False, True]))
            return state.masked_fill(mask, 0)

    adapter = ArenaPolicy(
        cast(CompiledPolicy, Stateful()),
        contract.model_copy(update={"num_envs": 2}),
        bindings.model_copy(update={"processing": "raw"}),
        deterministic=False,
    )
    obs = {"policy": torch.zeros(2, 15)}
    assert torch.equal(adapter.get_action(native(2), obs)[:, 0], torch.tensor([1.0, 1.0]))
    adapter.reset(env_ids=torch.tensor([1]))
    assert torch.equal(adapter.get_action(native(2), obs)[:, 0], torch.tensor([2.0, 1.0]))
    adapter.reset()
    assert torch.equal(adapter.get_action(native(2), obs)[:, 0], torch.tensor([1.0, 1.0]))


def test_arena_bridge_feeds_raw_sensor_history_and_resets_pending_actions(sample):
    _, contract, bindings = sample
    observation = TensorFieldContract(
        shape=(10,),
        dtype="float32",
        sensor=SensorProcessingContract(
            owner="package",
            raw_shape=(5,),
            raw_dtype="uint8",
            raw_layout="vector",
            units="normalized",
            scale=0.25,
            history_length=2,
            initialization="zeros",
        ),
    )
    contract = contract.model_copy(update={"observations": {"observation": observation}})
    policy_spec = PolicySpec(
        action_adapter=DirectActionAdapter(source_key="chunk"),
        processor=SensorHistoryProcessor(),
        action_chunk=ActionChunkSpec(output_key="chunk", horizon=2, replan_stride=2),
    )
    pipeline_spec = PipelineSpec(
        stages={
            "model": [
                LayerSpec(
                    component=nn_module(nn.Unflatten, dim=-1, unflattened_size=(2, 5)),
                    keys_in=["observation"],
                    keys_out=["chunk"],
                )
            ]
        }
    )
    config = ResolvedConfig.from_scenario(physical_ppo()).model_copy(
        update={"pipeline": pipeline_spec, "policy": policy_spec}
    )
    pipeline = compile_pipeline(
        pipeline_spec, context=compile_context_from_interaction(contract), resolved_config=config
    )
    policy = CompiledPolicy.from_pipeline(pipeline, contract).eval()
    bridge = ArenaPolicy(
        policy,
        contract.model_copy(update={"num_envs": 2}),
        bindings.model_copy(update={"processing": "raw"}),
        deterministic=True,
    )
    with pytest.raises(ValueError, match="declared tensor"):
        bridge.get_action(native(2), {"policy": torch.zeros(2, 10)})

    def step(raw, expected):
        readings = torch.tensor(raw, dtype=torch.uint8)[:, None].expand(-1, 5)
        actions = bridge.get_action(native(2), {"policy": readings})
        torch.testing.assert_close(actions, torch.tensor(expected)[:, None].expand(-1, 5))

    step((1, 2), (0.0, 0.0))
    bridge.reset(env_ids=torch.tensor([0]))
    step((3, 4), (0.0, 0.5))
    step((2, 3), (0.75, 1.0))
    step((1, 2), (0.5, 0.75))


def _goal_policy(sample, *, horizon=2, **schedule):
    _, contract, _ = sample
    contract = contract.model_copy(
        update={
            "observations": {"goal": TensorFieldContract(shape=(horizon * 5,), dtype="float32")}
        }
    )
    spec = PolicySpec(
        action_adapter=DirectActionAdapter(source_key="chunk"),
        action_chunk=ActionChunkSpec(
            output_key="chunk", horizon=horizon, replan_on_change="goal", **schedule
        ),
    )
    stages = PipelineSpec(
        stages={
            "model": [
                LayerSpec(
                    component=nn_module(nn.Unflatten, dim=-1, unflattened_size=(horizon, 5)),
                    keys_in=["goal"],
                    keys_out=["chunk"],
                )
            ]
        }
    )
    config = ResolvedConfig.from_scenario(physical_ppo()).model_copy(
        update={"pipeline": stages, "policy": spec}
    )
    pipeline = compile_pipeline(
        stages, context=compile_context_from_interaction(contract), resolved_config=config
    )
    return CompiledPolicy.from_pipeline(pipeline, contract).eval()


def test_chunk_context_change_interrupts_only_the_affected_queue(sample):
    policy = _goal_policy(sample, replan_stride=2)
    goal = torch.zeros(2, 10)
    goal[:, 5:] = 0.5
    obs = TensorDict({"goal": goal}, batch_size=(2,))
    _, state = policy.step(obs, policy.initialize_state((2,)))
    goal[1, 0] = 0.75
    actions, updated = policy.step(obs, state)
    assert actions["action"][:, 0].tolist() == [0.5, 0.75]
    assert updated["cursor"].tolist() == [2, 1]
    assert state["context"][1, 0] == 0


def test_chunk_overlap_excludes_discrete_tail_and_clears_on_reset_or_context_change(sample):
    with pytest.raises(ValueError, match="full stride"):
        _goal_policy(sample, replan_stride=2, blend_prefix=4)
    with pytest.raises(ValueError, match="prefix within"):
        _goal_policy(sample, replan_stride=1, blend_prefix=6)
    policy = _goal_policy(sample, replan_stride=1, blend_prefix=4)
    goal = torch.zeros(3, 10)
    goal[:, 5:] = 0.5
    obs = TensorDict({"goal": goal}, batch_size=(3,))
    first, state = policy.step(obs, policy.initialize_state((3,)))
    assert not first["action"].any()
    reset = policy.reset_state(state, torch.tensor([False, True, False]))
    goal[2, :5] = 0.75
    second, _ = policy.step(obs, reset)
    assert second["action"].tolist() == [[0.25] * 4 + [0.0], [0.0] * 5, [0.75] * 5]
    assert state["has_overlap"].all()


@pytest.mark.parametrize("horizon", [1, 2])
def test_slow_absolute_reference_is_held_for_fast_ticks_and_expires(sample, horizon):
    source, contract, bindings = sample
    reference_ms, controller_ms = 40, 10
    field = contract.actions["action"].model_copy(update={"rate_hz": 1000 / reference_ms})
    contract = contract.model_copy(
        update={"actions": {"action": field}, "control_period_s": reference_ms / 1000}
    )
    policy = _goal_policy((source, contract, bindings), horizon=horizon, replan_stride=horizon)
    bindings = bindings.model_copy(update={"observations": {"goal": ("policy",)}})
    reference = ArenaPolicy(policy, policy.contract, bindings, deterministic=True)
    native_reference = native(period=reference_ms / 1000)
    wrong_field = field.model_copy(update={"mapping_id": "relative-target"})
    with pytest.raises(ValueError, match="action"):
        ArenaPolicy(
            policy,
            policy.contract.model_copy(update={"actions": {"action": wrong_field}}),
            bindings,
            deterministic=True,
        )

    commands = []
    target = None

    def publish(observed_at, first, second):
        nonlocal target
        goal = torch.tensor([[first] * 5 + [second] * (5 * (horizon - 1))])
        target = (observed_at, reference.get_action(native_reference, {"policy": goal}))

    def control(now):
        # The deterministic controller holds one absolute setpoint. Its deadline
        # starts at observation time, so late inference cannot refresh an old input.
        if target is None:
            raise ValueError("Missing controller reference")
        observed_at, command = target
        if not 0 <= now - observed_at < reference_ms:
            raise ValueError("Stale controller reference")
        commands.append((now, command[0, 0].item()))

    publish(0, 0.25, 0.5)
    for now in range(0, reference_ms, controller_ms):
        control(now)
    publish(40, 0.25, 0.5)
    for now in range(40, 80, controller_ms):
        control(now)
    assert commands == [(now, 0.25) for now in range(0, 40, 10)] + [
        (now, 0.5 if horizon == 2 else 0.25) for now in range(40, 80, 10)
    ]
    assert len(reference.action_ms) == 2
    publish(70, 0.75, 0.875)
    with pytest.raises(ValueError, match="Stale"):
        control(110)
    assert len(commands) == 8

    reference.reset()
    target = None
    with pytest.raises(ValueError, match="Missing"):
        control(120)
    publish(120, 0.75, 0.875)
    control(120)
    assert commands[-1] == (120, 0.75)


def test_runtime_identity_records_versions_without_admission_or_optional_curobo(monkeypatch):
    versions = {
        "isaaclab-arena": "0.4.1",
        "isaaclab": "3.0.2",
        "nvidia-curobo": "0.9.0",
        "isaacsim": "6.2.1.0",
    }
    monkeypatch.setattr(arena, "version", versions.__getitem__)
    monkeypatch.setattr(arena, "_source_revision", lambda p: "git-id" if p == "isaaclab" else None)
    assert arena._runtime_identity() == {
        "arena": {"version": "0.4.1", "revision": None},
        "isaac_lab": {"version": "3.0.2", "revision": "git-id"},
        "curobo": {"version": "0.9.0", "revision": None},
        "isaac_sim": {"version": "6.2.1.0", "revision": None},
    }
    versions["isaaclab"] = "2.3.0"

    def optional_version(package):
        if package in ("nvidia-curobo", "isaacsim"):
            raise arena.PackageNotFoundError(package)
        return versions[package]

    monkeypatch.setattr(arena, "version", optional_version)
    identity = arena._runtime_identity()
    assert identity["isaac_lab"]["version"] == "2.3.0"
    assert identity["curobo"] == {"version": None, "revision": None}
    assert identity["isaac_sim"] == {"version": None, "revision": None}


@pytest.mark.parametrize("records", ["valid", "duplicate", "unknown_success", "missing"])
def test_arena_condition_uses_native_runner_and_rejects_incomplete_results(
    monkeypatch, sample, tmp_path, records
):
    policy, contract, bindings = sample
    policy.train()
    bridge = ArenaPolicy(policy, contract, bindings, deterministic=True)
    env = native()
    env.unwrapped.cfg = SimpleNamespace(seed=13)
    recorder = env.unwrapped.episode_recorder = SimpleNamespace()
    recorder.set_job_name = lambda name: setattr(recorder, "name", name)
    recorder.set_output_path = lambda path: setattr(recorder, "path", path)
    calls = []

    def rollout(environment, adapter, *, num_steps, num_episodes):
        assert environment is env and adapter is bridge
        assert num_steps is None and num_episodes == 2
        assert not policy.training and torch.is_inference_mode_enabled()
        adapter.reset()
        assert adapter.get_action(environment, {"policy": torch.zeros(1, 15)}).shape == (1, 5)
        row = dict(job_name=recorder.name, env_id=0, seed=13, episode_length=120)
        rows = [
            {**row, "episode_in_env": 0, "success": True},
            {**row, "episode_in_env": 1, "success": False, "variations": {"target": "left"}},
        ]
        if records == "missing":
            rows.pop()
        elif records == "duplicate":
            rows[1]["episode_in_env"] = 0
        elif records == "unknown_success":
            rows[1]["success"] = None
        recorder.path.write_text("\n".join(json.dumps(value) for value in rows))
        calls.append(rows)

    monkeypatch.setitem(
        sys.modules,
        "isaaclab_arena.evaluation.policy_runner",
        SimpleNamespace(rollout_policy=rollout),
    )
    monkeypatch.setitem(
        sys.modules,
        "isaaclab_arena.recording.episode_results",
        SimpleNamespace(
            read_episode_records=lambda p: [json.loads(s) for s in p.read_text().splitlines()]
        ),
    )

    def run():
        return run_arena_condition(
            env, bridge, condition="held-out", seed=13, episodes=2, output=tmp_path / "attempt"
        )

    if records == "valid":
        assert run() == calls[0]
    else:
        with pytest.raises(ValueError, match="Arena (returned|completed)"):
            run()
    assert policy.training and bridge.state is None
    with pytest.raises(FileExistsError):
        run()
