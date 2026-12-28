"""Fresh environment-based policy evaluation, independent of any training engine."""

from collections import deque
from collections.abc import Callable, Mapping
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from typing import TypedDict

import numpy as np
import torch

from nexuml.core.components import (
    BenchmarkEnvironmentDefinition,
    EnvironmentBuildContext,
    EnvironmentDefinition,
)
from nexuml.core.policy import CompiledPolicy
from nexuml.core.config import ResolvedConfig
from nexuml.core.pipeline import CompiledPipeline
from nexuml.core.serialization import lower_component, lower_model
from nexuml.core.types import (
    FactorySpec,
    InteractionContract,
    PolicyEvaluationSpec,
    ReinforcementLearningSpec,
    ScenarioSpec,
    TrainingSpec,
)
from nexuml.interaction.media import capture_rgb


class _BenchmarkOptions(TypedDict, total=False):
    spectator_port: int
    artifact_sink: Callable[[Path, str], None]


@contextmanager
def _evaluation_state(policy, seed, *, cuda_devices=()):
    modes = [(module, module.training) for module in policy.modules()]
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = sorted(
        {
            tensor.device.index or 0
            for tensor in (*policy.parameters(), *policy.buffers())
            if tensor.is_cuda
        }
        | set(cuda_devices)
    )
    try:
        with torch.random.fork_rng(devices=devices):
            if seed is not None:
                random.seed(seed)
                np.random.seed(seed % (2**32))
                # Do not initialize or reseed unrelated visible accelerators.
                torch.random.default_generator.manual_seed(seed)
                for device in devices:
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(seed)
            policy.eval()
            with torch.inference_mode():
                yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        for module, training in modes:
            module.training = training


def _validate_evaluation_contract(policy_contract, actual, *, num_envs=1):
    # Inference archives own isolated model classes and may predate optional metadata.
    policy_contract = InteractionContract.model_validate(lower_model(policy_contract))
    actual = InteractionContract.model_validate(lower_model(actual))
    if actual.num_envs != num_envs:
        if num_envs != 1:
            raise ValueError("Runtime environment count differs from the requested count")
        raise ValueError("Evaluation requires a single unbatched environment")
    if actual.action_space != policy_contract.action_space:
        raise ValueError("Evaluation action-space semantics do not match the policy")
    if actual.control_period_s != policy_contract.control_period_s:
        raise ValueError("Evaluation control period does not match the policy")
    if policy_contract.physical is not None:
        provenance_fields = {"asset_source", "asset_id"}
        if actual.physical is None or actual.physical.model_dump(
            exclude=provenance_fields
        ) != policy_contract.physical.model_dump(exclude=provenance_fields):
            raise ValueError("Evaluation physical system identity does not match the policy")
    if (
        list(actual.groups) != list(policy_contract.groups)
        or actual.team_reward != policy_contract.team_reward
    ):
        raise ValueError("Evaluation fixed groups, order or team reward semantics differ")
    for key, expected in policy_contract.groups.items():
        found = actual.groups[key]
        if found.agents != expected.agents or found.action_space != expected.action_space:
            raise ValueError(f"Evaluation group {key!r} agents, order or action space differ")
        _validate_actor_fields(expected, found, exact=True)
    _validate_actor_fields(policy_contract, actual)


def _validate_actor_fields(policy, actual, *, exact=False):
    for role in ("observations", "actions"):
        expected_fields = getattr(policy, role)
        actual_fields = getattr(actual, role)
        if (role == "actions" or exact) and actual_fields.keys() != expected_fields.keys():
            raise ValueError(f"Evaluation {role} keys do not match the policy")
        for key, expected in expected_fields.items():
            found = actual_fields.get(key)
            fields = ("shape", "dtype", "modality", "num_values", "mapping_id")
            for name in ("low", "high", "rate_hz", "physical", "axes", "sensor"):
                if (
                    exact
                    or getattr(expected, name) is not None
                    or (role == "actions" and name in {"low", "high", "rate_hz", "physical"})
                    or (name == "rate_hz" and expected.sensor is not None)
                ):
                    fields += (name,)
            if found is None or any(
                getattr(found, name) != getattr(expected, name) for name in fields
            ):
                raise ValueError(f"Evaluation {role} field {key!r} is incompatible with the policy")


def resolve_policy_evaluation(
    scenario: ScenarioSpec,
) -> tuple[EnvironmentDefinition, PolicyEvaluationSpec, int | None]:
    """Select episode options without changing the scenario's original training mode.

    Returns:
        Environment definition, validated episode/media options and effective seed.

    Raises:
        ValueError: If policy evaluation inputs are absent.
    """
    if scenario.interaction is None or scenario.policy is None:
        raise ValueError("Policy evaluation requires scenario.interaction and scenario.policy")
    if scenario.policy_evaluation is None:
        raise ValueError(
            "Evaluation requires scenario.policy_evaluation; supply the matching "
            "--scenario-file or a config with a positive episode budget."
        )
    spec = PolicyEvaluationSpec.model_validate(lower_model(scenario.policy_evaluation))
    seed = spec.seed
    if seed is None and isinstance(scenario.training, ReinforcementLearningSpec):
        seed = scenario.training.seed
    definition = scenario.interaction.evaluation_environment or scenario.interaction.environment
    return definition, spec, seed


def _snapshot_policy_evaluation(
    scenario: ScenarioSpec,
    request: PolicyEvaluationSpec | None,
    scene_task: str | None,
    source_sha256: str | None,
) -> tuple[ScenarioSpec, EnvironmentDefinition, str]:
    from nexuml.core.scenario_loader import scenario_factory_identity
    from nexuml.execution.definitions import LocalExecution

    if not isinstance(scenario.execution, LocalExecution):
        raise ValueError("An independent policy evaluator requires local execution")
    if request is not None and not isinstance(request, PolicyEvaluationSpec):
        raise ValueError("An independent policy evaluator requires a policy evaluation request")
    selected = scenario.model_copy(deep=True)
    if request is not None:
        selected.policy_evaluation = request
    definition, spec, seed = resolve_policy_evaluation(selected)
    if not spec.episodes or spec.video.enabled or spec.ray is not None:
        raise ValueError(
            "Independent policy evaluation requires a positive local budget without media"
        )
    scene = definition.describe_scene_tasks()
    benchmark_source = None
    environment_source = scenario_factory_identity(type(definition))
    if isinstance(definition, BenchmarkEnvironmentDefinition):
        if spec != scenario.policy_evaluation or spec.seed is not None or scene_task is not None:
            raise ValueError("An upstream benchmark owns its evaluation budget, seeds and tasks")
        factory = getattr(definition, "factory", None)
        if isinstance(factory, FactorySpec):
            benchmark_source = scenario_factory_identity(factory.resolve())
            if benchmark_source is None:
                raise ValueError("The benchmark factory has no verifiable Python source")
        if environment_source is None:
            raise ValueError("The benchmark evaluator has no verifiable Python source")
        seed = None
    elif scene_task is not None and (
        scene is None or scene_task not in scene.choices or seed is None
    ):
        raise ValueError("Named scene evaluation requires an installed task and declared seed")
    selected.policy_evaluation = spec
    assert selected.interaction is not None
    # Benchmark condition maps are ordered by the provider; keep that order in the digest.
    identity = {
        "source_sha256": source_sha256,
        "environment_source_sha256": environment_source,
        "benchmark_source_sha256": benchmark_source,
        "scenario": selected.name,
        "parameters": selected.scenario_parameters,
        "play_contract": lower_model(selected.interaction.environment.describe()),
        "environment": json.dumps(lower_component(definition), allow_nan=False),
        "contract": lower_model(definition.describe()),
        "evaluation": lower_model(spec),
        "requires_reward": isinstance(selected.training, ReinforcementLearningSpec),
        "seed": seed,
        "scene": lower_model(scene) if scene is not None else None,
        "scene_task": scene_task,
    }
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    return selected, definition, digest


def load_offline_policy(
    scenario: ScenarioSpec, tensors: Mapping[str, torch.Tensor]
) -> CompiledPolicy:
    """Rebuild a policy from trusted supervised pipeline state without opening its data.

    Returns:
        The complete inference policy with the supplied numerical weights.

    Raises:
        ValueError: If the scenario or supplied tensors cannot restore the complete policy.
    """
    from nexuml.core.compiler import compile

    if not isinstance(scenario.training, TrainingSpec):
        raise ValueError("Offline policy restoration requires a supervised scenario")
    if scenario.checkpoint_policy is not None and scenario.offline_policy is None:
        raise ValueError("Offline policy restoration requires the scenario's own checkpoint policy")
    pipeline = compile(scenario, restore_policy=True)
    if scenario.offline_policy is None:
        policy = CompiledPolicy.from_pipeline(pipeline)
        if policy.action_adapter.state_dict() or (
            policy.processor is not None and policy.processor.state_dict()
        ):
            raise ValueError("Offline restoration cannot infer action adapter or processor weights")
    expected = pipeline.state_dict()
    if expected.keys() != tensors.keys() or any(
        tensors[name].shape != value.shape or tensors[name].dtype != value.dtype
        for name, value in expected.items()
    ):
        raise ValueError("Offline policy tensors differ from the installed pipeline")
    pipeline.load_state_dict(tensors, strict=True)
    if scenario.offline_policy is not None:
        policy = _assemble_factory_policy(scenario, pipeline)
    return policy


def _assemble_factory_policy(scenario: ScenarioSpec, pipeline: CompiledPipeline) -> CompiledPolicy:
    assert scenario.offline_policy is not None and scenario.interaction is not None
    policy = scenario.offline_policy.build(scenario, pipeline)
    if not isinstance(policy, CompiledPolicy):
        raise ValueError("Offline policy factory must return a CompiledPolicy")
    _validate_evaluation_contract(policy.contract, scenario.interaction.environment.describe())
    if scenario.policy_handoff is not None:
        policy.pipeline.resolved_config.policy_handoff = scenario.policy_handoff
    return policy


def evaluate_policy(
    policy: CompiledPolicy,
    scenario: ScenarioSpec,
    *,
    media_sink: Callable | None = None,
    episode_report_sink: Callable[[dict], None] | None = None,
    artifact_sink: Callable[[Path, str], None] | None = None,
    frame_step: int = 0,
    provenance: dict | None = None,
    spectator_port: int | None = None,
    scene_task: str | None = None,
) -> dict[str, float]:
    """Evaluate the complete deployable mapping using a fresh environment.

    Returns:
        Episode returns/lengths and termination/truncation statistics.

    Raises:
        ValueError: If generic video is requested for a benchmark that owns its rollout.
    """
    definition, spec, seed = resolve_policy_evaluation(scenario)
    if spectator_port is not None:
        if not spec.episodes:
            raise ValueError("--watch requires at least one evaluation episode")
        definition.validate_evaluation_spectator()
    if spec.episodes == 0:
        return {}
    evaluation_context = {}
    if spec.video.enabled or episode_report_sink is not None:
        evaluation_context = {
            "environment": lower_component(definition),
            "contract_hash": hashlib.sha256(
                json.dumps(lower_model(policy.contract), sort_keys=True).encode()
            ).hexdigest(),
            "config_hash": hashlib.sha256(
                ResolvedConfig.from_scenario(scenario).to_yaml().encode()
            ).hexdigest()[:16],
        }
    if isinstance(definition, BenchmarkEnvironmentDefinition):
        if scene_task is not None:
            raise ValueError("Upstream benchmarks own their evaluation task selection")
        if spec.video.enabled:
            raise ValueError("Upstream benchmarks do not support generic replay video")
        options: _BenchmarkOptions = {}
        if spectator_port is not None:
            options["spectator_port"] = spectator_port
        if artifact_sink is not None:
            options["artifact_sink"] = artifact_sink
        metrics, report = definition.run_benchmark(policy, spec, **options)
        if episode_report_sink is not None:
            episode_report_sink({**evaluation_context, **_report_provenance(provenance), **report})
        return metrics
    return _evaluate_episodes(
        policy,
        definition,
        spec,
        seed,
        media_sink=media_sink,
        episode_report_sink=episode_report_sink,
        frame_step=frame_step,
        provenance=provenance,
        evaluation_context=evaluation_context,
        require_reward=isinstance(scenario.training, ReinforcementLearningSpec),
        spectator_port=spectator_port,
        scene_task=scene_task,
    )


def _evaluate_episodes(
    policy,
    definition,
    spec,
    seed,
    *,
    media_sink,
    episode_report_sink,
    frame_step,
    provenance,
    evaluation_context,
    require_reward,
    spectator_port,
    scene_task,
) -> dict[str, float]:
    """Execute scalar episodes and bounded media independently of training.

    Returns:
        Episode returns/lengths and termination/truncation statistics.

    Raises:
        ValueError: If evaluation I/O, rewards, or requested rendering are unsupported.
    """
    device = next(policy.parameters(), torch.tensor(0)).device
    if spec.video.enabled and media_sink is None:
        raise ValueError("Evaluation recording requires an artifact output sink")
    returns, lengths = [], []
    grouped_returns = {}
    successes = []
    task_errors, trajectory_errors, violations = {}, {}, {}
    outcome_signature = None
    reward_signature = None
    terminated = truncated = 0
    native_truncated = horizon_limits = 0
    frames = []
    source_size = None
    capped = False
    fps = None
    runtime = None
    episode_rows = []
    failure_trace = None
    trace_limit = 128
    scene_sampling = None
    if scene_task is not None:
        from nexuml.interaction.task_sampling import EnvironmentSamplingSpec, SceneTaskSampling

        scene = definition.describe_scene_tasks()
        if scene is None or scene_task not in scene.choices or seed is None:
            raise ValueError("Named scene evaluation requires an installed task and explicit seed")
        scene_sampling = SceneTaskSampling(
            scene, EnvironmentSamplingSpec(unit="transition", weights={scene_task: 1.0}), 1, seed
        )
    with _evaluation_state(policy, seed):
        try:
            declared = definition.describe()
            _validate_evaluation_contract(policy.contract, declared)
            runtime = definition.build(
                EnvironmentBuildContext(
                    purpose="eval",
                    seed=seed,
                    device=str(device),
                    num_envs=1,
                    render_mode="rgb_array" if spec.video.enabled else None,
                    spectator_port=spectator_port,
                    scene_sampling=scene_sampling,
                )
            )
            _validate_evaluation_contract(policy.contract, runtime.contract)
            if declared.physical != runtime.contract.physical:
                raise ValueError(
                    "Evaluation runtime physical provenance differs from its definition"
                )
            if evaluation_context:
                policy_physical = lower_model(policy.contract).get("physical")
                if policy_physical is not None or declared.physical is not None:
                    evaluation_context["physical_provenance"] = {
                        "policy": policy_physical,
                        "environment": lower_model(declared.physical)
                        if declared.physical
                        else None,
                    }
            if spec.video.enabled:
                if not callable(getattr(runtime, "render_frame", None)):
                    raise ValueError("Evaluation environment does not support RGB recording")
                fps = spec.video.fps or getattr(runtime, "render_fps", None)
                if fps is None or not math.isfinite(fps) or fps <= 0:
                    raise ValueError("Recording requires renderer FPS metadata or video.fps")

            def capture():
                nonlocal source_size, capped
                if len(frames) >= spec.video.max_frames:
                    capped = True
                    return
                frame, source_size = capture_rgb(
                    runtime, spec.video.max_size, expected_size=source_size
                )
                frames.append(frame)

            for episode in range(spec.episodes):
                episode_seed = None if seed is None else seed + episode
                observation = runtime.reset(seed=episode_seed)
                expected_batch = (1,) if policy.contract.groups else ()
                if tuple(observation.batch_size) != expected_batch:
                    raise ValueError("Evaluation requires unbatched episode observations")
                if spec.video.enabled and episode == 0:
                    capture()
                total, steps = 0.0, 0
                state = (
                    policy.initialize_state(expected_batch, device=device)
                    if getattr(policy, "action_chunk", None) is not None
                    else None
                )
                agent_totals = {
                    group: torch.zeros(len(declared.agents), dtype=torch.float64)
                    for group, declared in policy.contract.groups.items()
                }
                episode_success = False
                episode_errors = {}
                error_sums = {}
                episode_counts = {}
                trace = (
                    deque(maxlen=trace_limit)
                    if episode_report_sink is not None and failure_trace is None
                    else None
                )
                while True:
                    if state is None:
                        action = policy(observation, deterministic=spec.deterministic)
                    else:
                        action, state = policy.step(
                            observation, state, deterministic=spec.deterministic, processed=True
                        )
                    transition = runtime.step(action)
                    reward = transition.reward
                    if reward is None and require_reward and not policy.contract.groups:
                        raise ValueError("RL evaluation requires a task reward")
                    if policy.contract.groups:
                        signals = transition.groups
                        if signals is None or tuple(signals.batch_size) != (1,):
                            raise ValueError("Grouped evaluation requires typed group signals")
                        for group, declared in policy.contract.groups.items():
                            values = signals[group, "reward"]
                            if (
                                values.shape != (1, len(declared.agents), 1)
                                or not values.is_floating_point()
                                or not torch.isfinite(values).all()
                            ):
                                raise ValueError("Group rewards must be finite per-agent signals")
                            valid = signals[group, "valid"]
                            if valid.dtype != torch.bool or valid.shape != values.shape:
                                raise ValueError("Group validity must match per-agent rewards")
                            agent_totals[group] += (
                                values.masked_fill(~valid, 0)[0, :, 0].detach().cpu().double()
                            )
                    if reward is not None and (
                        not isinstance(reward, torch.Tensor)
                        or reward.numel() != 1
                        or reward.is_complex()
                        or not torch.isfinite(reward).all()
                    ):
                        raise ValueError("RL evaluation requires a finite scalar task reward")
                    if reward_signature is not None and reward_signature != (reward is not None):
                        raise ValueError("Task rewards must be supplied consistently")
                    reward_signature = reward is not None
                    if (
                        any(
                            not isinstance(flag, torch.Tensor)
                            or flag.numel() != 1
                            or flag.dtype != torch.bool
                            for flag in (transition.terminated, transition.truncated)
                        )
                        or transition.terminated.device != transition.truncated.device
                        or (reward is not None and reward.device != transition.terminated.device)
                        or tuple(transition.observation.batch_size) != expected_batch
                    ):
                        raise ValueError("Evaluation requires single-environment transitions")
                    info = transition.info or {}
                    errors = info.get("task_errors", {})
                    counters = info.get("task_counts", {})
                    for values in (errors, counters):
                        if not isinstance(values, Mapping) or any(
                            not isinstance(name, str) or not name.isidentifier() for name in values
                        ):
                            raise ValueError("Task outcomes require named scalar errors and counts")
                    if errors.keys() & counters.keys():
                        raise ValueError("Task outcomes cannot count and measure the same name")
                    signature = (
                        "task_success" in info,
                        tuple(sorted(errors)),
                        tuple(sorted(counters)),
                    )
                    if reward is None and not signature[0] and not policy.contract.groups:
                        raise ValueError("Rewardless evaluation requires validated task outcomes")
                    if outcome_signature is not None and signature != outcome_signature:
                        raise ValueError(
                            "Task outcomes must be supplied consistently across steps/episodes"
                        )
                    outcome_signature = signature
                    if signature[0]:
                        success = info["task_success"]
                        if (
                            not isinstance(success, torch.Tensor)
                            or success.numel() != 1
                            or success.dtype != torch.bool
                            or success.device != transition.terminated.device
                        ):
                            raise ValueError(
                                "Task outcomes require one boolean task_success on the task device"
                            )
                        episode_success |= bool(success.item())
                    for name, value in (*errors.items(), *counters.items()):
                        if (
                            not isinstance(value, torch.Tensor)
                            or value.numel() != 1
                            or value.device != transition.terminated.device
                            or value.is_complex()
                            or not torch.isfinite(value).all()
                            or (value < 0).any()
                            or (name in errors and not value.is_floating_point())
                            or (name in counters and value.item() % 1 != 0)
                        ):
                            raise ValueError(
                                "Task outcomes require finite nonnegative scalar metrics"
                            )
                        if name in counters:
                            episode_counts[name] = episode_counts.get(name, 0.0) + float(
                                value.item()
                            )
                        else:
                            episode_errors[name] = float(value.item())
                            error_sums[name] = error_sums.get(name, 0.0) + episode_errors[name]
                    if reward is not None:
                        total += float(reward.item())
                    steps += 1
                    term = bool(transition.terminated.item())
                    trunc = bool(transition.truncated.item())
                    if trace is not None and signature[0]:
                        trace.append(
                            {
                                "step": steps,
                                "success_seen": episode_success,
                                "task_errors": dict(episode_errors),
                            }
                        )
                    if spec.video.enabled and episode == 0:
                        capture()
                    limit = (
                        spec.max_steps_per_episode is not None
                        and steps >= spec.max_steps_per_episode
                    )
                    if term or trunc or limit:
                        terminated += int(term)
                        truncated += int(trunc or (limit and not term))
                        native_truncated += int(trunc)
                        horizon_limits += int(limit and not term and not trunc)
                        break
                    observation = transition.observation
                if reward_signature:
                    returns.append(total)
                for group, values in agent_totals.items():
                    for agent, value in zip(
                        policy.contract.groups[group].agents, values, strict=True
                    ):
                        grouped_returns.setdefault((group, agent), []).append(float(value))
                lengths.append(steps)
                means = {name: value / steps for name, value in error_sums.items()}
                for name, count in episode_counts.items():
                    violations[name] = violations.get(name, 0.0) + count
                if episode_report_sink is not None:
                    episode_rows.append(
                        {
                            "episode_id": episode,
                            "seed": episode_seed,
                            "steps": steps,
                            "return": total if reward_signature else None,
                            "task_success": episode_success if outcome_signature[0] else None,
                            "task_errors": episode_errors,
                            "mean_task_errors": means,
                            "task_counts": episode_counts,
                            "termination_reason": (
                                "native_terminated"
                                if term
                                else "native_truncated"
                                if trunc
                                else "evaluation_horizon"
                            ),
                            "native_terminated": term,
                            "native_truncated": trunc,
                        }
                    )
                    if trace is not None and outcome_signature[0] and not episode_success:
                        failure_trace = {
                            "episode_id": episode,
                            "omitted_initial_steps": steps - len(trace),
                            "steps": list(trace),
                        }
                if outcome_signature[0]:
                    successes.append(episode_success)
                for name, value in episode_errors.items():
                    task_errors.setdefault(name, []).append(value)
                    trajectory_errors.setdefault(name, []).append(means[name])
        finally:
            primary = sys.exception()
            if runtime is not None:
                try:
                    runtime.close()
                except BaseException as error:
                    if primary is None:
                        raise
                    primary.add_note(f"Evaluation cleanup also failed: {error}")
    metrics = {
        "eval/rl/episodes": float(len(lengths)),
        "eval/rl/length_mean": sum(lengths) / len(lengths),
        "eval/rl/terminated": float(terminated),
        "eval/rl/truncated": float(truncated),
        "eval/rl/native_truncated": float(native_truncated),
        "eval/rl/evaluation_horizon_limits": float(horizon_limits),
    }
    if returns:
        values = torch.tensor(returns, dtype=torch.float64)
        metrics["eval/rl/return_mean"] = float(values.mean())
        metrics["eval/rl/return_std"] = float(values.std(unbiased=False))
    if successes:
        metrics["eval/rl/task_successes"] = float(sum(successes))
        metrics["eval/rl/task_success_rate"] = sum(successes) / len(successes)
    for (group, agent), values in grouped_returns.items():
        metrics[f"eval/rl/{group}/{agent}/return_mean"] = sum(values) / len(values)
    for name, values in task_errors.items():
        metrics[f"eval/rl/final_{name}_mean"] = sum(values) / len(values)
        # Give each reset equal weight even when failures shorten a rollout.
        metrics[f"eval/rl/trajectory_{name}_mean"] = sum(trajectory_errors[name]) / len(values)
    for name, value in violations.items():
        key = f"eval/rl/{name}"
        if key in metrics:
            raise ValueError(f"Task outcome count {name!r} conflicts with an evaluation metric")
        metrics[key] = value
    # Existing dashboards/packages retain their keys; new consumers use the policy namespace.
    metrics.update(
        {key.replace("eval/rl/", "eval/policy/", 1): value for key, value in metrics.items()}
    )
    if scene_sampling is not None:
        evaluation_context["scene_task"] = scene_task
        evaluation_context["scene_task_counts"] = scene_sampling.receipt(
            sum(lengths), len(lengths) - horizon_limits
        )
    if episode_report_sink is not None:
        episode_report_sink(
            {
                **evaluation_context,
                **_report_provenance(provenance),
                "schema_version": 1,
                "deterministic": spec.deterministic,
                "requested_episodes": spec.episodes,
                "completed_episodes": len(episode_rows),
                "metrics": metrics,
                "episodes": episode_rows,
                "selected_failure": failure_trace,
            }
        )
    if spec.video.enabled:
        metadata = {
            **evaluation_context,
            "frame_step": frame_step,
            "metrics": metrics,
            "evaluation": spec.model_dump(mode="json"),
            "seeds": [None if seed is None else seed + i for i in range(spec.episodes)],
            "fps": fps,
            "captured_frames": len(frames),
            "capture_capped": capped,
            "source_size": source_size,
            "captured_size": [frames[0].shape[1], frames[0].shape[0]],
            "provenance": provenance or {},
        }
        backend = getattr(runtime, "render_backend", None)
        if backend is not None:
            metadata["renderer"] = backend
            metadata["source_fps"] = getattr(runtime, "render_fps", None)
        # Encoding and logger dispatch are also isolated from learner random streams/modes.
        with _evaluation_state(policy, seed):
            assert media_sink is not None
            media_sink(frames, metadata)
    return metrics


def _report_provenance(provenance: dict | None) -> dict:
    source = provenance or {}
    checkpoint = source.get("source_checkpoint")
    return {
        "source_policy_files_sha256": source.get("source_policy_files_sha256"),
        "source_checkpoint_sha256": (
            checkpoint.get("sha256") if isinstance(checkpoint, Mapping) else None
        ),
        "source_training_frames": source.get("source_training_frames"),
        **{
            key: source[key]
            for key in ("source_mlflow_run_id", "source_package_sha256")
            if source.get(key) is not None
        },
    }
