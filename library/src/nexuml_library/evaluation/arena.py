"""Policy boundary for Isaac Lab-Arena's maintained rollout runner."""

from collections.abc import Callable, Mapping
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from importlib import import_module
from importlib.metadata import PackageNotFoundError, distribution, version
import json
from math import ceil, isclose
import os
from pathlib import Path
import signal
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any
from urllib.parse import unquote, urlsplit

from pydantic import Field
import torch
from tensordict import TensorDict

from nexuml.core.components import BenchmarkEnvironmentDefinition
from nexuml.core.discovery import environment
from nexuml.core.policy import CompiledPolicy
from nexuml.core.types import FactorySpec, InteractionContract, PolicyEvaluationSpec
from nexuml.evaluation.policy import _evaluation_state, _validate_evaluation_contract
from nexuml_library.environments._isaaclab_runtime import _terminate_job
from nexuml_library.environments.isaaclab_config import IsaacBindings


class ArenaPolicy:
    """Adapt one complete NexuML policy to Arena's reset/get_action protocol.

    The suite supplies the contract of its validated native environment, not
    a copy of the policy contract. This adapter never remaps control semantics.
    """

    def __init__(
        self,
        policy: CompiledPolicy,
        contract: InteractionContract,
        bindings: IsaacBindings,
        *,
        deterministic: bool,
    ):
        if (
            contract.groups
            or bindings.groups
            or contract.action_space != "continuous"
            or len(contract.actions) != 1
        ):
            raise ValueError("Arena policy bridge requires one flat continuous action")
        _validate_evaluation_contract(policy.contract, contract.model_copy(update={"num_envs": 1}))
        expected = policy.contract.observations
        if (
            bindings.observations.keys() != expected.keys()
            or bindings.action not in contract.actions
            or any(not path for path in bindings.observations.values())
            or any(
                contract.observations[key].description != field.description
                for key, field in expected.items()
            )
        ):
            raise ValueError("Arena observation/action bindings do not match the policy semantics")
        if bindings.processing != ("raw" if policy.processor is not None else "processed"):
            raise ValueError("Arena observation processing ownership does not match the policy")
        if contract.control_period_s is None:
            raise ValueError("Arena requires a declared control period")
        self.policy = policy
        self.contract = contract
        self.bindings = bindings
        self.deterministic = deterministic
        self.state: TensorDict | None = None
        self.task_description: str | None = None
        self.action_ms: list[float] = []

    def close(self) -> None:
        """Release the evaluation-local processing state."""
        self.reset()

    def set_task_description(self, description: str | None) -> None:
        """Accept Arena's task description; state policies do not consume it."""
        self.task_description = description

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Clear all state, or only the streams reset by Arena.

        Raises:
            ValueError: If the selected environment indices are invalid.
        """
        if env_ids is None:
            self.state = None
        elif self.state is not None:
            if (
                env_ids.ndim != 1
                or env_ids.dtype not in (torch.int32, torch.int64)
                or torch.any(env_ids < 0)
                or torch.any(env_ids >= self.contract.num_envs)
            ):
                raise ValueError("Arena reset indices must address the current environment batch")
            mask = torch.zeros(self.contract.num_envs, dtype=torch.bool, device=self.state.device)
            mask[env_ids.long()] = True
            self.state = self.policy.reset_state(self.state, mask)

    @torch.inference_mode()
    def get_action(self, env: Any, observation: Mapping[str, Any]) -> torch.Tensor:
        """Bind native tensors to the complete policy.

        Returns:
            The unmodified decoded action batch.

        Raises:
            ValueError: If native observations, timing or actions violate the contract.
        """
        started = perf_counter()
        native = env.unwrapped
        field = self.contract.actions[self.bindings.action]
        period = self.contract.control_period_s
        assert period is not None
        if (
            native.num_envs != self.contract.num_envs
            or not isclose(native.step_dt, period, rel_tol=1e-9)
            or tuple(native.single_action_space.shape) != field.shape
            or str(native.single_action_space.dtype) != field.dtype
        ):
            raise ValueError("Arena native action shape/dtype, batch or control period differs")
        batch = (self.contract.num_envs,)
        inputs = TensorDict({}, batch_size=batch, device=native.device)
        for key, path in self.bindings.observations.items():
            value: Any = observation
            for part in path:
                if not isinstance(value, Mapping) or part not in value:
                    raise ValueError(f"Arena observation is missing binding for {key!r}")
                value = value[part]
            declared = self.contract.observations[key]
            sensor = declared.sensor
            shape, dtype = declared.shape, declared.dtype
            if (
                self.bindings.processing == "raw"
                and sensor is not None
                and sensor.owner == "package"
            ):
                shape, dtype = sensor.raw_shape, sensor.raw_dtype
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != (*batch, *shape)
                or value.dtype != getattr(torch, dtype)
                or value.device != torch.device(native.device)
            ):
                raise ValueError(f"Arena observation {key!r} does not match its declared tensor")
            inputs[key] = value
        if self.policy.stateful:
            if self.state is None:
                self.state = self.policy.initialize_state(batch, device=native.device)
            actions, self.state = self.policy.step(
                inputs, self.state, deterministic=self.deterministic
            )
        else:
            actions = self.policy(inputs, deterministic=self.deterministic)
        output = actions[self.bindings.action]
        if (
            not isinstance(output, torch.Tensor)
            or output.shape != (*batch, *field.shape)
            or output.dtype != getattr(torch, field.dtype)
            or output.device != torch.device(native.device)
            or not torch.isfinite(output).all()
        ):
            raise ValueError("Arena policy returned an invalid native action")
        # The finite check above waits for the decoded CUDA action.
        self.action_ms.append((perf_counter() - started) * 1000)
        return output


def _suite_metrics(rows, action_ms, rollout_seconds):
    """Summarize observed native episodes and nearest-rank action latency.

    Returns:
        Suite metrics with an episode-level Wilson interval.

    Raises:
        ValueError: If the runner did not produce timed policy steps.
    """
    n = len(rows)
    wins = sum(row["success"] for row in rows)
    steps = sum(row["episode_length"] for row in rows)
    rate = wins / n
    z = 1.959963984540054
    scale = 1 + z**2 / n
    center = (rate + z**2 / (2 * n)) / scale
    radius = z * (rate * (1 - rate) / n + z**2 / (4 * n**2)) ** 0.5 / scale
    times = sorted(action_ms)
    if not times or rollout_seconds <= 0:
        raise ValueError("Arena produced no timed policy steps")
    return {
        "eval/rl/episodes": float(n),
        "eval/rl/task_successes": float(wins),
        "eval/rl/task_success_rate": rate,
        "eval/rl/success_wilson95_low": center - radius if wins else 0.0,
        "eval/rl/success_wilson95_high": center + radius if wins < n else 1.0,
        "eval/rl/length_mean": steps / n,
        "eval/rl/rollout_seconds": rollout_seconds,
        "eval/rl/steps_per_second": steps / rollout_seconds,
        **{f"eval/rl/action_p{p}_ms": times[ceil(p * len(times) / 100) - 1] for p in (50, 95, 99)},
    }


def run_arena_condition(
    env: Any, policy: ArenaPolicy, *, condition: str, seed: int, episodes: int, output: Path
) -> list[dict[str, Any]]:
    """Execute a frozen condition with Arena's runner and episode recorder.

    The caller owns the already composed native environment and Kit lifetime.
    One native construction uses one reset seed; individual starts come from
    that seeded environment and Arena's variations, not this adapter.

    Returns:
        Arena's original completed episode records, without synthesized outcomes.

    Raises:
        ValueError: If the run identity, seed or episode records disagree.
        RuntimeError: If the maintained Arena runtime is unavailable.
    """
    if not condition.strip() or episodes < 1 or env.unwrapped.cfg.seed != seed:
        raise ValueError(
            "Arena condition requires a name, matching seed and positive episode budget"
        )
    try:
        runner = import_module("isaaclab_arena.evaluation.policy_runner")
        records = import_module("isaaclab_arena.recording.episode_results")
    except ImportError as error:
        raise RuntimeError(
            "Arena evaluation requires a prepared Isaac Lab-Arena 0.4 runtime"
        ) from error

    # Arena's recorder truncates its destination; claim a new directory first.
    output.mkdir(mode=0o700)
    path = output / "episodes.jsonl"
    recorder = env.unwrapped.episode_recorder
    recorder.set_job_name(condition)
    recorder.set_output_path(path)
    with _evaluation_state(policy.policy, seed):
        try:
            runner.rollout_policy(env, policy, num_steps=None, num_episodes=episodes)
        finally:
            policy.close()
    rows = records.read_episode_records(path)
    keys = set()
    for row in rows:
        env_id, index = row.get("env_id"), row.get("episode_in_env")
        length = row.get("episode_length")
        if (
            row.get("job_name") != condition
            or row.get("seed") != seed
            or type(env_id) is not int
            or not 0 <= env_id < policy.contract.num_envs
            or type(index) is not int
            or index < 0
            or type(length) is not int
            or length < 1
            or type(row.get("success")) is not bool
            or (env_id, index) in keys
        ):
            raise ValueError("Arena returned an incomplete or inconsistent episode record")
        keys.add((env_id, index))
    if len(rows) != episodes:
        raise ValueError(f"Arena completed {len(rows)} episodes; expected {episodes}")
    return rows


_arena_job: ContextVar[ExitStack | None] = ContextVar("_arena_job", default=None)


def _source_revision(package: str) -> str | None:
    origin = json.loads(distribution(package).read_text("direct_url.json") or "{}")
    if "vcs_info" in origin:
        return origin["vcs_info"].get("commit_id")
    source = urlsplit(origin.get("url", ""))
    if source.scheme == "file" and not source.netloc:
        path = Path(unquote(source.path))
        if path.is_absolute() and (path / ".git").exists():
            return subprocess.check_output(
                ["git", "-C", str(path), "rev-parse", "HEAD"], text=True, timeout=5
            ).strip()
    return None


def _runtime_identity() -> dict[str, dict[str, str | None]]:
    packages = {
        "arena": "isaaclab-arena",
        "isaac_lab": "isaaclab",
        "curobo": "nvidia-curobo",
        "isaac_sim": "isaacsim",
    }
    identity = {}
    for name, package in packages.items():
        try:
            identity[name] = {"version": version(package), "revision": _source_revision(package)}
        except PackageNotFoundError:
            identity[name] = {"version": None, "revision": None}
    return identity


@environment("ArenaBenchmarkEnvironment")
class ArenaBenchmarkEnvironment(BenchmarkEnvironmentDefinition):
    """A trusted, named Arena suite with explicit worker-side composition and starts."""

    # Select a suite by constructing its complete benchmark, not relabeling existing starts.
    suite: str = Field(min_length=1, pattern=r"\S", frozen=True)
    revision: str = Field(min_length=1, pattern=r"\S", frozen=True)
    contract: InteractionContract = Field(frozen=True)
    bindings: IsaacBindings = Field(frozen=True)
    factory: FactorySpec = Field(frozen=True)
    conditions: dict[str, int] = Field(min_length=1, frozen=True)
    kit_viewer: bool = False
    record_camera_video: bool = Field(default=False, exclude_if=lambda value: not value)

    def validate_evaluation_spectator(self) -> None:
        if self.kit_viewer:
            raise ValueError("Arena --watch cannot be combined with the Kit viewer")

    def describe(self) -> InteractionContract:
        return self.contract

    def evaluation_metric_keys(self) -> frozenset[str]:
        """Return the scalar metrics emitted by every completed Arena suite."""
        return frozenset(
            {
                "eval/rl/episodes",
                "eval/rl/task_successes",
                "eval/rl/task_success_rate",
                "eval/rl/success_wilson95_low",
                "eval/rl/success_wilson95_high",
                "eval/rl/length_mean",
                "eval/rl/rollout_seconds",
                "eval/rl/steps_per_second",
                "eval/rl/action_p50_ms",
                "eval/rl/action_p95_ms",
                "eval/rl/action_p99_ms",
                "eval/rl/peak_torch_cuda_bytes",
                "eval/rl/wall_seconds",
            }
        )

    @contextmanager
    def job_scope(self):
        """Keep the native app alive through ordinary CLI tracking finalization.

        Raises:
            RuntimeError: If the process already owns an Arena job.
        """
        if _arena_job.get() is not None:
            raise RuntimeError("Use a fresh process for each Arena benchmark")
        previous_sigterm = signal.signal(signal.SIGTERM, _terminate_job)
        try:
            with ExitStack() as stack:
                token = _arena_job.set(stack)
                try:
                    yield
                finally:
                    _arena_job.reset(token)
        finally:
            signal.signal(signal.SIGTERM, previous_sigterm)

    def run_benchmark(
        self,
        policy: CompiledPolicy,
        spec: PolicyEvaluationSpec,
        *,
        spectator_port: int | None = None,
        artifact_sink: Callable[[Path, str], None] | None = None,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        """Compose and score each declared condition with the maintained runner.

        The trusted factory receives condition, seed and device and returns
        ``(env, native_contract)``. It owns native semantics and must check the
        actual instantiated task before declaring that contract. Watched
        factories apply ``configure_viewer(cfg)`` before native construction.
        For camera recording, the first condition's factory receives
        ``record_camera_video=True`` and must expose Arena camera observations.

        Returns:
            Aggregate and per-condition metrics, plus native episode records.

        Raises:
            ValueError: If the benchmark settings, declared pair or native data are invalid.
            RuntimeError: If the worker's prepared native/display runtime is missing.
        """
        wall_started = perf_counter()
        if self.record_camera_video and artifact_sink is None:
            raise ValueError("Arena camera recording requires evaluation artifact logging")
        device = next(policy.parameters(), torch.empty(0)).device
        adapter = ArenaPolicy(
            policy, self.contract, self.bindings, deterministic=spec.deterministic
        )
        count, remainder = divmod(spec.episodes, len(self.conditions))
        if (
            count == 0
            or remainder
            or spec.seed is not None
            or spec.max_steps_per_episode is not None
            or self.contract.num_envs != 1
            or any(not name.strip() or seed < 0 for name, seed in self.conditions.items())
        ):
            raise ValueError(
                "Arena requires equal episode budgets, suite seeds and native horizons"
            )
        job = _arena_job.get()
        if job is None or device.type != "cuda":
            raise RuntimeError(
                "Arena requires the evaluation job scope and an explicit CUDA device"
            )
        if self.kit_viewer and not os.environ.get("DISPLAY"):
            raise RuntimeError("Arena Kit viewing requires a prepared private worker display")
        try:
            runtime = _runtime_identity()
            app = import_module("isaaclab.app")
        except (PackageNotFoundError, ImportError) as error:
            raise RuntimeError(
                "Arena requires Isaac Lab and Isaac Lab-Arena's native experiment runtime"
            ) from error
        if os.environ.get("LIVESTREAM", "0") != "0":
            raise RuntimeError(
                "Arena must use the prepared private display; implicit streaming is disabled"
            )
        viewer_options = {}
        spectator_type = None
        if spectator_port is not None:
            from nexuml_library.environments.isaaclab_config import ViserSpec

            self.validate_evaluation_spectator()
            viewer = ViserSpec(
                purposes=("eval",),
                port=spectator_port,
                bind_address="127.0.0.1",
                visible_env_indices=(0,),
                camera_env_index=0,
            )

            def configure_viewer(cfg):
                nonlocal spectator_type
                # Native viewer dependencies stay outside portable policy packages.
                import_module("nexuml_library.environments._isaaclab_viser").configure_spectator(
                    cfg, viewer, 1
                )
                spectator_type = cfg.sim.visualizer_cfgs[0].class_type

            viewer_options["configure_viewer"] = configure_viewer
        started = perf_counter()
        job.enter_context(
            app.launch_simulation(
                None,
                {
                    "device": str(device),
                    "require_kit": True,
                    "headless": not self.kit_viewer,
                    "visualizer": [
                        "kit" if self.kit_viewer else "viser" if viewer_options else "none"
                    ],
                    "visualizer_explicit": True,
                    "fast_shutdown": True,
                    "livestream": 0,
                    "kit_args": (
                        "--/crashreporter/enabled=false --/crashreporter/skipOldDumpUpload=true "
                        "--/app/uploadDumpsOnStartup=false --/telemetry/enableAnonymousData=false "
                        "--/telemetry/enableAnonymousAppName=false --/telemetry/enableSentry=false "
                        "--/structuredLog/enable=false"
                    ),
                },
            )
        )
        # Kit installs an immediate-exit handler; unwind through tracking instead.
        signal.signal(signal.SIGTERM, _terminate_job)
        close_environment = import_module(
            "isaaclab_arena.evaluation.resource_cleanup"
        ).close_environment
        rows: list[dict[str, Any]] = []
        selected_failure = None
        conditions: dict[str, dict[str, str | int | float | list[str]]] = {}
        setup_seconds = perf_counter() - started
        rollout_seconds = close_seconds = 0.0
        torch.cuda.reset_peak_memory_stats(device)
        with TemporaryDirectory(prefix="nexuml-arena-") as directory:
            for index, (condition, seed) in enumerate(self.conditions.items()):
                started = perf_counter()
                record_video = self.record_camera_video and index == 0
                built: Any = self.factory.build(
                    condition=condition,
                    seed=seed,
                    device=str(device),
                    **viewer_options,
                    **({"record_camera_video": True} if record_video else {}),
                )
                setup_seconds += perf_counter() - started
                env, actual = built
                condition_output = Path(directory) / str(index)
                media_output = Path(directory) / f"{index}-media"
                artifact_path = f"evaluation/arena/{index}"
                try:
                    if viewer_options:
                        visualizers = env.unwrapped.sim.visualizers
                        if len(visualizers) != 1 or type(visualizers[0]) is not spectator_type:
                            raise RuntimeError("Arena did not retain the qualified spectator")
                    if self.contract != actual:
                        raise ValueError("Arena native condition contract differs from the suite")
                    if record_video:
                        video = import_module("isaaclab_arena.video.video_recording")
                        env = video.wrap_env_for_video(
                            env,
                            video.VideoRecordingCfg(
                                record_camera_video=True,
                                video_base_dir=str(media_output),
                            ),
                            num_steps=None,
                            num_episodes=count,
                        )
                    started = perf_counter()
                    trials = run_arena_condition(
                        env,
                        adapter,
                        condition=condition,
                        seed=seed,
                        episodes=count,
                        output=condition_output,
                    )
                    rollout_seconds += perf_counter() - started
                except BaseException as error:
                    try:
                        close_environment(env)
                    except BaseException as cleanup:
                        error.add_note(f"Arena condition cleanup also failed: {cleanup}")
                    raise
                else:
                    started = perf_counter()
                    close_environment(env)
                    close_seconds += perf_counter() - started
                successes = sum(row["success"] for row in trials)
                conditions[condition] = {
                    "seed": seed,
                    "successes": successes,
                    "episodes": count,
                    "success_rate": successes / count,
                }
                if artifact_sink is not None:
                    artifact_sink(condition_output / "episodes.jsonl", artifact_path)
                    conditions[condition]["native_episodes"] = f"{artifact_path}/episodes.jsonl"
                    if record_video:
                        videos = sorted(media_output.glob("*.mp4"))
                        if not videos:
                            raise RuntimeError("Arena camera recorder produced no complete MP4")
                        for path in videos:
                            artifact_sink(path, f"{artifact_path}/media")
                        conditions[condition]["media"] = [
                            f"{artifact_path}/media/{path.name}" for path in videos
                        ]
                for row in trials:
                    trace = row.get("failure_trace")
                    rows.append({**row, "condition": condition, "episode_id": len(rows)})
                    if not row["success"] and selected_failure is None:
                        selected_failure = {**rows[-1], "trace": trace}
        run_metrics = _suite_metrics(rows, adapter.action_ms, rollout_seconds)
        run_metrics["eval/rl/peak_torch_cuda_bytes"] = float(
            torch.cuda.max_memory_allocated(device)
        )
        run_metrics["eval/rl/wall_seconds"] = perf_counter() - wall_started
        return run_metrics, {
            "schema_version": 1,
            "suite": self.suite,
            "suite_revision": self.revision,
            "runtime": runtime,
            "requested_episodes": spec.episodes,
            "completed_episodes": len(rows),
            "deterministic": spec.deterministic,
            "conditions": conditions,
            "timing_seconds": {
                "setup": setup_seconds,
                "rollout": rollout_seconds,
                "close_conditions": close_seconds,
                "wall": run_metrics["eval/rl/wall_seconds"],
            },
            "episodes": rows,
            "selected_failure": selected_failure,
            "metrics": run_metrics,
        }
