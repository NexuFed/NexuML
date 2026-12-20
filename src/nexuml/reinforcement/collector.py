"""Execution-local collector factories and the Lightning iterable bridge."""

from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, cast

import torch
from torch.utils.data import IterableDataset
from tensordict import TensorDict

from nexuml.core.components import EnvironmentBuildContext, EnvironmentDefinition
from nexuml.core.types import InteractionContract, RayCollectorSpec, ReinforcementLearningSpec
from nexuml.execution.semantics import preflight_rl_training


@dataclass(frozen=True, slots=True)
class EnvironmentFactory:
    """Serialize definitions, never a prebuilt simulator or transport."""

    definition: EnvironmentDefinition
    context: EnvironmentBuildContext
    owns_job_scope: bool = False
    expects_ray_gpu: bool = False
    contract: InteractionContract | None = None
    rng_scope: Any = nullcontext

    def __call__(self):
        from nexuml.reinforcement.torchrl_env import _TorchRLEnvironmentAdapter

        if self.expects_ray_gpu and torch.cuda.device_count() != 1:
            raise RuntimeError("The Ray collector must see exactly one reserved CUDA device")
        with ExitStack() as resources:
            if self.owns_job_scope:
                resources.enter_context(self.definition.rollout_scope())
                if self.context.seed is not None:
                    torch.manual_seed(self.context.seed)
            with self.rng_scope():
                runtime = self.definition.build(self.context)
            resources.callback(runtime.close)
            if self.contract is not None:
                from nexuml.evaluation.policy import _validate_evaluation_contract

                _validate_evaluation_contract(
                    self.contract, runtime.contract, num_envs=self.context.num_envs
                )
                if tuple(runtime.contract.observations) != tuple(self.contract.observations):
                    raise ValueError("Collecting runtime observation keys or order differ")
            adapter = _TorchRLEnvironmentAdapter(
                runtime, self.context.device, self.context.seed, rng_scope=self.rng_scope
            )
            adapter._owned_resources = resources.pop_all()
            return adapter


def _ray_placement_init(placement: RayCollectorSpec) -> dict[str, Any]:
    import ray
    from ray._private.services import (
        canonicalize_bootstrap_address,
        get_ray_address_from_environment,
    )

    existing = ray.get_runtime_context().gcs_address if ray.is_initialized() else None
    address = placement.address
    if address is None:
        if existing is None:
            raise ValueError(
                "collector.ray placement requires an initialized Ray runtime or address"
            )
        return {"address": existing}
    if address == "auto":
        # Ray's auto discovery can honor RAY_ADDRESS=local; never pass that on to ray.init.
        address = get_ray_address_from_environment(address, temp_dir=None)
        if address is None or address == "auto":
            raise ConnectionError("Ray collector auto discovery did not return a concrete address")
        placement.validate_address(address)
    target = canonicalize_bootstrap_address(address)
    if target is None:
        raise ConnectionError("Ray collector placement requires an existing cluster address")
    if existing is not None and target != existing:
        raise ValueError("collector.ray address conflicts with the initialized Ray runtime")
    return {"address": target}


def build_collector(
    definition,
    training: ReinforcementLearningSpec,
    policy,
    device,
    rank=0,
    *,
    contract=None,
    spectator_port=None,
    scene_sampling=None,
    rng_scope=nullcontext,
) -> Any:
    """Build TorchRL collection at the execution site, with the Ray teardown repair.

    Returns:
        A finite collector owning worker-local environment resources.

    Raises:
        ImportError: If reinforcement collector prerequisites are missing.
        ValueError: If an unvalidated Ray collector topology is requested.
    """
    preflight_rl_training(definition, training, device=str(device))
    spec = training.collector
    if scene_sampling is not None and spec.backend != "direct":
        raise ValueError("Scene task sampling requires a direct collector")
    worker_policy = policy
    policy_device = str(device) if spec.policy_device == "auto" else spec.policy_device
    for name, value in (
        ("env_device", spec.env_device),
        ("policy_device", policy_device),
        ("storing_device", spec.storing_device),
    ):
        try:
            selected = torch.device(value)
        except (RuntimeError, TypeError) as error:
            raise ValueError(f"collector.{name} is not a Torch device: {value!r}") from error
        if (
            spec.backend != "ray"
            and selected.type == "cuda"
            and (selected.index or 0) >= torch.cuda.device_count()
        ):
            raise ValueError(f"collector.{name} CUDA device {value!r} is unavailable")
    if spec.backend == "ray":
        gpu_worker = spec.ray is not None and spec.ray.num_gpus == 1
        learner_device = torch.device(device).type
        if learner_device not in {"cpu", "cuda"}:
            raise ValueError("Ray collection requires a CPU/CUDA learner")
        if learner_device == "cuda" and spec.ray is None:
            raise ValueError("A Ray CUDA learner requires explicit Ray placement")
        if not gpu_worker and any(
            torch.device(value).type != "cpu"
            for value in (spec.env_device, spec.storing_device, policy_device)
        ):
            raise ValueError("Ray collection without a GPU reservation requires CPU collectors")
        if learner_device == "cuda":
            # Ray constructs workers before moving the policy to the worker's device.
            worker_policy = deepcopy(policy).cpu()
    try:
        from torchrl.collectors import Collector
    except ImportError as error:
        raise ImportError("Reinforcement collection requires nexuml[robotics]") from error
    context = EnvironmentBuildContext(
        purpose="train",
        seed=training.seed,
        device=spec.env_device,
        worker_rank=rank,
        num_envs=spec.num_envs_per_collector,
        spectator_port=spectator_port,
        scene_sampling=scene_sampling,
    )
    factories = [
        EnvironmentFactory(
            definition.model_copy(deep=True),
            replace(
                context,
                worker_rank=rank * spec.num_collectors + index,
                seed=None
                if context.seed is None
                else (context.seed + (rank * spec.num_collectors + index) * context.num_envs),
            ),
            owns_job_scope=spec.backend != "direct",
            expects_ray_gpu=spec.ray is not None and spec.ray.num_gpus == 1,
            contract=contract,
            rng_scope=rng_scope,
        )
        for index in range(spec.num_collectors)
    ]
    # Direct construction is inside Lightning setup; remote backends receive only factories.
    direct_environment = factories[0]() if spec.backend == "direct" else None
    topology: dict[str, Any] = (
        {}
        if spec.backend == "direct"
        else {"num_collectors": spec.num_collectors, "sync": spec.sync}
    )
    constructor: Any = Collector
    if spec.backend == "ray":
        try:
            from nexuml.reinforcement.ray_collector import _GracefulRayCollector
        except ImportError as error:
            raise ImportError("Ray collection requires nexuml[robotics]") from error
        constructor = cast(Any, _GracefulRayCollector)
        remote_configs: dict[str, Any] = {"num_cpus": 1, "num_gpus": 0}
        ray_init_config: dict[str, Any] = {
            "address": "local",
            "num_cpus": spec.num_collectors,
            "num_gpus": 0,
            "include_dashboard": False,
        }
        if spec.ray is not None:
            from ray._common.ray_option_utils import validate_actor_options

            ray_init_config = _ray_placement_init(spec.ray)
            remote_configs["num_cpus"] = spec.ray.num_cpus
            remote_configs["num_gpus"] = spec.ray.num_gpus
            if spec.ray.resources:
                remote_configs["resources"] = spec.ray.resources
            if spec.ray.label_selector:
                remote_configs["label_selector"] = spec.ray.label_selector
            if spec.ray.py_executable is not None:
                remote_configs["runtime_env"] = {"py_executable": spec.ray.py_executable}
            validate_actor_options(remote_configs, in_options=False)
            topology["admission_timeout_s"] = spec.ray.admission_timeout_s
        # Exception to the front door: override its actor-kill hook, including automatic shutdown.
        topology.update(
            collector_kwargs={"auto_register_policy_transforms": False},
            remote_configs=remote_configs,
            ray_init_config=ray_init_config,
        )
    else:
        topology["backend"] = spec.backend
        # Keep NexuML's environment specs unchanged instead of opting into v0.15 transforms.
        topology["auto_register_policy_transforms"] = False
        placement = {
            torch.device(role) for role in (spec.env_device, policy_device, spec.storing_device)
        }
        if (
            spec.backend == "process"
            and all(role.type == "cuda" for role in placement)
            and (len({role.index or 0 for role in placement}) == 1)
        ):
            # Native CUDA simulators share the default stream. Fence the batch before IPC.
            topology.update(no_cuda_sync=True, post_collect_hook=_finish_cuda_batch)
    collector = None
    warmup = getattr(training.algorithm, "warmup_frames", 0)
    if warmup:
        topology["init_random_frames"] = warmup
    try:
        collector = constructor(
            direct_environment if direct_environment is not None else factories,
            policy=worker_policy,
            **topology,
            frames_per_batch=training.frames_per_batch,
            total_frames=training.total_frames,
            env_device=spec.env_device,
            storing_device=spec.storing_device,
            policy_device=policy_device,
        )
        if spec.backend == "ray":
            synchronize_policy(collector, policy)
        return collector
    except BaseException:
        if collector is not None:
            collector.shutdown()
        elif direct_environment is not None:
            direct_environment.close()
        raise


class TaskBatchCollector:
    """Run one direct collector at a time over complete task batches."""

    def __init__(self, tasks, segments, policy, device, rank, *, contract, rng_scope=nullcontext):
        self.tasks = tasks
        self.segments = segments
        self.rollout_policy = policy
        self.device = device
        self.rank = rank
        self.contract = contract
        self.rng_scope = rng_scope
        self.current_task = None
        self._active = None

    @property
    def policy(self):
        if self._active is None:
            raise RuntimeError("Task collector has no active segment")
        return self._active.policy

    def update_policy_weights_(self, weights):
        if self._active is None:
            raise RuntimeError("Task collector has no active segment")
        self._active.update_policy_weights_(weights)

    def __iter__(self):
        for task, settings in self.segments:
            frames = settings.frames_per_batch
            self.current_task = task
            self._active = build_collector(
                self.tasks[task],
                settings,
                self.rollout_policy,
                self.device,
                self.rank,
                contract=self.contract,
                rng_scope=self.rng_scope,
            )
            try:
                rollouts = iter(self._active)
                for _ in range(settings.total_frames // frames):
                    batch = next(rollouts, None)
                    if batch is None or batch.numel() != frames or batch.names[-1] != "time":
                        raise RuntimeError(
                            "Task collector did not produce its full on-policy batch"
                        )
                    yield batch
            except BaseException as error:
                try:
                    self.shutdown()
                except BaseException as cleanup:
                    error.add_note(f"Task collector cleanup also failed: {cleanup}")
                raise
            else:
                self.shutdown()

    def shutdown(self):
        if self._active is not None:
            collector, self._active = self._active, None
            collector.shutdown()


class RolloutDataset(IterableDataset):
    """Each iteration requests one rollout; no hidden epoch-hook collection."""

    def __init__(self, collector, batches, *, rank_batch=None, remaining_batches=0, device=None):
        super().__init__()
        self.collector = collector
        self.batches = batches
        self.rank_batch = rank_batch
        self.remaining_batches = remaining_batches
        self.device = device

    def __len__(self):
        # Disables Lightning lookahead before policy synchronization.
        # ponytail: batch upper bound; use backend-rounded lengths if exact counts are needed.
        return self.batches

    def __iter__(self):
        if self.rank_batch is None:
            yield from self.collector
            return
        rollouts = iter(self.collector)
        for _ in range(self.remaining_batches):
            with collective_guard(self.device, "rollout collection"):
                batch = next(rollouts, None)
                if batch is None or batch.numel() != self.rank_batch or batch.names[-1] != "time":
                    raise RuntimeError("Rank did not collect its complete on-policy batch")
            yield batch


@contextmanager
def collective_guard(device, phase):
    """Fail every live rank before any proceeds past a rank-local operation.

    Raises:
        RuntimeError: If another rank could not complete this operation.
    """
    failure = None
    try:
        yield
    except BaseException as error:
        failure = error
    rank = torch.distributed.get_rank()
    failed_rank = torch.tensor(rank + 1 if failure is not None else 0, device=device)
    torch.distributed.all_reduce(failed_rank, op=torch.distributed.ReduceOp.MAX)
    if failure is not None:
        raise failure
    if int(failed_rank):
        raise RuntimeError(f"DDP RL {phase} failed on rank {int(failed_rank) - 1}")


def _finish_cuda_batch(batch):
    torch.cuda.synchronize(batch.device)


def synchronize_policy(collector, policy) -> None:
    """Refresh copied policies using the installed TorchRL weight-update API."""
    collector.update_policy_weights_(TensorDict.from_module(policy).data)
