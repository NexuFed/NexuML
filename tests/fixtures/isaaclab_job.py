"""Fresh-process helpers for opt-in Isaac integration tests, not a training entrypoint."""

import importlib.abc
import json
from pathlib import Path
import sys
from typing import Any, cast


def _equal(left, right):
    import torch

    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left.cpu(), right.cpu())
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_equal(left[key], right[key]) for key in left)
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    return left == right


def _infer(output):
    custom_runtime_modules = {
        "nexuml_library.environments._isaaclab_tasks",
        "nexuml_library.environments._isaaclab_runtime",
        "nexuml_library.environments._isaaclab_viser",
        "nexuml_library.environments._isaaclab_sensors",
    }

    class BlockOptional(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            first = fullname.split(".")[0]
            if (
                fullname in custom_runtime_modules
                or first.startswith(("isaaclab", "isaacsim"))
                or first
                in {
                    "omni",
                    "pxr",
                    "torchrl",
                    "viser",
                    "newton",
                    "PIL",
                    "imageio",
                    "imageio_ffmpeg",
                    "moviepy",
                    "av",
                    "nexuml",
                    "nexuml_library",
                }
            ):
                raise ImportError("optional inference runtime blocked: " + fullname)

    sys.meta_path.insert(0, BlockOptional())
    import torch
    from tensordict import TensorDict
    from torch.package import PackageImporter

    source = Path(__file__).resolve().parents[2]
    source_paths = {source, source / "src", source / "library/src", Path(__file__).resolve().parent}
    sys.path[:] = [p for p in sys.path if p and Path(p).resolve() not in source_paths]

    observation = TensorDict(
        torch.load(output / "observation.pt", weights_only=True), batch_size=[2]
    )
    expected = torch.load(output / "expected.pt", weights_only=True)
    payload = PackageImporter(str(output / "policy/pipeline.package")).load_pickle(
        "nexuml_export", "artifact.pkl"
    )
    policy = payload["policy"]
    with torch.no_grad():
        actual = policy(observation, deterministic=True)["action"]
    assert torch.equal(actual, expected)
    assert torch.isfinite(actual).all()
    if policy.contract.action_space == "discrete":
        assert actual.dtype == torch.int64 and actual.shape == (2,)
        assert ((actual >= 0) & (actual < policy.contract.actions["action"].num_values)).all()
    else:
        assert (actual.abs() <= 1).all()
    assert not payload["training_state"]
    if (output / "sensor-sequence.pt").exists():
        sequence = torch.load(output / "sensor-sequence.pt", weights_only=True)
        state = policy.initialize_state((2,)) if policy.processor is not None else None
        for index, reference in enumerate(sequence):
            raw = TensorDict(reference["raw"], batch_size=(2,))
            processed = TensorDict(reference["processed"], batch_size=(2,))
            if state is not None:
                result, state = policy.step(raw, state)
                assert _equal(state.to_dict(), reference["state"])
            else:
                result = policy(processed)
                try:
                    policy(raw)
                except ValueError:
                    pass
                else:
                    raise AssertionError("External processing accepted raw frames")
            torch.testing.assert_close(result["action"], reference["action"], rtol=0, atol=0)
            if index == 0 and state is not None:
                state = policy.reset_state(state, torch.tensor([True, False]))
        print("PORTABLE_NATIVE_SENSOR_SEQUENCE_SELECTED_RESET_PARITY", flush=True)
    assert not any(
        name.split(".")[0]
        in {
            "isaaclab",
            "isaacsim",
            "omni",
            "pxr",
            "torchrl",
            "viser",
            "newton",
            "PIL",
            "imageio",
            "imageio_ffmpeg",
            "moviepy",
            "av",
        }
        for name in sys.modules
    )
    assert custom_runtime_modules.isdisjoint(sys.modules)
    print("EXACT_PORTABLE_CPU_INFERENCE_VERIFIED", flush=True)


def _train(task, stage, root):
    assert stage in {"train", "rounded", "interrupt", "terminate", "resume", "complete"}
    from lightning.pytorch.callbacks import Callback
    import torch
    from tensordict import TensorDict

    from nexuml.core.export import export_package
    from nexuml.reinforcement.collector import RolloutDataset
    from nexuml.training.lightning import NexuSession
    from nexuml.training.reinforcement import NexuRLLightningModule
    from nexuml_library.environments import _isaaclab_runtime as runtime
    from nexuml_library.scenarios.reinforcement.isaaclab import (
        isaac_cartpole_ppo,
        isaac_franka_reach_ppo,
    )
    from nexuml_library.scenarios.reinforcement.isaaclab_custom import (
        isaac_custom_cartpole_ppo,
        isaac_custom_direct_cartpole_ppo,
    )
    from nexuml_library.scenarios.reinforcement.isaaclab_categorical import (
        isaac_categorical_cartpole_ppo,
    )
    from nexuml_library.scenarios.reinforcement import isaaclab_sensors
    from functools import partial

    output = root / stage
    output.mkdir(parents=True, exist_ok=True)
    factories = {
        "cartpole": isaac_cartpole_ppo,
        "cartpole-newton": isaac_cartpole_ppo,
        "cartpole-ovphysx": isaac_cartpole_ppo,
        "cartpole-direct": isaac_cartpole_ppo,
        "franka": isaac_franka_reach_ppo,
        "custom": isaac_custom_cartpole_ppo,
        "custom-direct": isaac_custom_direct_cartpole_ppo,
        "categorical": isaac_categorical_cartpole_ppo,
    }
    for family in ("rgb", "depth", "segmentation", "mixed"):
        for owner in ("package", "external"):
            factories[f"{family}-{owner}"] = partial(
                getattr(isaaclab_sensors, f"isaac_{family}_cartpole_ppo"), processing_owner=owner
            )
    factory = factories[task]
    sensor_job = task.endswith(("-package", "-external"))
    saved = None
    if stage in {"resume", "complete"}:
        checkpoint = root / (
            "interrupt/intermediate.ckpt" if stage == "resume" else "resume/complete.ckpt"
        )
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        session = NexuSession.from_trainer_checkpoint(
            checkpoint, log_dir=output, enable_progress_bar=False
        )
    else:
        scenario = factory(
            total_frames=193 if stage == "rounded" else 256,
            frames_per_batch=64 if sensor_job else 128,
            num_envs=4 if sensor_job else 8,
        )
        if task in {"cartpole-newton", "cartpole-ovphysx"}:
            scenario.interaction.environment = scenario.interaction.environment.model_copy(
                update={"physics": "ovphysx" if task == "cartpole-ovphysx" else "newton_mjwarp"}
            )
        elif task == "cartpole-direct":
            from nexuml_library.scenarios.reinforcement.isaaclab_state_task import (
                reference_environment,
            )

            scenario.interaction.environment = reference_environment(
                task="Isaac-Cartpole-Direct",
                physics="newton_mjwarp",
            )
        scenario.training.algorithm = scenario.training.algorithm.model_copy(
            update={"update_epochs": 1, "minibatch_size": 64}
        )
        session = NexuSession(scenario, log_dir=output, enable_progress_bar=False)
    module = session.lightning_module
    assert isinstance(module, NexuRLLightningModule)
    before = torch.nn.utils.parameters_to_vector(module.policy.parameters()).detach().cpu().clone()
    critic_before = (
        torch.nn.utils.parameters_to_vector(module.algorithm.critic.parameters())
        .detach()
        .cpu()
        .clone()
    )
    batch_frames = module.training_spec.frames_per_batch
    count = module.training_spec.collector.num_envs_per_collector
    initial_frames = int(module.frames)
    shapes, collected_after, finalized = [], [], []

    class Boundary(Callback):
        def on_train_start(self, trainer, pl_module):
            """Prove learning state is restored before another rollout is updated."""
            if saved is not None:
                assert _equal(pl_module.state_dict(), saved["state_dict"])
                assert _equal(
                    [optimizer.state_dict() for optimizer in trainer.optimizers],
                    saved["optimizer_states"],
                )
                print("ACTOR_CRITIC_OPTIMIZERS_COUNTERS_RESTORED", flush=True)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            """Save an intermediate state and intentionally fail the first process.

            Raises:
                RuntimeError: To test checkpoint recovery and failed-job cleanup.
            """
            if task == "custom" and stage == "interrupt":
                assert runtime._active_runtime is not None
                native = runtime._active_runtime
                assert native.resolved_task == "NexuML-Custom-Cartpole"
                assert native.native.cfg.episode_length_s == 2.0
                assert native.native.cfg.scene.env_spacing == 3.0
                assert native.native.num_envs == 8
                print("ACTUAL_CUSTOM_TASK_CONFIG_VERIFIED", flush=True)
            if stage in {"interrupt", "terminate"}:
                assert int(pl_module.frames) == batch_frames
                trainer.save_checkpoint(output / "intermediate.ckpt")
                if stage == "terminate":
                    import os
                    import signal

                    os.kill(os.getpid(), signal.SIGTERM)
                    raise AssertionError("SIGTERM did not interrupt the Python job")
                raise RuntimeError("intentional checkpoint interruption")

    getattr(session.trainer, "callbacks").append(Boundary())
    loggers = session.trainer_loggers
    assert isinstance(loggers, list) and loggers
    for logger in loggers:
        original_finalize = logger.finalize

        def finalize(status, original=original_finalize):
            original(status)
            finalized.append(status)

        logger.finalize = finalize
    original_update = module.algorithm.update
    original_iteration = RolloutDataset.__iter__
    raw_samples = []
    original_state = runtime._IsaacLabRuntime._state

    def snapshot(native, observations):
        raw = original_state(native, observations)
        if sensor_job and len(raw_samples) < 3:
            raw_samples.append(raw[:2].detach().cpu().clone())
        return raw

    setattr(runtime._IsaacLabRuntime, "_state", snapshot)

    def iterate(dataset):
        for rollout in original_iteration(dataset):
            collected_after.append(int(module.batches))
            yield rollout

    setattr(RolloutDataset, "__iter__", iterate)

    def update(rollout, **kwargs):
        assert tuple(rollout.batch_size) == (count, batch_frames // count)
        assert rollout.device == torch.device("cuda:0")
        assert rollout["action"].is_cuda
        for key in module.policy.contract.observations:
            assert rollout["next", key].is_cuda and torch.isfinite(rollout["next", key]).all()
        module.policy._validate_fields(rollout, module.policy.contract.actions, "Collected action")
        learner = list(module.algorithm.rollout_policy.parameters())
        active_collector = module._collector
        assert active_collector is not None
        collector = list(active_collector.policy.parameters())
        assert len(learner) == len(collector)
        assert all(torch.equal(a, b) for a, b in zip(learner, collector))
        with torch.no_grad():
            samples = rollout.reshape(-1)
            samples.names = ["sample"]
            distribution = module.algorithm.rollout_policy.get_dist(samples)
            torch.testing.assert_close(
                distribution.log_prob(samples["action"]),
                samples["action_log_prob"],
                rtol=1e-4,
                atol=1e-5,
            )
        shapes.append(list(rollout.batch_size))
        metrics = original_update(rollout, **kwargs)
        assert all(torch.isfinite(torch.as_tensor(value)).all() for value in metrics.values()), (
            metrics
        )
        assert all(torch.isfinite(parameter).all() for parameter in module.policy.parameters())
        assert all(
            torch.isfinite(parameter).all() for parameter in module.algorithm.critic.parameters()
        )
        return metrics

    module.algorithm.update = update
    try:
        result = session.run()
    finally:
        assert module._collector is None and finalized
        if stage in {"interrupt", "terminate"}:
            assert finalized and set(finalized) == {"failed"}
            assert int(module.frames) == batch_frames and len(shapes) == 1
            print("INTERRUPTED_CHECKPOINT_AND_FAILED_LOGGER_FINALIZED", flush=True)
    assert finalized == ["success"]
    total_batches = 256 // batch_frames
    assert int(module.frames) == 256 and int(module.batches) == total_batches
    assert all(torch.isfinite(value).all() for value in result.trainer.logged_metrics.values())
    if stage == "complete":
        assert not shapes and runtime._process_launcher is None and runtime._active_runtime is None
        print("COMPLETED_BUDGET_NO_SIMULATOR", flush=True)
    else:
        assert len(shapes) == total_batches - (1 if stage == "resume" else 0)
        assert collected_after == list(range(1 if stage == "resume" else 0, total_batches))
        after = torch.nn.utils.parameters_to_vector(module.policy.parameters()).detach().cpu()
        assert not torch.equal(before, after)
        critic_after = (
            torch.nn.utils.parameters_to_vector(module.algorithm.critic.parameters()).detach().cpu()
        )
        assert not torch.equal(critic_before, critic_after)
        result.trainer.save_checkpoint(output / "complete.ckpt")
        policy = result.policy
        assert policy is not None
        policy.cpu()
        observation = TensorDict(
            {
                key: torch.zeros(2, *field.shape)
                for key, field in policy.contract.observations.items()
            },
            batch_size=[2],
        )
        with torch.no_grad():
            expected = policy(observation, deterministic=True)["action"]
        torch.save(observation.to_dict(), output / "observation.pt")
        torch.save(expected, output / "expected.pt")
        if sensor_job:
            assert len(raw_samples) == 3
            _save_sensor_sequence(policy, raw_samples, output)
        export_package(policy, output / "policy", lightning_module=module, trainer=result.trainer)
    print(
        json.dumps(
            {
                "task": task,
                "stage": stage,
                "initial_frames": initial_frames,
                "frames": int(module.frames),
                "batches": int(module.batches),
                "rollouts": shapes,
                "collected_after_batches": collected_after,
                "logger_status": finalized,
                "process_launcher_allocated": runtime._process_launcher is not None,
            }
        ),
        flush=True,
    )
    print("ROUNDTRIP_STAGE_VERIFIED", flush=True)


def _save_sensor_sequence(policy, samples, output):
    import torch
    from nexuml.core.components import LayerBuildContext
    from nexuml_library.layers.processing.sensor_history import SensorHistoryProcessor

    fields = policy.contract.observations
    processor = SensorHistoryProcessor().build(
        LayerBuildContext(
            input_sizes={key: field.shape for key, field in fields.items()},
            keys_in=list(fields),
            keys_out=list(fields),
            metadata={
                "interaction_contract": policy.contract.model_dump(mode="json"),
                "execution_owner": "runtime",
            },
        )
    )
    state = processor.initialize_state((2,))
    sequence = []
    with torch.no_grad():
        for index, raw in enumerate(samples):
            processed, state = processor.step(raw, state)
            sequence.append(
                {
                    "raw": raw.to_dict(),
                    "processed": processed.to_dict(),
                    "state": state.to_dict(),
                    "action": policy(processed)["action"],
                }
            )
            if index == 0:
                state = processor.reset_state(state, torch.tensor([True, False]))
    torch.save(sequence, output / "sensor-sequence.pt")


def _cancel_replay(root):
    import os
    import runpy
    import signal

    from nexuml_library.environments._isaaclab_runtime import _IsaacLabRuntime

    original = _IsaacLabRuntime.render_frame
    calls = 0

    def render(runtime):
        nonlocal calls
        frame = original(runtime)
        calls += 1
        if calls == 2:
            os.kill(os.getpid(), signal.SIGTERM)
        return frame

    setattr(_IsaacLabRuntime, "render_frame", render)
    logging = {
        "tensorboard": None,
        "mlflow": {
            "tracking_uri": f"sqlite:///{root / 'cancel-replay.db'}",
            "artifact_location": str(root / "cancel-artifacts"),
            "auto_nested_runs": False,
        },
    }
    sys.argv = [
        "nexuml",
        "evaluate",
        str(root / "train/policy"),
        "--device",
        "cuda:0",
        "-O",
        "policy_evaluation.episodes=1",
        "-O",
        "policy_evaluation.max_steps_per_episode=8",
        "-O",
        "policy_evaluation.video.enabled=true",
        "-O",
        "logging=" + json.dumps(logging),
    ]
    runpy.run_module("nexuml", run_name="__main__", alter_sys=True)


def _cancel_native():
    import asyncio

    from nexuml.core.components import EnvironmentBuildContext
    from nexuml_library.scenarios.reinforcement.isaaclab_state_task import reference_environment

    runtime = reference_environment().build(
        EnvironmentBuildContext(purpose="eval", device="cuda:0", num_envs=1, seed=17)
    )
    try:
        runtime.reset()
    finally:
        runtime.close()
    print("NATIVE_RUNTIME_CLOSED_BEFORE_ASYNC_CANCEL", flush=True)
    raise asyncio.CancelledError()


def _placement(config):
    from contextlib import nullcontext
    from unittest.mock import patch

    import torch
    from lightning.pytorch.callbacks import Callback

    from nexuml.core.config import ResolvedConfig
    from nexuml.core.types import ReinforcementLearningSpec
    from nexuml.execution import run
    from nexuml.training.reinforcement import NexuRLLightningModule
    from nexuml_library.environments._isaaclab_runtime import _IsaacLabRuntime
    from nexuml_library.reinforcement.algorithms.ppo import PPO

    scenario = ResolvedConfig.load(config).to_scenario()
    training = scenario.training
    assert isinstance(training, ReinforcementLearningSpec) and isinstance(training.devices, str)
    algorithm = training.algorithm
    assert isinstance(algorithm, PPO)
    spec = training.collector
    storing = torch.device(spec.storing_device)
    inference = torch.device(spec.policy_device)
    learner = torch.device(f"cuda:{training.devices.rstrip(',')}")
    transfer = NexuRLLightningModule.transfer_batch_to_device
    check_terminal = scenario.name == "isaac-cartpole-ppo"
    assert scenario.interaction is not None
    check_rgb = "rgb" in scenario.interaction.environment.describe().observations
    privilege = tuple(scenario.interaction.environment.describe().critic_observations)
    native_step = _IsaacLabRuntime.step
    stepped_frames = 0
    first_final = None
    native_rgb = []

    def step(runtime, action):
        nonlocal stepped_frames, first_final
        if check_terminal and not stepped_frames:
            # End one episode by leaving the track and another by timeout.
            native = runtime.native
            robot = native.scene["robot"]
            joint_ids, _ = robot.find_joints("slider_to_cart")
            positions = robot.data.joint_pos.torch.clone()
            positions[0, joint_ids] = 3.5
            positions[1, joint_ids] = 2.0
            robot.write_joint_position_to_sim_index(position=positions)
            robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(positions))
            native.episode_length_buf[1] = native.max_episode_length - 1
        transition = native_step(runtime, action)
        if check_terminal and not stepped_frames:
            first_final = transition.observation["observation"].clone()
        if check_rgb:
            frame = transition.observation["rgb"]
            assert frame.device == torch.device(spec.env_device)
            native_rgb.append(frame.clone())
        stepped_frames += action.numel()
        return transition

    def checked_transfer(module, batch, device, dataloader_idx):
        assert all(tensor.device == storing for tensor in batch.values(True, True))
        moved = transfer(module, batch, device, dataloader_idx)
        assert all(tensor.device == learner for tensor in moved.values(True, True))
        if storing != learner:
            for key, tensor in batch.items(True, True):
                torch.testing.assert_close(tensor, moved[key], rtol=0, atol=0, check_device=False)
        return moved

    class Placement(Callback):
        batches = 0
        gae_batches = 0
        rgb_reset_differences = 0
        initial_critic = None
        initial_actor = None

        def check_gae(self, gae, _args, batch):
            assert batch.batch_size == (
                spec.num_envs_per_collector,
                training.frames_per_batch // spec.num_envs_per_collector,
            )
            value = batch["state_value"]
            advantage = batch["advantage"]
            assert advantage.device == learner
            following = batch["next"]
            done, term = following["done"], following["terminated"]
            assert torch.equal(done, term | following["truncated"])
            next_value = following["state_value"]
            if self.gae_batches == 0:
                ending = following[:2, 0].exclude("state_value").clone()
                ending_value = gae.value_network(ending)["state_value"]
                torch.testing.assert_close(next_value[:2, 0], ending_value)
            gamma, lmbda = algorithm.gamma, algorithm.gae_lambda
            delta = following["reward"] + gamma * (~term) * next_value - value
            expected = delta.clone()
            for t in range(delta.shape[1] - 2, -1, -1):
                expected[:, t] += gamma * lmbda * (~done[:, t]) * expected[:, t + 1]
            torch.testing.assert_close(advantage, expected)
            torch.testing.assert_close(batch["value_target"], expected + value)
            self.gae_batches += 1

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            collector = pl_module._collector
            actor = pl_module.algorithm.rollout_policy
            if check_terminal and self.batches == 0:
                term = batch["next", "terminated"][:, 0, 0]
                trunc = batch["next", "truncated"][:, 0, 0]
                assert term.tolist() == [True, False, False, False]
                assert trunc.tolist() == [False, True, False, False]
                ending = batch["next", "observation"][:, 0]
                torch.testing.assert_close(ending, first_final, rtol=0, atol=0, check_device=False)
                assert (ending[:2] != batch["observation"][:2, 1]).any(dim=-1).all()
            if check_rgb:
                rgb = batch["rgb"]
                following = batch["next"]
                ending = following["rgb"]
                assert rgb.dtype == ending.dtype == torch.float32 and rgb.shape[-3:] == (6, 32, 32)
                torch.testing.assert_close(
                    ending, torch.stack(native_rgb, dim=1), rtol=0, atol=0, check_device=False
                )
                native_rgb.clear()
                timeout = following["truncated"][:, :-1, 0]
                assert timeout.any()
                self.rgb_reset_differences += (
                    (ending[:, :-1][timeout] != rgb[:, 1:][timeout]).flatten(1).any(1).sum().item()
                )
            if self.batches == 0 and (check_terminal or check_rgb):
                pl_module.algorithm.gae.register_forward_hook(self.check_gae)
            assert collector.env_device == torch.device(spec.env_device)
            assert all(p.device == inference for p in collector.policy.parameters())
            assert all(p.device == learner for p in pl_module.algorithm.critic.parameters())
            torch.testing.assert_close(
                collector.policy.state_dict(),
                actor.state_dict(),
                rtol=0,
                atol=0,
                check_device=False,
            )
            with torch.no_grad():
                samples = batch.reshape(-1)
                samples.names = ["sample"]
                torch.testing.assert_close(
                    actor.get_dist(samples).log_prob(samples["action"]),
                    samples["action_log_prob"],
                    rtol=1e-4,
                    atol=1e-5,
                )
                if privilege:
                    assert set(pl_module.algorithm.critic.in_keys) == set(privilege)
                    for key in privilege:
                        assert batch[key].device == learner and batch["next", key].device == learner
                    torch.testing.assert_close(
                        actor.get_dist(samples.exclude(*privilege)).log_prob(samples["action"]),
                        samples["action_log_prob"],
                        rtol=1e-4,
                        atol=1e-5,
                    )
                    if self.initial_critic is None:
                        self.initial_critic = torch.nn.utils.parameters_to_vector(
                            pl_module.algorithm.critic.parameters()
                        ).cpu()
                        self.initial_actor = torch.nn.utils.parameters_to_vector(
                            actor.parameters()
                        ).cpu()
            self.batches += 1

    proof = Placement()
    with (
        patch.object(NexuRLLightningModule, "transfer_batch_to_device", checked_transfer),
        patch.object(_IsaacLabRuntime, "step", step)
        if (check_terminal or check_rgb)
        else nullcontext(),
    ):
        result = run(scenario, observer=proof, enable_progress_bar=False)
    assert proof.batches == 2 and result.trainer.global_step == 8
    assert result.lightning_module.fit_device == str(learner)
    assert result.lightning_module._collector is None
    if check_terminal or check_rgb:
        assert proof.gae_batches == proof.batches and stepped_frames == training.total_frames
    if check_terminal:
        print("NATIVE_PPO_TERMINAL_AND_GAE_VERIFIED", flush=True)
    if check_rgb:
        assert proof.rgb_reset_differences > 0
        print("NATIVE_PPO_RGB_TERMINAL_AND_GAE_VERIFIED", flush=True)
    if privilege:
        trained = result.lightning_module.algorithm
        for before, module in (
            (proof.initial_critic, trained.critic),
            (proof.initial_actor, trained.rollout_policy),
        ):
            after = torch.nn.utils.parameters_to_vector(module.parameters()).detach().cpu()
            assert before is not None and not torch.equal(before, after)
        print("NATIVE_ASYMMETRIC_PPO_VERIFIED", flush=True)
    print("NATIVE_PPO_PLACEMENT_AND_ON_POLICY_PARITY_VERIFIED", flush=True)


def _local_fit_round(output):
    from unittest.mock import patch

    from lightning.pytorch.callbacks import Callback
    import torch

    from nexuml.core.compiler import compile
    from nexuml.core.policy import CompiledPolicy
    from nexuml.training import local_fit, local_fit_manifest
    from nexuml.training.lightning import NexuSession
    from nexuml.training.local_fit import _state_hash
    from nexuml_library.scenarios.reinforcement.isaaclab_custom import (
        isaac_custom_direct_cartpole_ppo,
    )

    scenario = isaac_custom_direct_cartpole_ppo(1152, 128, 8)
    scenario.training.algorithm = scenario.training.algorithm.model_copy(
        update={"update_epochs": 1, "minibatch_size": 64}
    )
    torch.manual_seed(17)
    base = CompiledPolicy.from_pipeline(compile(scenario)).state_dict()
    scope = tuple(name for name in base if name.endswith("model.4.bias"))
    if output.name == "2":
        base[scope[0]][0] += 0.125
    version = f"round-{output.name}"
    manifest = local_fit_manifest(scenario, base, trainable_names=scope, global_version=version)
    base_hash = manifest["base"]["tensor_sha256"]

    class FirstRollout(Callback):
        critic = None
        observed = False

        def on_train_start(self, trainer, pl_module):
            assert _state_hash(pl_module.policy.state_dict()) == base_hash
            assert trainer.global_step == 0 and not any(opt.state for opt in trainer.optimizers)
            self.critic = _state_hash(pl_module.algorithm.critic.state_dict())

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            if batch_idx:
                return
            assert _state_hash(pl_module.policy.state_dict()) == base_hash
            with torch.no_grad():
                samples = batch.reshape(-1)
                samples.names = ["sample"]
                distribution = pl_module.algorithm.rollout_policy.get_dist(samples)
                torch.testing.assert_close(
                    distribution.log_prob(samples["action"]),
                    samples["action_log_prob"],
                    rtol=1e-4,
                    atol=1e-5,
                )
            self.observed = True

    capture = FirstRollout()
    fit = NexuSession.fit

    def with_oracle(session):
        getattr(session.trainer, "callbacks").append(capture)
        result = fit(session)
        assert session.lightning_module._collector is None
        return result

    with patch.object(NexuSession, "fit", with_oracle):
        result = local_fit(
            trusted_recipe=scenario,
            initial_tensors=base,
            model_manifest=manifest,
            budget={"frames": 1024},
            seed=0,
            trainable_names=scope,
            device="cuda:0",
            global_version=version,
        )
    from isaaclab.sim import SimulationContext

    assert SimulationContext.instance() is None
    assert capture.observed and capture.critic
    assert set(result.updated_tensors) == set(base)
    assert [
        name for name, value in result.updated_tensors.items() if not torch.equal(value, base[name])
    ] == list(scope)
    assert result.train_windows == 0 and result.episodes >= 8
    assert all(
        value.device.type == "cpu" and torch.isfinite(value).all()
        for value in result.updated_tensors.values()
    )
    receipt = result.provenance
    assert receipt["model_manifest"] == manifest
    assert receipt["frames"] == 1024 and receipt["minibatch_updates"] == 16
    assert receipt["optimizer_steps"] == 32 and receipt["completed_episodes"] == result.episodes
    assert receipt["updated_tensor_sha256"] == _state_hash(result.updated_tensors)
    output.mkdir()
    (output / "fit.json").write_text(json.dumps(receipt) + "\n")
    (output / "oracle.json").write_text(json.dumps({"critic": capture.critic}) + "\n")


def _configure_episode_cartpole(cfg: Any, *, output_dir: str) -> None:
    from nexuml_library.environments.isaaclab_recording import configure_episode_recording
    from nexuml_library.scenarios.reinforcement.isaaclab_sensor_cartpole_task import (
        configure_sensor_cartpole,
    )

    configure_sensor_cartpole(cfg, modalities=["rgb"], width=32, height=32)
    cfg.events.reset_cart_position.params["position_range"] = (0.25, 0.26)
    configure_episode_recording(
        cfg,
        output=output_dir,
        observations={"rgb": ("images", "rgb"), "state": ("policy",)},
        channels_last=("rgb",),
        max_steps=8,
    )


def _record_episodes(output):
    import torch

    from isaaclab_job import _configure_episode_cartpole
    from nexuml.core.compiler import compile
    from nexuml.core.export import export_package, load_inference_package
    from nexuml.core.policy import CompiledPolicy
    from nexuml.core.types import PolicyEvaluationSpec
    from nexuml.evaluation.policy import evaluate_policy
    from nexuml_library.environments.isaaclab import isaac_task_config
    from nexuml_library.scenarios.reinforcement.isaaclab_sensors import isaac_rgb_cartpole_ppo

    scenario = isaac_rgb_cartpole_ppo()
    policy_path = output / "policy"
    export_package(CompiledPolicy.from_pipeline(compile(scenario)), policy_path)
    policy, _, metadata = load_inference_package(policy_path)
    assert metadata["artifact_kind"] == "policy"
    assert not (policy_path / "lightning.ckpt").exists()
    definition = scenario.interaction.environment
    scenario.interaction.environment = definition.model_copy(
        update={
            "task_config": isaac_task_config(
                _configure_episode_cartpole, output_dir=str(output / "recording")
            )
        }
    )
    scenario.policy_evaluation = PolicyEvaluationSpec(
        episodes=2, seed=10000, max_steps_per_episode=8
    )
    policy = policy.to(torch.device("cuda:0"))
    metrics = evaluate_policy(cast(CompiledPolicy, policy), scenario)
    assert metrics["eval/policy/episodes"] == 2


def _rerender_episodes(output):
    from nexuml_library.environments.isaaclab_replay import rerender_episode_rgb
    from nexuml_library.scenarios.reinforcement.isaaclab_sensors import isaac_rgb_cartpole_ppo

    scenario = isaac_rgb_cartpole_ppo(processing_owner="external")
    rerender_episode_rgb(
        scenario.interaction.environment,
        output / "without-rgb.hdf5",
        output / "restored.hdf5",
        camera_keys=("rgb",),
        seed=10000,
        device="cuda:0",
    )


if __name__ == "__main__":
    reference, phase, directory = sys.argv[1:]
    task_root = Path(directory) / reference
    if phase == "infer":
        _infer(task_root / "resume")
    elif phase == "cancel-replay":
        _cancel_replay(task_root)
    elif phase == "cancel-native":
        _cancel_native()
    elif phase == "placement":
        _placement(Path(directory))
    elif phase == "record":
        _record_episodes(Path(directory))
    elif phase == "rerender":
        _rerender_episodes(Path(directory))
    elif phase == "local-fit":
        _local_fit_round(task_root)
    elif phase.startswith("paired-"):
        from paired_cartpole import run

        run(reference, phase.removeprefix("paired-"), Path(directory))
    else:
        _train(reference, phase, task_root)
