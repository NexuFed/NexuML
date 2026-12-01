"""Shared PPO composition for a single native Isaac Lab GPU batch."""

from nexuml.core.components import EnvironmentDefinition
from nexuml.core.types import (
    CollectorSpec,
    InteractionSpec,
    LoggingSpec,
    PipelineSpec,
    PolicySpec,
    RLEvaluationSpec,
    ReinforcementLearningSpec,
    ScenarioSpec,
    TensorBoardSpec,
)

from .algorithms.ppo import PPO


def isaac_ppo(
    name: str,
    definition: EnvironmentDefinition,
    total_frames: int,
    frames_per_batch: int,
    num_envs: int,
    *,
    pipeline: PipelineSpec,
    policy: PolicySpec,
    algorithm: PPO,
) -> ScenarioSpec:
    """Compose PPO with a direct GPU collector sized for the native batch.

    Returns:
        The scenario with the supplied actor, action interpretation and PPO settings.
    """
    return ScenarioSpec(
        name=name,
        pipeline=pipeline,
        interaction=InteractionSpec(environment=definition),
        policy=policy,
        logging=LoggingSpec(tensorboard=TensorBoardSpec()),
        training=ReinforcementLearningSpec(
            algorithm=algorithm,
            total_frames=total_frames,
            frames_per_batch=frames_per_batch,
            accelerator="gpu",
            devices=1,
            seed=0,
            collector=CollectorSpec(
                backend="direct",
                num_collectors=1,
                num_envs_per_collector=num_envs,
                sync=True,
                env_device="cuda:0",
                storing_device="cuda:0",
            ),
            evaluation=RLEvaluationSpec(episodes=0, at_start=False, every_n_frames=None),
        ),
    )
