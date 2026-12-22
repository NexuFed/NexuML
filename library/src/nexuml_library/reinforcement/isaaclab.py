"""Compose a single native Isaac Lab GPU batch with an explicit learner."""

from nexuml.core.components import EnvironmentDefinition, RLAlgorithmDefinition
from nexuml.core.types import (
    CollectorSpec,
    InteractionSpec,
    LoggingSpec,
    PipelineSpec,
    PolicySpec,
    PolicyEvaluationSpec,
    ReinforcementLearningSpec,
    ScenarioSpec,
    TensorBoardSpec,
)


def isaac_ppo(
    name: str,
    definition: EnvironmentDefinition,
    total_frames: int,
    frames_per_batch: int,
    num_envs: int,
    *,
    pipeline: PipelineSpec,
    policy: PolicySpec,
    algorithm: RLAlgorithmDefinition,
) -> ScenarioSpec:
    """Compose a learner with a direct GPU collector sized for the native batch.

    Returns:
        The scenario with the supplied actor, action interpretation and learner settings.
    """
    return ScenarioSpec(
        name=name,
        pipeline=pipeline,
        interaction=InteractionSpec(environment=definition),
        policy=policy,
        policy_evaluation=PolicyEvaluationSpec(episodes=0),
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
        ),
    )
