"""Fit a student to a frozen teacher on the student's own collected states."""

from importlib import import_module
from pathlib import Path
from typing import Any, cast

import torch
from pydantic import Field
from tensordict import TensorDict
from tensordict.nn import TensorDictModuleBase
from torch import nn

from nexuml.core.components import RLAlgorithmBuildContext, RLAlgorithmDefinition
from nexuml.core.discovery import rl_algorithm
from nexuml.core.policy import CompiledPolicy
from nexuml.core.serialization import lower_model
from nexuml.core.types import InteractionContract
from nexuml.evaluation.policy import _validate_evaluation_contract


@rl_algorithm("OnlineDistillation")
class OnlineDistillation(RLAlgorithmDefinition):
    """Supervised action matching on states visited by a continuous student policy."""

    teacher_package: str = Field(min_length=1)
    teacher_inputs: dict[str, str] = Field(min_length=1)
    learning_rate: float = Field(default=3e-4, gt=0)

    def build(self, context: RLAlgorithmBuildContext) -> nn.Module:
        """Bind a trusted local stateless teacher to learner-visible observations.

        Returns:
            The student collector policy and learner-owned frozen teacher.

        Raises:
            ValueError: If the actions or observation mappings are incompatible.
        """
        student = context.contract
        if student.groups or student.action_space != "continuous" or len(student.actions) != 1:
            raise ValueError("Online distillation requires one flat continuous action")
        loader = import_module("nexuml.core.export").load_inference_package
        teacher, _, _ = loader(Path(self.teacher_package).expanduser())
        contract = getattr(teacher, "contract", None)
        stateful = getattr(teacher, "stateful", getattr(teacher, "processor", None) is not None)
        if contract is None or stateful:
            raise ValueError("Online distillation requires a complete stateless teacher policy")
        teacher_contract = InteractionContract.model_validate(lower_model(contract))
        shared = {**student.observations, **student.critic_observations}
        if (
            self.teacher_inputs.keys() != teacher_contract.observations.keys()
            or not set(self.teacher_inputs.values()) <= shared.keys()
        ):
            raise ValueError(
                "Online distillation must map all teacher inputs from declared observations"
            )
        remapped = student.model_copy(
            update={
                "observations": {
                    key: shared[source] for key, source in self.teacher_inputs.items()
                },
                "critic_observations": {},
            }
        )
        _validate_evaluation_contract(teacher_contract, remapped)
        teacher.requires_grad_(False)
        teacher.eval()
        return _DistillationRuntime(self, context.policy, teacher)


class _StudentRollout(TensorDictModuleBase):
    def __init__(self, policy: CompiledPolicy):
        super().__init__()
        self.policy = policy
        input_keys: list[str | tuple[str]] = list(policy.contract.observations)
        output_keys: list[str | tuple[str]] = list(policy.contract.actions)
        self.in_keys = input_keys
        self.out_keys = output_keys

    def forward(self, tensors: TensorDict) -> TensorDict:
        actions = self.policy(tensors.select(*self.in_keys), deterministic=True)
        return tensors.update(actions)


class _DistillationRuntime(nn.Module):
    def __init__(self, spec: OnlineDistillation, student: CompiledPolicy, teacher: nn.Module):
        super().__init__()
        self.definition = spec
        self.rollout_policy = _StudentRollout(student)
        self.teacher = teacher
        self.action_key = next(iter(student.contract.actions))

    def configure_optimizers(self):
        return torch.optim.Adam(self.rollout_policy.parameters(), lr=self.definition.learning_rate)

    def update(self, rollout, *, lightning_module, optimizers):
        visits = rollout.detach().reshape(-1)
        visits.names = [None]
        teacher_inputs = TensorDict(
            {key: visits[source] for key, source in self.definition.teacher_inputs.items()},
            batch_size=visits.batch_size,
        )
        with torch.no_grad():
            self.teacher.eval()
            expert = self.teacher(teacher_inputs, deterministic=True)[self.action_key]
        # The collector owns runtime sensor history; the student receives the processed view.
        student = cast(Any, self.rollout_policy.policy)
        predicted = student(visits.select(*self.rollout_policy.in_keys), deterministic=True)
        loss = torch.nn.functional.mse_loss(predicted[self.action_key], expert)
        (optimizer,) = optimizers
        optimizer.zero_grad()
        lightning_module.manual_backward(loss)
        optimizer.step()
        return {"distillation_loss": loss.detach()}
