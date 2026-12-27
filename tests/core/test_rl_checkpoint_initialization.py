"""Strict RL initialization provenance survives continuation and policy export."""

import hashlib
from functools import partial

import pytest
import torch

from nexuml.core.export import export_package, load_inference_package, load_weights
from nexuml.core.serialization import lower_model
from nexuml.core.types import (
    CallbackSpec,
    CheckpointLoadSpec,
    ExportSpec,
    ReinforcementLearningSpec,
)
from nexuml.execution.artifacts import export_local_training
from nexuml.training.lightning import NexuSession, create_runtime_artifacts_from_trainer_checkpoint
from nexuml_library.reinforcement.algorithms.ppo import PPO
from nexuml_library.scenarios.reinforcement.gymnasium import cartpole_ppo


@pytest.mark.requires_optional("torchrl")
@pytest.mark.requires_optional("gymnasium")
@pytest.mark.parametrize("freeze", [False, True])
def test_strict_actor_initialization_survives_rl_continuation_and_export(tmp_path, freeze):
    scenario = cartpole_ppo(total_frames=16, frames_per_batch=16)
    assert isinstance(scenario.training, ReinforcementLearningSpec)
    scenario.training.algorithm = PPO(update_epochs=1, minibatch_size=8)
    session = partial(NexuSession, enable_loggers=False, enable_progress_bar=False)

    parent = session(scenario, log_dir=tmp_path / "parent").fit()
    parent_path = tmp_path / "parent.ckpt"
    parent.trainer.save_checkpoint(parent_path)
    with parent_path.open("rb") as stream:
        parent_identity = {
            "source": str(parent_path.resolve()),
            "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
            "global_step": parent.trainer.global_step,
            "scenario": scenario.name,
            "training_mode": "reinforcement",
        }

    first = next(iter(parent.pipeline.state_dict()))
    selector = CheckpointLoadSpec(
        source=str(parent_path),
        include=[first] if freeze else ["stages.policy.*"],
        freeze_loaded=freeze,
        allow_missing=False,
        allow_shape_mismatch=False,
        require_trainer_checkpoint=True,
        source_sha256=parent_identity["sha256"],
    )
    child = session(
        scenario.model_copy(update={"checkpoint": selector}), log_dir=tmp_path / "child"
    )
    matched = {first} if freeze else set(parent.pipeline.state_dict())
    assert matched
    for key in matched:
        assert torch.equal(child.pipeline.state_dict()[key], parent.pipeline.state_dict()[key])
    result = child.run()
    child_path = tmp_path / "child.ckpt"
    child.trainer.save_checkpoint(child_path)
    provenance = child.lightning_module.hparams["runtime_metadata"]
    assert provenance["initial_checkpoint"] == lower_model(selector)
    assert provenance["parent_checkpoint"] == parent_identity
    assert provenance["load_report"] == child.runtime.load_report
    assert set(provenance["load_report"]["matched"]) == matched
    inventory = provenance["stage_inventory"]["stages"]["policy"]["tensors"]
    assert {name for name, entry in inventory.items() if entry["state"] == "selected"} == matched
    before = {k: v.clone() for k, v in parent.pipeline.state_dict().items()}
    with pytest.raises(ValueError, match="SHA-256"):
        load_weights(parent.pipeline, child_path, checkpoint=selector)
    assert all(torch.equal(value, before[k]) for k, value in parent.pipeline.state_dict().items())
    altered = child.scenario.model_copy(deep=True)
    altered.training.seed = (scenario.training.seed or 0) + 1
    from nexuml.training.reinforcement import validate_rl_continuation

    with pytest.raises(ValueError, match="base seed"):
        validate_rl_continuation(torch.load(child_path, weights_only=False), altered)
    saved = torch.load(child_path, weights_only=False)
    guard = CallbackSpec(factory="lightning.pytorch.callbacks:Callback", required=True)
    saved["hyper_parameters"]["scenario"]["callbacks"] = [lower_model(guard)]
    with pytest.raises(ValueError, match="required callbacks"):
        child.lightning_module.on_load_checkpoint(saved)
    validate_rl_continuation(saved, child.scenario.model_copy(update={"callbacks": [guard]}))
    parent_path.unlink()
    output = tmp_path / "automatic"
    child.scenario.exports = [ExportSpec(output=str(output))]
    export_local_training(result, child.scenario)
    _, _, automatic = load_inference_package(output)
    assert automatic["global_step"] == child.trainer.global_step
    assert automatic["hyper_parameters"]["runtime_metadata"] == provenance
    assert automatic["training_frames"] == 16
    assert not (output / "training_state.pt").exists()
    initial = create_runtime_artifacts_from_trainer_checkpoint(child_path, require_policy=True)
    assert initial.pipeline.resolved_config.checkpoint is None
    assert initial.lightning_module.hparams["runtime_metadata"] == provenance
    assert initial.pipeline.get_parameter(first).requires_grad is not freeze

    continued_scenario = scenario.model_copy(
        update={"training": scenario.training.model_copy(update={"total_frames": 32})}
    )
    resumed = session(continued_scenario, log_dir=tmp_path / "resumed")
    # A fresh module receives provenance through the same restore hook as its learner state.
    assert not resumed.lightning_module.hparams["runtime_metadata"]
    resumed.trainer.fit(resumed.lightning_module, ckpt_path=child_path)
    if freeze:
        assert not resumed.pipeline.get_parameter(first).requires_grad
        assert torch.equal(
            resumed.pipeline.state_dict()[first], parent.pipeline.state_dict()[first]
        )
    resumed_path = tmp_path / "resumed.ckpt"
    resumed.trainer.save_checkpoint(resumed_path)

    restored = create_runtime_artifacts_from_trainer_checkpoint(resumed_path, require_policy=True)
    assert restored.policy is not None
    assert restored.lightning_module.hparams["runtime_metadata"] == provenance
    assert restored.pipeline.resolved_config.checkpoint is None
    package = export_package(restored.policy, tmp_path / "policy", checkpoint_path=resumed_path)
    _, config, metadata = load_inference_package(package)
    assert config.checkpoint is None
    assert metadata["training_frames"] == 32
    assert metadata["checkpoint"]["hyper_parameters"]["runtime_metadata"] == provenance

    # Restoring a run without a parent must also clear any fresh initialization claim.
    child.lightning_module.on_load_checkpoint({"hyper_parameters": parent.lightning_module.hparams})
    assert not child.lightning_module.hparams["runtime_metadata"]
