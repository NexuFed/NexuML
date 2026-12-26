"""Evaluation losses use each layer's declared support, not a shared batch weight."""

import lightning as L
import pytest
import torch
from tensordict import TensorDict
from torch.utils.data import DataLoader

from nexuml.core.config import ResolvedConfig
from nexuml.core.pipeline import CompiledPipeline
from nexuml.training.lightning import NexuLightningModule


class Ordinary(torch.nn.Module):
    def forward(self, x, y):
        return x, y

    def get_epoch_metrics(self, stage):
        return {"accuracy": 0.75}


class Counted(Ordinary):
    def evaluation_loss_counts(self, x_out, y_out):
        return {"score": y_out["n"][0], "empty": 0, "unused": -1}


def module_for(*layers):
    return NexuLightningModule(
        CompiledPipeline(
            stages=torch.nn.ModuleDict({"model": torch.nn.ModuleList(layers)}),
            loss_keys={"score": 2.0, "ordinary": 0.5, "empty": 3.0},
            metric_keys=["accuracy"],
            resolved_config=ResolvedConfig(),
        )
    )


def batch(size, score, n):
    x = TensorDict(
        {
            "score": torch.full((size,), float(score)),
            "ordinary": torch.full((size,), float(size)),
            "empty": torch.full((size,), 12.0),
        },
        [size],
    )
    return x, TensorDict({"n": torch.full((size,), n)}, [size])


@pytest.mark.parametrize("counted", [True, False])
def test_epoch_losses_and_reset(tmp_path, counted):
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        default_root_dir=tmp_path,
    )
    module = module_for(Counted() if counted else Ordinary())
    batches = [batch(2, 1, 6), batch(1, 5, 2), batch(1, 20, 0)]
    for stage, run in (("val", trainer.validate), ("test", trainer.test)):
        for data, score, ordinary in (
            (batches, 2 if counted else 6.75, 1.5),
            ([batch(1, 7, 0)], 0 if counted else 7, 1.0),
        ):
            loader = DataLoader(
                data,  # ty: ignore[invalid-argument-type] prebatched map-style dataset
                batch_size=None,
                collate_fn=lambda item: item,
            )
            result = run(module, dataloaders=loader, verbose=False)[0]
            empty = 0 if counted else 12
            assert result[f"{stage}/score"] == pytest.approx(score)
            assert result[f"{stage}/ordinary"] == pytest.approx(ordinary)
            assert result[f"{stage}/empty"] == pytest.approx(empty)
            assert result[f"{stage}/loss"] == pytest.approx(2 * score + 0.5 * ordinary + 3 * empty)
            assert module.get_stage_metric_results(stage) == {f"{stage}/accuracy": 0.75}


@pytest.mark.parametrize("count", [-1, float("inf"), float("nan")])
def test_invalid_count(count):
    module = module_for(Counted())
    with pytest.raises(ValueError, match="finite nonnegative.*score"):
        module.validation_step(batch(1, 1, count), 0)


def test_duplicate_count():
    module = module_for(Counted(), Counted())
    with pytest.raises(ValueError, match="Duplicate.*score"):
        module.test_step(batch(1, 1, 1), 0)
