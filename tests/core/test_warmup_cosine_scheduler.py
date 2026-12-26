"""Optimizer-update scheduling and checkpoint coverage."""

import math

import lightning as L
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from nexuml import scheduler
from nexuml.core.config import ResolvedConfig
from nexuml.core.pipeline import CompiledPipeline
from nexuml.core.serialization import lower_model
from nexuml.core.types import ScenarioSpec, TrainingSpec
from nexuml.training.lightning import NexuLightningModule
from nexuml_library.training.schedulers import WarmupCosineLR


def _pipeline(spec):
    return CompiledPipeline(
        stages=torch.nn.ModuleDict({"model": torch.nn.Linear(1, 1)}),
        loss_keys={},
        metric_keys=[],
        resolved_config=ResolvedConfig(),
        optimizer_spec={"factory": "torch.optim:SGD", "kwargs": {"lr": 1.0}},
        scheduler_spec=spec.model_dump(),
    )


class _Module(NexuLightningModule):
    def training_step(self, batch, batch_idx):
        return self.pipeline.stages["model"](batch[0]).square().mean()

    def on_fit_start(self):
        pass

    def on_fit_end(self):
        pass


class _Trace(L.Callback):
    def __init__(self):
        self.values = []

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        self.values.append(optimizer.param_groups[0]["lr"])


def _fit(tmp_path, epochs, checkpoint=None):
    spec = scheduler(WarmupCosineLR, warmup_steps=3, max_steps=6, min_lr=0.1)
    spec.interval = "step"
    module = _Module(_pipeline(spec))
    trace = _Trace()
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=epochs,
        accumulate_grad_batches=4,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=[trace],
        default_root_dir=tmp_path,
    )
    loader = DataLoader(TensorDataset(torch.ones(5, 1)), batch_size=1)
    trainer.fit(module, loader, ckpt_path=checkpoint)
    return trainer, trace.values


@pytest.mark.parametrize("cut", [1, 2])
def test_step_trace_accumulation_partial_epoch_and_resume(tmp_path, cut):
    _, full = _fit(tmp_path, 4)
    trainer, first = _fit(tmp_path, cut)
    path = tmp_path / "resume.ckpt"
    trainer.save_checkpoint(path)
    _, rest = _fit(tmp_path, 4, path)
    expected = [
        0.1,
        0.4,
        0.7,
        1.0,
        0.1 + 0.9 * (1 + math.cos(math.pi / 3)) / 2,
        0.1 + 0.9 * (1 + math.cos(2 * math.pi / 3)) / 2,
        0.1,
        0.1,
    ]
    assert full == pytest.approx(expected)
    assert first + rest == pytest.approx(expected)
    assert rest[0] == pytest.approx(expected[2 * cut])


def test_default_epoch_identity_and_legacy_state():
    spec = scheduler(WarmupCosineLR, 2, 4, 0.1)
    assert "interval" not in spec.model_dump()
    pipe = _pipeline(spec)
    opt = pipe.create_optimizer()
    schedule = pipe.create_scheduler(opt)
    assert pipe.scheduler_interval == "epoch"
    values = [opt.param_groups[0]["lr"]]
    for _ in range(5):
        opt.step()
        schedule.step()
        values.append(opt.param_groups[0]["lr"])
    assert values == pytest.approx([0.1, 0.55, 1.0, 0.55, 0.1, 0.1])
    state = schedule.state_dict()
    state.pop("_nexuml_scheduler_interval")
    restored = WarmupCosineLR(opt, 2, 4, 0.1)
    restored.load_state_dict(state)
    assert restored.get_last_lr() == pytest.approx([0.1])


def test_epoch_interval_advances_once_per_epoch(tmp_path):
    module = _Module(_pipeline(scheduler(WarmupCosineLR, 2, 4, 0.1)))
    trace = _Trace()
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=3,
        accumulate_grad_batches=4,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=[trace],
        default_root_dir=tmp_path,
    )
    trainer.fit(module, DataLoader(TensorDataset(torch.ones(5, 1)), batch_size=1))
    assert trace.values == pytest.approx([0.1, 0.1, 0.55, 0.55, 1.0, 1.0])


def test_step_interval_round_trips_in_resolved_scenario():
    spec = scheduler(WarmupCosineLR, warmup_steps=3, max_steps=6, min_lr=0.1)
    spec.interval = "step"
    scenario = ScenarioSpec(name="schedule", training=TrainingSpec(scheduler=spec))
    data = lower_model(scenario)
    assert data["training"]["scheduler"]["interval"] == "step"
    restored = ResolvedConfig.from_yaml(ResolvedConfig.from_scenario(scenario).to_yaml())
    assert isinstance(restored.training, TrainingSpec)
    assert restored.training.scheduler.interval == "step"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"warmup_epochs": 1, "max_epochs": 5, "warmup_steps": 1, "max_steps": 5},
        {"warmup_steps": 1},
        {"max_steps": 5},
        {"warmup_epochs": 1},
        {"warmup_steps": 0, "max_steps": 0},
        {"warmup_steps": 5, "max_steps": 5},
        {"warmup_steps": 6, "max_steps": 5},
        {"warmup_steps": -1, "max_steps": 5},
    ],
)
def test_invalid_horizons(kwargs):
    opt = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=1.0)
    with pytest.raises(ValueError):
        WarmupCosineLR(opt, min_lr=0.1, **kwargs)


@pytest.mark.parametrize(
    ("kwargs", "interval"),
    [
        ({"warmup_steps": 1, "max_steps": 5}, "epoch"),
        ({"warmup_epochs": 1, "max_epochs": 5}, "step"),
    ],
)
def test_interval_unit_mismatch(kwargs, interval):
    spec = scheduler(WarmupCosineLR, min_lr=0.1, **kwargs)
    spec.interval = interval
    pipe = _pipeline(spec)
    with pytest.raises(ValueError, match="interval"):
        pipe.create_scheduler(pipe.create_optimizer())


def test_generic_scheduler_interval_metadata():
    spec = scheduler(torch.optim.lr_scheduler.StepLR, step_size=2)
    spec.interval = "step"
    assert spec.kwargs == {"step_size": 2}
    pipe = _pipeline(spec)
    assert pipe.scheduler_interval == "step"
    assert isinstance(
        pipe.create_scheduler(pipe.create_optimizer()), torch.optim.lr_scheduler.StepLR
    )
