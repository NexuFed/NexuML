"""Check authorized dataset gradients at the ordinary learner's optimizer step."""

from dataclasses import replace

import pytest
import torch

from nexuml.training import (
    EpisodeAssignment,
    EpisodeView,
    FitBudget,
    NexuSession,
    ProximalObjective,
    SampleAssignment,
    SampleView,
)
from nexuml.training.lightning import NexuLightningModule
from test_episode_sampling_fit import Frames, _request
from test_sample_local_fit import RowDataset
from test_session_operations import OrderedEpisodes, _sample_scenario


@pytest.mark.parametrize("kind", ["sample", "episode"])
def test_scoped_fit_gradients_and_frozen_parameter(tmp_path, monkeypatch, kind):
    if kind == "sample":
        scenario = _sample_scenario(tmp_path)
        dataset, owner, authorize_method = RowDataset, None, "authorize"
        indices = (7, 2, 4, 1)
        expected_reads = list(indices)
        features = [[row / 10, 1.0] for row in indices]
        denial = "unauthorized index"
        work_unit = "consumed_samples"
    else:
        scenario = _request(tmp_path)["trusted_recipe"]
        scenario.data.datasets[0].source = OrderedEpisodes(root=str(tmp_path))
        scenario.data.loader.episode_sampling = None
        scenario.data.loader.batch_size = 8
        dataset, owner, authorize_method = Frames, OrderedEpisodes, "bind_episode_view"
        expected_reads = [(episode, frame, "train") for episode in (3, 1) for frame in range(4)]
        features = [[episode / 10, frame / 10] for episode, frame, _ in expected_reads]
        denial = "Unauthorized episode view"
        work_unit = "consumed_windows"

    reads = []
    authorized = False
    read = dataset.__getitem__
    monkeypatch.setattr(dataset, "reads", reads)

    def read_authorized(source, index):
        assert authorized, "Dataset features were read before ownership was validated"
        return read(source, index)

    monkeypatch.setattr(dataset, "__getitem__", read_authorized)
    session = NexuSession(scenario)
    initial = session.describe(include_source=False).start
    (weight,) = (name for name in initial.tensors if name.endswith(".weight"))
    (bias,) = (name for name in initial.tensors if name.endswith(".bias"))
    start = session.describe(trainable_names=(weight,), include_source=False).start
    roles = start.manifest["manifest"]["tensors"]
    assert roles[weight]["role"] == "trainable_parameter"
    assert roles[bias]["role"] == "frozen_parameter"

    if kind == "sample":
        scope = replace(session.sample_metadata("train").scope, allowed_indices=frozenset(indices))
        view = SampleView(scope.source_revision, "train", indices)
        allowed = SampleAssignment(scope, view)
        denied = SampleAssignment(scope, replace(view, indices=(0,)))
        owner = type(scope)
    else:
        view = EpisodeView(source_revision="1" * 64, split="train", episodes=(3, 1))
        allowed = EpisodeAssignment(view)
        denied = EpisodeAssignment(view.model_copy(update={"episodes": (0,)}))

    authorize = getattr(owner, authorize_method)

    def observe_authorization(source, view):
        nonlocal authorized
        result = authorize(source, view)
        authorized = True
        return result

    monkeypatch.setattr(owner, authorize_method, observe_authorization)
    before = {name: tensor.clone() for name, tensor in start.tensors.items()}
    # Gradient-enabled caller tensors make an accidental backward into the reference observable.
    reference = {name: (tensor.detach() + 0.25).requires_grad_() for name, tensor in before.items()}
    original_reference = {name: tensor.detach().clone() for name, tensor in reference.items()}
    coefficient = 0.4
    objective = ProximalObjective(reference, coefficient, stacked_reduction=True)
    options = dict(
        start=start,
        budget=FitBudget(steps=1, exact_steps=True),
        seed=7,
        device="cpu",
        objective=objective,
    )

    steps = []

    def observe_step(module, optimizer):
        parameter = module.pipeline.get_parameter(weight)
        frozen = module.pipeline.get_parameter(bias)
        assert parameter.requires_grad and parameter.grad is not None
        assert not frozen.requires_grad and frozen.grad is None
        torch.testing.assert_close(parameter, before[weight], rtol=0, atol=0)
        steps.append(parameter.grad.detach().clone())

    monkeypatch.setattr(NexuLightningModule, "on_before_optimizer_step", observe_step)
    with pytest.raises(ValueError, match=denial):
        session.fit_once(denied, **options)
    assert not reads and not steps and not authorized

    result = session.fit_once(allowed, **options)
    assert reads[-len(expected_reads) :] == expected_reads
    assert set(reads) == set(expected_reads)
    assert result.metrics["optimizer_steps"] == 1
    assert result.provenance[work_unit] == len(expected_reads)

    # The fixture head is affine and the fixture loss is mean squared error.
    inputs = torch.tensor(features, dtype=before[weight].dtype)
    error = inputs @ before[weight].T + before[bias] - 0.3 * inputs
    data_gradient = 2 * (error.T @ inputs) / error.numel()
    proximal_gradient = coefficient * (before[weight] - original_reference[weight])
    assert torch.count_nonzero(proximal_gradient) == before[weight].numel()
    (gradient,) = steps
    torch.testing.assert_close(gradient, data_gradient + proximal_gradient)
    assert not torch.equal(result.tensors[weight], before[weight])
    assert torch.equal(result.tensors[bias].view(torch.uint8), before[bias].view(torch.uint8))
    for tensors, saved in ((start.tensors, before), (reference, original_reference)):
        for name, tensor in tensors.items():
            assert tensor.grad is None
            assert torch.equal(tensor.detach().view(torch.uint8), saved[name].view(torch.uint8))
