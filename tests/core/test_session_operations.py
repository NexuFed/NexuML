import hashlib
import importlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import torch
from tensordict import TensorDict

from nexuml.core.base_layer import PipelineLayer
from nexuml.core.compiler import compile
from nexuml.core.components import LayerDefinition
from nexuml.core.discovery import data_source, layer
from nexuml.core.export import load_inference_package
from nexuml.core.policy import CompiledPolicy
from nexuml.core.scenario_registry import get_scenario_registry
from nexuml.core.types import DatasetSpec, LayerSpec, PolicyEvaluationSpec, ProcessEvaluationSpec
from nexuml.data.episode_sampling import EpisodeSchedule
from nexuml.training import (
    EnvironmentAssignment,
    EpisodeAssignment,
    EpisodeView,
    EnvironmentSamplingSpec,
    FitBudget,
    FitHistory,
    NexuSession,
    NumericalCheckpointStore,
    NumericalStart,
    ProximalObjective,
    SampleAssignment,
    SampleScope,
    SampleView,
    local_fit_manifest,
)
from nexuml.training.local_fit import (
    _decode_environment_plan,
    _encode_environment_plan,
    _sample_buffer_roles,
)
from physical_fixture import physical_ppo
from test_episode_sampling_fit import Episodes, Frames, _request
from test_local_fit import _interactive_example, recipe
from test_sample_local_fit import RowDataset, Rows
from nexuml.interaction.task_sampling import SceneTaskContract, SceneTaskSampling


@data_source("ordered-unit-episodes")
class OrderedEpisodes(Episodes):
    episode_view: EpisodeView | None = None

    def bind_episode_view(self, view):
        allowed = {"train": {1, 3}, "val": {4}, "test": {5}}
        if view.source_revision != "1" * 64 or set(view.episodes) - allowed[view.split]:
            raise ValueError("Unauthorized episode view")
        return self.model_copy(update={"episode_view": view})

    def build(self):
        assert self.episode_view is not None, "A scoped owner must bind before building"
        dataset = super().build()
        positions = [
            index
            for episode in self.episode_view.episodes
            for index in dataset.meta.index[dataset.meta["episode_index"] == episode]
        ]
        return dataset.take(positions)

    def episode_lengths(self, split):
        assert self.episode_view is not None, "A scoped owner must bind before metadata"
        assert split == self.episode_view.split
        return dict.fromkeys(self.episode_view.episodes, 4)


def _sample_scenario(root, seed=7):
    scenario = recipe(root)
    scenario.data.datasets = [DatasetSpec(source=Rows(), split_type="keep")]
    scenario.data.loader.shuffle_train = False
    scenario.training.seed = seed
    scenario.state_groups = {"model": ("stages.actor.*",)}
    return scenario


class SampleEvaluationObserver(PipelineLayer):
    sample_evaluation_buffers = ("count",)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._count_name = self.sample_evaluation_buffers[0]
        self.register_buffer(self._count_name, torch.zeros(()), persistent=False)

    def forward_tensor(self, x, y=None):
        count = self.get_buffer(self._count_name)
        count.add_(len(x))
        x.add_(count)
        y.zero_()
        return x

    def get_epoch_metrics(self, stage):
        return {"observer_count": self.get_buffer(self._count_name)}


@layer("test-sample-evaluation-observer")
class ObserverDefinition(LayerDefinition):
    def build(self, context):
        return SampleEvaluationObserver(**context.runtime_kwargs())


def _sample_scenario_with_observer(root):
    scenario = _sample_scenario(root)
    scenario.pipeline.stages["observer"] = [
        LayerSpec(
            component=ObserverDefinition(), keys_in=["observation"], keys_out=[], label_key="action"
        )
    ]
    return scenario


def test_sample_evaluation_buffers_stay_out_of_fit_and_checkpoint(tmp_path, monkeypatch):
    scenario = _sample_scenario_with_observer(tmp_path)
    scenario.training.metric_keys = ["observer_count"]
    session = NexuSession(scenario)
    start = session.describe().start
    train = session.sample_metadata("train").scope
    assignment = SampleAssignment(train, SampleView(train.source_revision, "train", (0, 1, 2, 3)))
    result = session.fit_once(
        assignment, start=start, budget=FitBudget(steps=1), seed=7, history=FitHistory()
    )
    assert result.provenance["optimizer_steps"] == 1
    assert result.history is not None
    assert not result.history.state.get("local_buffers")
    assert set(start.tensors) == set(result.tensors)

    pipeline = compile(scenario)
    (observer_name,) = _sample_buffer_roles(pipeline)
    assert _sample_buffer_roles(pipeline)[observer_name] == "evaluation_buffer"
    assert observer_name not in start.manifest["manifest"]["tensors"]
    assert observer_name not in result.history.tensors
    pipeline.load_state_dict(result.tensors, strict=True)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        pipeline.load_state_dict({**result.tensors, observer_name: torch.zeros(())}, strict=True)

    observer = next(value for stage, _, value in pipeline.iter_layers() if stage == "observer")
    inputs = TensorDict({"observation": torch.ones(3, 2)}, [3])
    labels = TensorDict({"action": torch.ones(3, 2)}, [3])
    observer.on_train_start()
    observer(inputs, labels)
    assert observer.count.item() == 0
    observer.on_validation_start()
    observer(inputs, labels)
    assert observer.count.item() == 3
    assert inputs["observation"].eq(1).all() and labels["action"].eq(1).all()
    observer.on_validation_end()
    observer(inputs, labels)
    assert observer.count.item() == 3
    observer.on_test_start()
    observer(inputs, labels)
    assert observer.count.item() == 6
    observer.on_test_end()
    observer.eval()
    observer(inputs, labels)
    assert observer.count.item() == 6

    heldout = session.sample_metadata("val").scope
    request = SampleAssignment(heldout, SampleView(heldout.source_revision, "val", (0, 1)))
    snapshot = start.with_tensors(result.tensors)
    first = session.evaluate_snapshot(snapshot=snapshot, request=request, seed=7)
    second = session.evaluate_snapshot(snapshot=snapshot, request=request, seed=7)
    assert first.metrics == second.metrics
    assert first.metrics["test/observer_count"] == 2

    monkeypatch.setattr(SampleEvaluationObserver, "sample_evaluation_buffers", ("another_count",))
    changed = session.describe().start
    assert (
        changed.manifest["manifest"]["architecture_sha256"]
        != start.manifest["manifest"]["architecture_sha256"]
    )
    assert changed.manifest["manifest"]["tensors"] == start.manifest["manifest"]["tensors"]


@pytest.mark.parametrize(
    "case, diagnostic",
    [
        ("batch_norm", "unqualified model buffers"),
        ("training_state", "unqualified model buffers"),
        ("persistent", "isolated evaluation observer"),
        ("grad", "isolated evaluation observer"),
        ("parameters", "isolated evaluation observer"),
        ("outputs", "isolated evaluation observer"),
        ("shared_outputs", "isolated evaluation observer"),
        ("forward", "isolated evaluation observer"),
        ("on_train_start", "isolated evaluation observer"),
        ("forward_hook", "isolated evaluation observer"),
        ("same_tensor", "cannot share tensor storage"),
        ("storage_view", "cannot share tensor storage"),
    ],
)
def test_sample_evaluation_buffer_admission_rejects_unqualified_state(tmp_path, case, diagnostic):
    pipeline = compile(_sample_scenario_with_observer(tmp_path))
    actor = next(value for stage, _, value in pipeline.iter_layers() if stage == "actor")
    observer = next(value for stage, _, value in pipeline.iter_layers() if stage == "observer")
    if case == "batch_norm":
        actor.norm = torch.nn.BatchNorm1d(2)
    elif case == "training_state":
        observer.sample_evaluation_buffers = ()
        observer.keys_out = ["observation"]
        inputs = TensorDict({"observation": torch.ones(1, 2)}, [1])
        labels = TensorDict({"action": torch.ones(1, 2)}, [1])
        observer.on_train_start()
        observer(inputs, labels)
        assert inputs["observation"].eq(2).all() and observer.count.item() == 1
    elif case == "persistent":
        observer.register_buffer("count", observer.count, persistent=True)
    elif case == "grad":
        observer.count.requires_grad_()
    elif case == "parameters":
        observer.weight = torch.nn.Parameter(torch.ones(2))
    elif case == "outputs":
        observer.keys_out = ["observation"]
    elif case == "shared_outputs":
        observer.shared_outputs = ["observation"]
    elif case in ("forward", "on_train_start"):
        setattr(observer, case, lambda *args: None)
    elif case == "forward_hook":
        observer.register_forward_pre_hook(lambda module, inputs: None)
    elif case == "same_tensor":
        actor.register_buffer("aliased_count", observer.count)
        actor.sample_immutable_buffers = ("aliased_count",)
    else:
        actor.weight_alias = torch.nn.Parameter(observer.count.view(1))
    with pytest.raises(ValueError, match=diagnostic):
        _sample_buffer_roles(pipeline)


def test_sample_evaluation_buffer_role_override_cannot_qualify_model(tmp_path, monkeypatch):
    class ForgedObserver(PipelineLayer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.register_buffer("count", torch.zeros(()), persistent=False)

        def declared_sample_buffers(self):
            return {"count": "evaluation_buffer"}

        def forward_tensor(self, x, y=None):
            self.count.add_(1)
            return x + self.count

    def build(self, context):
        return ForgedObserver(**context.runtime_kwargs())

    monkeypatch.setattr(ObserverDefinition, "build", build)
    scenario = _sample_scenario_with_observer(tmp_path)
    scenario.pipeline.stages["observer"][0].keys_out = ["observation"]
    RowDataset.reads.clear()
    with pytest.raises(ValueError, match="unqualified model buffers"):
        NexuSession(scenario).describe()
    assert not RowDataset.reads


@pytest.mark.parametrize("phase", ["validation", "test"])
def test_sample_evaluation_observer_cannot_override_phase_exit(tmp_path, monkeypatch, phase):
    monkeypatch.setattr(SampleEvaluationObserver, f"on_{phase}_end", lambda self: None)
    scenario = _sample_scenario_with_observer(tmp_path)
    RowDataset.reads.clear()
    with pytest.raises(ValueError, match="isolated evaluation observer"):
        NexuSession(scenario).describe()
    assert not RowDataset.reads


@pytest.mark.parametrize("direction", ["meta_in", "meta_out"])
def test_sample_evaluation_observer_cannot_share_metadata(tmp_path, direction):
    scenario = _sample_scenario_with_observer(tmp_path)
    observer = scenario.pipeline.stages["observer"][0]
    if direction == "meta_in":
        scenario.pipeline.stages["actor"][0].meta_out = {"input_sizes": "training_input"}
        observer.meta_in = {"training_sizes": "training_input"}
    else:
        observer.meta_out = {"count": "training_input"}
    RowDataset.reads.clear()
    with pytest.raises(ValueError, match="pipeline metadata"):
        NexuSession(scenario).describe()
    assert not RowDataset.reads


@pytest.mark.parametrize(
    "columns, expected",
    [
        (False, "distinct nonempty column names"),
        ((), "distinct nonempty column names"),
        (("row", False), "distinct nonempty column names"),
        (("row", "row"), "distinct nonempty column names"),
        (("not_present",), "sample identity column"),
        (("split",), "unique within the selected split"),
    ],
)
def test_sample_metadata_rejects_invalid_explicit_identities(tmp_path, columns, expected):
    session = NexuSession(_sample_scenario(tmp_path))
    RowDataset.reads.clear()
    with pytest.raises(ValueError, match=expected):
        session.sample_metadata("train", identity_columns=columns)
    assert not RowDataset.reads


@pytest.mark.parametrize("invalid", [None, ["not a scalar"]])
def test_sample_metadata_requires_nonnull_scalars_in_selected_split(tmp_path, monkeypatch, invalid):
    build = Rows.build

    def with_alternate(self):
        dataset = build(self)
        dataset.meta["alternate"] = [invalid, *(f"row-{i}" for i in range(1, len(dataset)))]
        return dataset

    monkeypatch.setattr(Rows, "build", with_alternate)
    session = NexuSession(_sample_scenario(tmp_path))
    RowDataset.reads.clear()
    assert session.sample_metadata("val", identity_columns=("alternate",)).count == 3
    with pytest.raises(ValueError, match="non-null scalar metadata"):
        session.sample_metadata("train", identity_columns=("alternate",))
    assert not RowDataset.reads


def test_sample_metadata_pins_explicit_columns_and_row_order(tmp_path, monkeypatch):
    build = Rows.build
    order = list(range(13))

    def with_canonical_identity(self):
        dataset = build(self)
        dataset.meta["source_dataset"] = "unit"
        dataset.meta["source_index"] = dataset.meta["row"]
        dataset.meta = dataset.meta.iloc[order].reset_index(drop=True)
        return dataset

    monkeypatch.setattr(Rows, "build", with_canonical_identity)
    session = NexuSession(_sample_scenario(tmp_path))
    RowDataset.reads.clear()
    default = session.sample_metadata("train")
    canonical = ("source_dataset", "source_index")
    assert default == session.sample_metadata("train", identity_columns=None)
    assert default.scope.identity_columns == canonical
    assert default.scope.identity_sha256 == SampleScope.metadata_sha256(
        canonical, [("unit", index) for index in range(9)]
    )
    alternate = session.sample_metadata("train", identity_columns=("row",))
    assert alternate.count == 9 and alternate.labels is None
    assert alternate.scope.identity_columns == ("row",)
    assert alternate.scope.source_revision == default.scope.source_revision
    assert alternate.scope.identity_sha256 == SampleScope.metadata_sha256(
        ("row",), [(index,) for index in range(9)]
    )
    forward = session.sample_metadata("train", identity_columns=("row", "source_index"))
    reverse = session.sample_metadata("train", identity_columns=("source_index", "row"))
    assert forward.scope.identity_sha256 != reverse.scope.identity_sha256

    order[0], order[1] = order[1], order[0]
    reordered = session.sample_metadata("train", identity_columns=("row",))
    assert reordered.scope.source_revision == alternate.scope.source_revision
    assert reordered.scope.identity_sha256 != alternate.scope.identity_sha256
    assignment = SampleAssignment(
        alternate.scope, SampleView(alternate.scope.source_revision, "train", (0,))
    )
    with pytest.raises(ValueError, match="sample identities or split order differ"):
        session.fit_once(
            assignment, start=session.describe().start, budget=FitBudget(steps=1), seed=7
        )
    assert not RowDataset.reads


@pytest.mark.parametrize(
    "kind, expected",
    [
        ("canonical", ("source_dataset", "source_index", "marker")),
        ("canonical_null_marker", ("source_dataset", "source_index")),
        ("canonical_duplicate_marker", ("source_dataset", "source_index")),
        ("sample_id", ("sample_id",)),
        ("duplicate_pair_with_sample_id", ("sample_id",)),
        ("label_only", None),
        ("duplicate_pair", None),
        ("duplicate_sample_id", None),
    ],
)
def test_required_sample_metadata_uses_source_keys_not_labels(
    tmp_path, monkeypatch, kind, expected
):
    build = Rows.build

    def with_metadata(self):
        dataset = build(self)
        has_canonical = kind.startswith("canonical")
        if has_canonical or kind in ("duplicate_pair", "duplicate_pair_with_sample_id"):
            dataset.meta["source_dataset"] = "unit"
            dataset.meta["source_index"] = dataset.meta["row"] if has_canonical else 0
        if "sample_id" in kind:
            dataset.meta["sample_id"] = (
                0 if kind == "duplicate_sample_id" else dataset.meta["row"] + 100
            )
        if has_canonical or kind in ("label_only", "duplicate_pair"):
            dataset.meta["marker"] = dataset.meta["row"]
            dataset.label_names = ["marker"]
        if kind == "canonical_null_marker":
            dataset.meta["marker"] = [None if row == 9 else str(row) for row in dataset.meta["row"]]
        if kind == "canonical_duplicate_marker":
            dataset.meta = dataset.meta.loc[:, [*dataset.meta, "marker"]]
        return dataset

    monkeypatch.setattr(Rows, "build", with_metadata)
    session = NexuSession(_sample_scenario(tmp_path))
    RowDataset.reads.clear()
    explicit = session.sample_metadata("val", identity_columns=("row",))
    assert (
        session.sample_metadata("val", identity_columns=("row",), require_identity=True) == explicit
    )
    assert explicit.scope.identity_sha256 == SampleScope.metadata_sha256(
        ("row",), [(9,), (10,), (11,)]
    )
    if kind == "canonical_null_marker":
        with pytest.raises(ValueError, match="non-null scalar metadata"):
            session.sample_metadata("val")
        with pytest.raises(ValueError, match="non-null scalar metadata"):
            session.sample_metadata("val", identity_columns=("marker",), require_identity=True)
        assert session.sample_metadata("train", require_identity=True) == session.sample_metadata(
            "train"
        )
    else:
        default = session.sample_metadata("val")
        assert session.sample_metadata("val", require_identity=False) == default
        if kind == "canonical_duplicate_marker":
            assert default.scope.identity_sha256 == SampleScope.metadata_sha256(
                ("source_dataset", "source_index", "marker"),
                [("unit", i, i, i) for i in range(9, 12)],
            )
    if expected is None:
        with pytest.raises(ValueError, match="(?i)sample identit"):
            session.sample_metadata("val", require_identity=True)
    else:
        required = session.sample_metadata("val", require_identity=True)
        assert required.scope.identity_columns == expected
        assert required.scope.source_revision == explicit.scope.source_revision
        if kind == "canonical":
            assert required == default
        elif kind in ("canonical_null_marker", "canonical_duplicate_marker"):
            assert required.scope.identity_sha256 == SampleScope.metadata_sha256(
                ("source_dataset", "source_index"), [("unit", i) for i in range(9, 12)]
            )
            if kind == "canonical_null_marker":
                labels = session.sample_metadata(
                    "val", require_identity=True, label_column="marker"
                ).labels
                assert labels is not None
                assert pd.isna(labels[0]) and labels[1:] == ("10", "11")
        else:
            assert required.scope.identity_sha256 == SampleScope.metadata_sha256(
                ("sample_id",), [(109,), (110,), (111,)]
            )
            assert "sample_id" not in default.scope.identity_columns
    assert not RowDataset.reads


def test_file_and_name_share_binding_and_exact_initial_state(tmp_path, monkeypatch):
    path = tmp_path / "scenario.py"
    path.write_text(
        "from pathlib import Path\n"
        "from test_session_operations import _sample_scenario\n"
        "def scenario(*, seed: int = 7):\n"
        "    return _sample_scenario(Path(__file__).parent, seed)\n"
    )

    def installed(*, seed: int = 7):
        return _sample_scenario(tmp_path, seed)

    registry = get_scenario_registry()
    monkeypatch.setattr(registry, "_loaded", True)
    monkeypatch.setitem(registry._registry, "unit-session", installed)
    RowDataset.reads.clear()
    file = NexuSession.from_file(
        path.name, project_root=tmp_path, parameters={"seed": 12}, fetch_missing=True
    )
    named = NexuSession.from_name("unit-session", parameters={"seed": 12}, fetch_missing=True)
    description = file.describe()
    assert description.start.manifest == named.describe().start.manifest
    assert description.start.manifest["base"].keys() == {"tensor_sha256"}
    assert description.assignment_kind == "sample"
    assert description.operations == ("describe", "fit", "evaluate", "export")
    assert description.budget_units == ("steps", "epochs")
    assert description.defaults["seed"] == 12
    assert description.state_groups["model"] == tuple(description.start.tensors)

    start = description.start
    parameter = next(
        name
        for name, entry in start.manifest["manifest"]["tensors"].items()
        if entry["role"] == "trainable_parameter"
    )
    tensors = {name: tensor.clone() for name, tensor in start.tensors.items()}
    tensors[parameter].add_(1)
    expected = start.with_tensors(tensors)
    explicit = file.describe(tensors=tensors)
    assert (
        explicit.start.manifest["base"]["tensor_sha256"] != start.manifest["base"]["tensor_sha256"]
    )
    assert explicit.start.manifest["manifest"] == start.manifest["manifest"]
    assert explicit.state_groups == description.state_groups
    tensors[parameter].add_(1)
    assert torch.equal(explicit.start.tensors[parameter], expected.tensors[parameter])
    assert explicit.start.manifest == expected.manifest

    with pytest.raises(ValueError, match="shape, dtype, layout or finiteness differs"):
        file.describe(tensors={**tensors, parameter: tensors[parameter].unsqueeze(0)})
    del tensors[parameter]
    with pytest.raises(ValueError, match="exactly the approved named tensors"):
        file.describe(tensors=tensors)
    assert not RowDataset.reads
    relocated = tmp_path / "copy"
    relocated.mkdir()
    shutil.copyfile(path, relocated / path.name)
    assert (
        NexuSession.from_file(path.name, project_root=relocated).describe().source_sha256
        == description.source_sha256
    )
    with pytest.raises(ValueError, match="outside"):
        NexuSession.from_file(path, project_root=relocated)
    with pytest.raises(ValueError, match="Invalid value"):
        NexuSession.from_name("unit-session", parameters={"seed": True})


def test_named_session_roots_path_without_rewriting_public_parameters(tmp_path, monkeypatch):
    root = tmp_path / "owner"
    root.mkdir()
    data = root / "data.bin"
    data.touch()
    monkeypatch.chdir(tmp_path)

    def installed(*, dataset: Path):
        assert dataset == data
        return _sample_scenario(tmp_path)

    registry = get_scenario_registry()
    monkeypatch.setattr(registry, "_loaded", True)
    monkeypatch.setitem(registry._registry, "unit-rooted-session", installed)
    RowDataset.reads.clear()
    session = NexuSession.from_name(
        "unit-rooted-session", parameters={"dataset": data.name}, input_root=root
    )
    assert session.scenario.scenario_parameters == {"dataset": data.name}
    assert not RowDataset.reads


def test_relocated_scenario_reloads_its_own_helpers_and_fingerprints_handoff(tmp_path):
    source = (
        "from pathlib import Path\n"
        "from test_session_operations import _sample_scenario\n"
        "from nexuml.core.types import PolicyHandoffSpec\n"
        "from .relative import BIAS\n"
        "def scenario():\n"
        "    from local_helper import SEED\n"
        "    spec = _sample_scenario(Path(__file__).parent, SEED + BIAS)\n"
        "    spec.policy_handoff = PolicyHandoffSpec(evaluation_file='evaluation.py')\n"
        "    return spec\n"
    )
    first, second = (tmp_path / name for name in ("first", "second"))
    for root in (first, second):
        root.mkdir()
        (root / "scenario.py").write_text(source)
        (root / "relative.py").write_text("BIAS = 1\n")
        (root / "local_helper.py").write_text("SEED = 7\n")
        (root / "evaluation.py").write_text("from .eval_helper import EVAL\n")
        (root / "eval_helper.py").write_text("EVAL = 1\n")

    def describe(root):
        return NexuSession.from_file("scenario.py", project_root=root).describe()

    initial = describe(first)
    assert describe(second).source_sha256 == initial.source_sha256
    (second / "local_helper.py").write_text("SEED = 9\n")
    changed = describe(second)
    assert changed.defaults["seed"] == 10
    assert changed.source_sha256 != initial.source_sha256
    assert describe(first).defaults["seed"] == 8
    (second / "eval_helper.py").write_text("EVAL = 2\n")
    assert describe(second).source_sha256 != changed.source_sha256


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.requires_gpu)])
def test_sample_fit_reference_history_and_evaluation_are_independent(tmp_path, device):
    session = NexuSession(_sample_scenario(tmp_path))
    start = session.describe().start
    with pytest.raises(ValueError, match="exactly"):
        start.with_tensors({})
    detached = {name: (value + 1).requires_grad_() for name, value in start.tensors.items()}
    name = next(iter(detached))
    objective = ProximalObjective({name: detached[name]}, 0.3, stacked_reduction=True)
    scope = session.sample_metadata("train").scope
    assignment = SampleAssignment(
        scope, SampleView(scope.source_revision, "train", (7, 2, 4, 1, 3))
    )
    budget = FitBudget(steps=1, exact_steps=True)
    plan = session.plan_fit(assignment, budget=budget, seed=19, device=device)
    assert plan.counts == {"step_limit": 1, "eligible_samples": 5}
    with pytest.raises(ValueError, match="Epoch limit"):
        session.plan_fit(assignment, budget=FitBudget(steps=3, epochs=1, exact_steps=True), seed=19)
    RowDataset.reads.clear()
    plain = session.fit_once(
        assignment, start=start, budget=budget, seed=19, device=device, plan=plan
    )
    assert plain.history is None
    assert set(RowDataset.reads) == {7, 2, 4, 1}
    changed = session.fit_once(
        assignment,
        start=start,
        budget=budget,
        seed=19,
        device=device,
        objective=objective,
        history=FitHistory(),
    )
    assert changed.history is not None
    store = NumericalCheckpointStore(tmp_path / "scratch-history")
    candidate = store.stage(changed.history, expected_previous=None)
    checkpoint = store.read_staged(candidate, expected_previous=None)
    torch.testing.assert_close(checkpoint.tensors, changed.history.tensors, rtol=0, atol=0)
    store.check_selected(None)
    with pytest.raises(ValueError, match="predecessor changed"):
        store.read_staged(candidate, expected_previous="0" * 64)
    assert not torch.equal(plain.tensors[name], changed.tensors[name])
    assert detached[name].grad is None
    assert changed.provenance["eligible_samples"] == 5
    assert changed.provenance["consumed_samples"] == 4
    snapshot = start.with_tensors(changed.tensors)
    resumed = dict(
        start=snapshot,
        budget=budget,
        seed=19,
        device=device,
        objective=objective,
        history=FitHistory(previous=checkpoint),
    )
    before = session.fit_once(assignment, **resumed)
    scope = session.sample_metadata("val").scope
    evaluation = session.evaluate_snapshot(
        snapshot=snapshot,
        request=SampleAssignment(scope, SampleView(scope.source_revision, "val", (2, 0, 1))),
        seed=3,
        device=device,
    )
    assert evaluation.samples == 3
    after = session.fit_once(assignment, **resumed)
    torch.testing.assert_close(before.tensors, after.tensors, rtol=0, atol=0)


def test_snapshot_export_has_strict_inference_and_no_private_source(tmp_path):
    scenario = _sample_scenario(tmp_path)
    session = NexuSession(scenario)
    snapshot = session.describe(include_source=False).start
    destination = tmp_path / "package"
    source_metadata = {"fixture_receipt": {"model_role": "accepted"}}
    assert (
        session.export_snapshot(snapshot, destination, source_metadata=source_metadata)
        == destination
    )
    pipeline, config, metadata = load_inference_package(destination)
    assert metadata["fixture_receipt"] == source_metadata["fixture_receipt"]
    assert not config.data.datasets and config.data.source is None
    assert not metadata["training_state_available"]
    original = compile(scenario)
    original.load_state_dict(snapshot.tensors, strict=True)
    x = TensorDict({"observation": torch.tensor([[0.3, 1.0]])}, [1])
    with torch.inference_mode():
        expected, _ = original.eval()(x.clone(), None)
        actual, _ = pipeline.eval()(x.clone(), None)
    torch.testing.assert_close(expected["prediction"], actual["prediction"], rtol=0, atol=0)
    with pytest.raises(FileExistsError, match="new destination"):
        session.export_snapshot(snapshot, destination)


def test_policy_snapshot_reload_and_fixed_input_without_collection(tmp_path, monkeypatch):
    scenario, _ = _interactive_example()
    monkeypatch.setattr(
        type(scenario.interaction.environment),
        "build",
        lambda *args, **kwargs: pytest.fail("Inference export built a simulator"),
    )
    session = NexuSession(scenario)
    start = session.describe(include_source=False).start
    package = session.export_snapshot(start, tmp_path / "policy")
    loaded, _, metadata = load_inference_package(package)
    assert metadata["artifact_kind"] == "policy"
    assert not metadata["training_state_available"]
    original = CompiledPolicy.from_pipeline(compile(scenario))
    original.load_state_dict(start.tensors, strict=True)
    obs = TensorDict({"observation": torch.zeros((1, 15))}, [1])
    with torch.inference_mode():
        expected = original.eval()(obs.clone())
        actual = loaded.eval()(obs.clone())
    assert actual.keys() == expected.keys()
    for name in expected.keys():
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


@pytest.mark.parametrize("concurrent", [False, True])
def test_export_never_publishes_an_incomplete_or_colliding_directory(
    tmp_path, monkeypatch, concurrent
):
    from nexuml.core import export

    session = NexuSession(_sample_scenario(tmp_path))
    destination = tmp_path / "target"
    publish = export._publish_package_directory

    def race(staged, output):
        assert not output.exists()
        if concurrent:
            output.mkdir()
            return publish(staged, output)
        raise InterruptedError("stopped before atomic publication")

    monkeypatch.setattr(export, "_publish_package_directory", race)
    error = FileExistsError if concurrent else InterruptedError
    with pytest.raises(error):
        session.export_snapshot(session.describe().start, destination)
    assert destination.exists() is concurrent
    if concurrent:
        assert not list(destination.iterdir())
    assert not list(tmp_path.glob(".snapshot-*"))


def test_episode_assignment_does_not_read_heldout_or_train_implicitly(tmp_path):
    scenario = _request(tmp_path)["trusted_recipe"]
    scenario.data.datasets[0].source = Episodes(root=str(tmp_path), heldout_first=True)
    session = NexuSession(scenario)
    start = session.describe().start
    Frames.reads.clear()
    result = session.fit_once(
        EpisodeAssignment(), start=start, budget=FitBudget(steps=2), seed=7, history=FitHistory()
    )
    assert result.history is not None
    assert result.provenance["eligible_episodes"] == 4
    assert result.provenance["consumed_windows"] == 16
    assert {split for _, _, split in Frames.reads} == {"train"}


def test_empty_episode_assignment_preserves_the_declared_corpus(tmp_path, monkeypatch):
    scenario = _request(tmp_path)["trusted_recipe"]
    monkeypatch.setattr(Episodes, "episode_tasks", lambda *_: {1: "push"}, raising=False)
    monkeypatch.setattr(Episodes, "metadata_revision", lambda *_: "1" * 64, raising=False)
    monkeypatch.setattr(
        Episodes, "bind_episode_view", lambda *_: pytest.fail("A full corpus was narrowed")
    )
    session = NexuSession(scenario)
    assert session.describe().source_revision == "1" * 64
    result = session.fit_once(
        EpisodeAssignment(), start=session.describe().start, budget=FitBudget(steps=1), seed=7
    )
    assert result.provenance["eligible_episodes"] == 4
    assert result.provenance["consumed_windows"] == 8


def test_episode_receipt_counts_the_restored_tail_then_resets_the_offset():
    schedule = EpisodeSchedule(
        [("push", [0, 1, 2]), ("region", [3, 4]), ("pick", [5])],
        {"push": 1, "region": 1, "pick": 1},
        {"push": (1, 3), "region": (1, 2), "pick": (1, 1)},
    )
    counts = schedule.summarize_consumption({0: 3, 1: 3}, start_window=2)
    assert counts["push"] == {
        "eligible_episodes": 1,
        "eligible_windows": 3,
        "requested_draws_per_epoch": 1,
        "scheduled_draws_per_epoch": 1,
        "completed_draws": 1,
        "partial_draws": 1,
        "consumed_windows": 4,
    }
    assert counts["region"]["completed_draws"] == 1
    assert counts["region"]["consumed_windows"] == 2
    assert counts["pick"]["consumed_windows"] == 0
    for offset in (-1, 6, 7, True):
        with pytest.raises(ValueError, match="outside"):
            schedule.summarize_consumption({0: 1}, start_window=offset)
    with pytest.raises(ValueError, match="outside"):
        schedule.summarize_consumption({0: 4}, start_window=3)


def test_legacy_episode_history_uses_prebound_view_and_worker_execution(tmp_path, monkeypatch):
    scenario = _request(tmp_path)["trusted_recipe"]
    view = EpisodeView(source_revision="1" * 64, split="train", episodes=(1,))
    scenario.data.datasets[0].source = OrderedEpisodes(root=str(tmp_path), episode_view=view)
    scenario.data.loader.episode_sampling.draws = 4
    scenario.data.loader.batch_size = 2
    scenario.training.accelerator = "gpu"
    scenario.training.devices = 2
    scenario.training.strategy = "ddp"
    scenario.training.precision = "16-mixed"
    session = NexuSession(scenario)
    initial = compile(scenario).state_dict()
    private = (next(name for name in initial if name.endswith(".bias")),)
    numerical = local_fit_manifest(scenario, initial)
    settings = {
        "start": NumericalStart(initial, numerical),
        "budget": FitBudget(steps=1),
        "seed": 7,
        "device": "cpu",
    }
    history = FitHistory.for_legacy_dataset(private_trainable_names=private)
    assignment = EpisodeAssignment()
    with pytest.raises(ValueError, match="explicit placement"):
        session.fit_once(assignment, history=history, **settings)
    with pytest.raises(ValueError, match="admitted prebound"):
        session.fit_once(
            EpisodeAssignment(view), history=history, use_worker_device=True, **settings
        )
    with pytest.raises(ValueError, match="requires a typed sample or episode assignment"):
        session.fit_once(
            EnvironmentAssignment(), history=history, use_worker_device=True, **settings
        )
    with pytest.raises(ValueError, match="pipeline state scope"):
        session.fit_once(
            EpisodeAssignment(),
            history=history,
            use_worker_device=True,
            **{**settings, "start": replace(settings["start"], state_scope="actor")},
        )

    effective_placement = []
    fit = NexuSession.fit

    def observe_fit(session, *args, **kwargs):
        config = session.scenario.training
        effective_placement.append(
            (config.accelerator, config.devices, config.strategy, config.precision)
        )
        return fit(session, *args, **kwargs)

    monkeypatch.setattr(NexuSession, "fit", observe_fit)
    result = session.fit_once(assignment, history=history, use_worker_device=True, **settings)
    checkpoint = result.history
    assert checkpoint is not None
    assert checkpoint.profile == "episode-state-v1"
    assert (checkpoint.steps, checkpoint.epochs) == (1, 0)
    assert "local_parameters" in checkpoint.state

    store = NumericalCheckpointStore(tmp_path / "private")
    saved = store.stage(checkpoint, expected_previous=None)
    store.promote(saved, expected_previous=None)
    store.check_selected(saved)
    resumed_history = FitHistory.for_legacy_dataset(
        previous=store.load(saved), private_trainable_names=private
    )
    rebound = {**settings, "start": settings["start"].with_tensors(result.tensors)}
    changed = scenario.model_copy(deep=True)
    changed.data.datasets[0].source = OrderedEpisodes(
        root=str(tmp_path), episode_view=view.model_copy(update={"episodes": (3,)})
    )
    Frames.reads.clear()
    with pytest.raises(ValueError, match="Incompatible private episode checkpoint"):
        NexuSession(changed).fit_once(
            assignment, history=resumed_history, use_worker_device=True, **rebound
        )
    assert not Frames.reads
    resumed = session.fit_once(
        assignment, history=resumed_history, use_worker_device=True, **rebound
    )
    assert resumed.history is not None
    assert resumed.history.contract_sha256 == checkpoint.contract_sha256
    assert (resumed.history.steps, resumed.history.epochs) == (2, 1)
    assert effective_placement == [("cpu", 1, "auto", "32-true")] * 2

    assert result.provenance["precision"] == "32-true"
    assert scenario.training.accelerator == "gpu"
    assert (scenario.training.devices, scenario.training.strategy, scenario.training.precision) == (
        2,
        "ddp",
        "16-mixed",
    )
    torch.testing.assert_close(resumed.tensors[private[0]], initial[private[0]], rtol=0, atol=0)


def test_legacy_history_does_not_authorize_fit_once_snapshots(tmp_path, monkeypatch):
    scenario = recipe(tmp_path, robot=True)
    scenario.data.loader.episode_sampling = _request(tmp_path)[
        "trusted_recipe"
    ].data.loader.episode_sampling
    view = EpisodeView(source_revision="1" * 64, split="train", episodes=(1,))
    scenario.data.datasets[0].source = OrderedEpisodes(root=str(tmp_path), episode_view=view)
    scenario.policy_evaluation = PolicyEvaluationSpec(episodes=1, process=ProcessEvaluationSpec())
    scenario.training.snapshot_every_n_steps = 1
    scenario.validate_offline_snapshots()
    session = NexuSession(scenario)
    initial = compile(scenario).state_dict()
    numerical = local_fit_manifest(scenario, initial)

    class ObservedFit(RuntimeError):
        pass

    def observe_runtime(self, scenario, **kwargs):
        assert scenario.training.snapshot_every_n_steps is None
        raise ObservedFit

    monkeypatch.setattr(NexuSession, "__init__", observe_runtime)
    with pytest.raises(ObservedFit):
        session.fit_once(
            EpisodeAssignment(),
            start=NumericalStart(initial, numerical),
            budget=FitBudget(steps=1),
            seed=7,
            history=FitHistory.for_legacy_dataset(),
        )
    assert scenario.training.snapshot_every_n_steps == 1


def test_explicit_episode_assignment_binds_before_reads_and_preserves_order(tmp_path):
    scenario = _request(tmp_path)["trusted_recipe"]
    scenario.data.datasets[0].source = OrderedEpisodes(root=str(tmp_path))
    scenario.data.loader.episode_sampling = None
    scenario.data.loader.batch_size = 8
    session = NexuSession(scenario)
    start = session.describe(include_source=False).start
    Frames.reads.clear()
    with pytest.raises(ValueError, match="Epoch limit"):
        session.plan_fit(
            EpisodeAssignment(EpisodeView(source_revision="1" * 64, split="train", episodes=(1,))),
            budget=FitBudget(steps=2, epochs=1, exact_steps=True),
            seed=7,
        )
    with pytest.raises(ValueError, match="Unauthorized episode view"):
        session.fit_once(
            EpisodeAssignment(EpisodeView(source_revision="1" * 64, split="train", episodes=(0,))),
            start=start,
            budget=FitBudget(steps=1),
            seed=7,
        )
    assert not Frames.reads
    assigned = EpisodeAssignment(
        EpisodeView(source_revision="1" * 64, split="train", episodes=(3, 1))
    )
    result = session.fit_once(assigned, start=start, budget=FitBudget(steps=1), seed=7)
    assert result.provenance["eligible_episodes"] == 2
    assert Frames.reads[-8:] == [
        (episode, frame, "train") for episode in (3, 1) for frame in range(4)
    ]
    Frames.reads.clear()
    report = session.evaluate_snapshot(
        start.with_tensors(result.tensors),
        EpisodeAssignment(EpisodeView(source_revision="1" * 64, split="val", episodes=(4,))),
        seed=11,
        batch_size=2,
    )
    assert report.samples == 4 and report.provenance["split"] == "val"
    assert set(Frames.reads) == {(4, frame, "val") for frame in range(4)}


def test_single_environment_plan_without_task_catalogue_rejects_stale_geometry(monkeypatch):
    scenario, _ = _interactive_example()
    environment = type(scenario.interaction.environment)
    monkeypatch.setattr(environment, "validate_training", lambda *args, **kwargs: None)
    monkeypatch.setattr(environment, "build", lambda *args, **kwargs: pytest.fail("Plan collected"))
    scenario.training.accelerator = "cpu"
    session = NexuSession(scenario)
    start = session.describe().start
    assignment = EnvironmentAssignment()
    budget = FitBudget(transitions=384)
    plan = session.plan_fit(assignment, budget=budget, seed=7)
    assert plan.counts == {"transitions": 384, "rollout_batches": 3}
    with pytest.raises(TypeError):
        plan.counts["transitions"] = 128
    edited = replace(plan, counts={"transitions": 128, "rollout_batches": 1})
    with pytest.raises(ValueError, match="current scenario"):
        session.fit_once(assignment, start=start, budget=budget, seed=7, plan=edited)
    with pytest.raises(ValueError, match="whole rollouts"):
        session.plan_fit(assignment, budget=FitBudget(transitions=200), seed=7)
    scenario.training.frames_per_batch = 256
    with pytest.raises(ValueError, match="current scenario"):
        session.fit_once(assignment, start=start, budget=budget, seed=7, plan=plan)


def test_environment_plan_cannot_borrow_valid_bounds_from_another_assignment(monkeypatch):
    scenario, _ = _interactive_example()
    provider = type(scenario.interaction.environment)
    monkeypatch.setattr(provider, "validate_training", lambda *args, **kwargs: None)
    monkeypatch.setattr(provider, "build", lambda *args, **kwargs: pytest.fail("Plan collected"))
    monkeypatch.setattr(
        provider,
        "describe_scene_tasks",
        lambda *_: SceneTaskContract(
            choices=("push", "region"), observation="observation", offset=0
        ),
    )
    scenario.training.accelerator = "cpu"
    session = NexuSession(scenario)
    start = session.describe().start
    push = EnvironmentAssignment(EnvironmentSamplingSpec(unit="transition", weights={"push": 1}))
    region = EnvironmentAssignment(
        EnvironmentSamplingSpec(unit="transition", weights={"push": 0, "region": 1})
    )
    budget = FitBudget(transitions=128)
    first = session.plan_fit(push, budget=budget, seed=7)
    other = session.plan_fit(region, budget=budget, seed=7)
    totals = {"transitions": 128, "rollout_batches": 1}
    assert first.counts == {**totals, "planned_transitions/push": 128}
    assert other.counts == {**totals, "planned_transitions/region": 128}
    rounded = EnvironmentAssignment(
        EnvironmentSamplingSpec(
            unit="transition", weights={"push": 1000, "region": 1}, rounding="largest_remainder"
        )
    )
    mixed = session.plan_fit(rounded, budget=budget, seed=7)
    assert mixed.counts == {
        **totals,
        "planned_transitions/push": 128,
        "planned_transitions/region": 0,
    }
    unsupported = EnvironmentAssignment(
        EnvironmentSamplingSpec(unit="transition", weights={"unsupported": 1})
    )
    with pytest.raises(ValueError, match="unauthorized scene task"):
        session.plan_fit(unsupported, budget=budget, seed=7)
    swapped = replace(
        first,
        counts=other.counts,
        _bounds_sha256=other._bounds_sha256,
        _environment=other._environment,
    )
    with pytest.raises(ValueError, match="current scenario"):
        session.fit_once(push, start=start, budget=budget, seed=7, plan=swapped)

    lanes = scenario.training.collector.num_envs_per_collector
    observed_region = TensorDict(
        {"observation": torch.tensor([[0.0, 1.0]]).repeat(lanes, 1)}, batch_size=[lanes]
    )
    reset = torch.ones(lanes, dtype=torch.bool)
    with pytest.raises(ValueError, match="authorized one-hot task"):
        first._environment[3].reset(observed_region, reset)
    with pytest.raises(ValueError, match="fixed transition allocation"):
        mixed._environment[3].reset(observed_region, reset)


@pytest.mark.parametrize("kind", ["single", "sequence", "transition", "reset"])
def test_environment_plan_codec_preserves_planned_execution(monkeypatch, kind):
    scenario = physical_ppo()
    scenario.training.accelerator = "auto"
    environment = scenario.interaction.environment
    provider = type(environment)
    monkeypatch.setattr(provider, "validate_training", lambda *args, **kwargs: None)
    monkeypatch.setattr(provider, "validate_local_task_sequence", lambda *args: None)
    monkeypatch.setattr(provider, "build", lambda *args, **kwargs: pytest.fail("Plan collected"))
    choices = ("push", "region", "unused")
    if kind == "single":
        assignment = EnvironmentAssignment()
    elif kind == "sequence":
        assignment = EnvironmentAssignment(
            EnvironmentSamplingSpec(unit="transition", weights={"push": 1, "region": 1}),
            {name: environment.model_copy(update={"task": name}) for name in choices[:2]},
        )
    else:
        contract = SceneTaskContract(choices=choices, observation="observation", offset=2)
        scenario.interaction.environment = environment.model_copy(update={"scene_tasks": contract})
        assignment = EnvironmentAssignment(
            EnvironmentSamplingSpec(unit=kind, weights={"push": 3, "region": 1})
        )
    session = NexuSession(scenario)
    budget = FitBudget(transitions=256)
    plan = session.plan_fit(assignment, budget=budget, seed=7)
    body = _encode_environment_plan(plan)
    worker_plan = session.plan_fit(assignment, budget=budget, seed=7, use_worker_device=True)
    assert _encode_environment_plan(worker_plan) == body
    module = importlib.import_module("nexuml.training.local_fit")
    monkeypatch.setattr(module, "_plan_environment", lambda *args: pytest.fail("Plan recomputed"))
    monkeypatch.setattr(
        SceneTaskSampling, "__init__", lambda *args: pytest.fail("Lanes recomputed")
    )
    restored = _decode_environment_plan(
        body,
        expected_sha256=hashlib.sha256(body).hexdigest(),
        scenario=scenario,
        assignment=assignment,
        budget=budget,
        seed=7,
        device="cpu",
        overrides=None,
    )
    expected = {"transitions": 256, "rollout_batches": 2}
    settings, segments, tasks, scene, provenance = restored._environment
    assert (settings.seed, settings.total_frames, settings.frames_per_batch) == (7, 256, 128)
    if kind == "sequence":
        expected.update({"planned_transitions/push": 128, "planned_transitions/region": 128})
        assert [(name, item.seed, item.total_frames) for name, item in segments] == [
            ("push", 7, 128),
            ("region", 135, 128),
        ]
        assert tasks == {"push": 128, "region": 128}
        assert scene is None and "task_set_sha256" in provenance
    elif kind == "single":
        assert not segments and tasks is scene is None and not provenance
    else:
        assert not segments and tasks is None
        assert scene.plan.choices == choices and scene.plan.seed == 7
        assert (scene._width, scene._observation, scene._offset) == (8, "observation", 2)
        if kind == "transition":
            expected.update({"planned_transitions/push": 192, "planned_transitions/region": 64})
            assert scene.plan.weights == (3, 1, 0)
            assert scene.plan.slots == (1, 1, 0, 0, 0, 0, 0, 0)
        else:
            assert scene.plan.weights == (1, 1 / 3, 0) and scene.plan.slots is None
        assert scene._counts is scene._active is scene._allowed is scene._expected is None
        assert provenance["sampling"]["unit"] == kind
    assert restored.counts == expected
    assert _encode_environment_plan(restored) == body


def test_worker_placement_requires_an_explicit_opt_in_at_each_operation(monkeypatch):
    scenario = physical_ppo()
    scenario.training.accelerator = "gpu"
    provider = type(scenario.interaction.environment)
    monkeypatch.setattr(provider, "validate_training", lambda *args, **kwargs: None)
    monkeypatch.setattr(provider, "rollout_scope", lambda *_: pytest.fail("Fit entered the scene"))
    session = NexuSession(scenario)
    start = session.describe().start
    assignment = EnvironmentAssignment()
    settings = {"budget": FitBudget(transitions=256), "seed": 7}
    fit_settings = {**settings, "start": start}

    with pytest.raises(ValueError, match="explicit placement"):
        session.plan_fit(assignment, **settings)
    plan = session.plan_fit(assignment, **settings, use_worker_device=True)
    assert plan.counts == {"transitions": 256, "rollout_batches": 2}
    assert scenario.training.accelerator == plan._environment[0].accelerator == "gpu"
    with pytest.raises(ValueError, match="explicit placement"):
        session.fit_once(assignment, **fit_settings, plan=plan)
    body = _encode_environment_plan(plan)
    with pytest.raises(ValueError, match="explicit placement"):
        _decode_environment_plan(
            body,
            expected_sha256=hashlib.sha256(body).hexdigest(),
            scenario=scenario,
            assignment=assignment,
            **settings,
            device="cpu",
            overrides=None,
        )

    for operation, options in ((session.plan_fit, settings), (session.fit_once, fit_settings)):
        with pytest.raises(ValueError, match="must be a boolean"):
            operation(assignment, **options, use_worker_device=1)
        with pytest.raises(ValueError, match="one explicit 'cuda:N' device"):
            operation(assignment, **options, device="mps", use_worker_device=True)
    with monkeypatch.context() as visibility:
        visibility.setattr(torch.cuda, "is_available", lambda: False)
        with pytest.raises(ValueError, match="not available"):
            session.plan_fit(assignment, **settings, device="cuda:0", use_worker_device=True)
        visibility.setattr(torch.cuda, "is_available", lambda: True)
        visibility.setattr(torch.cuda, "device_count", lambda: 1)
        with pytest.raises(ValueError, match="current scenario, assignment or geometry"):
            session.fit_once(
                assignment, **fit_settings, device="cuda:0", plan=plan, use_worker_device=True
            )

    with monkeypatch.context() as placement:
        placement.setattr(scenario.training, "devices", 2)
        with pytest.raises(ValueError, match="explicit placement"):
            session.plan_fit(assignment, **settings, use_worker_device=True)
    with monkeypatch.context() as precision:
        precision.setattr(scenario.training, "precision", "16-mixed")
        with pytest.raises(ValueError, match="single-device, full precision"):
            session.fit_once(assignment, **fit_settings, plan=plan, use_worker_device=True)


@pytest.mark.parametrize("kind", ["sample", "episode"])
def test_worker_placement_is_unavailable_for_dataset_work(tmp_path, kind):
    if kind == "sample":
        scenario = _sample_scenario(tmp_path)
        assignment = SampleAssignment(
            SampleScope("unit", "train"), SampleView("unit", "train", (0,))
        )
    else:
        scenario = _request(tmp_path)["trusted_recipe"]
        assignment = EpisodeAssignment()
    session = NexuSession(scenario)
    start = session.describe(include_source=False).start
    settings = {"budget": FitBudget(steps=1), "seed": 7, "use_worker_device": True}
    with pytest.raises(ValueError, match="requires an environment assignment"):
        session.plan_fit(assignment, **settings)
    with pytest.raises(ValueError, match="requires an environment assignment"):
        session.fit_once(assignment, start=start, **settings)


def test_environment_plan_codec_rejects_tampering_and_stale_assignment_before_launch(monkeypatch):
    scenario = physical_ppo()
    scenario.training.accelerator = "auto"
    environment = scenario.interaction.environment
    provider = type(environment)
    monkeypatch.setattr(provider, "validate_training", lambda *args, **kwargs: None)
    monkeypatch.setattr(provider, "build", lambda *args, **kwargs: pytest.fail("Plan collected"))
    scenario.interaction.environment = environment.model_copy(
        update={
            "scene_tasks": SceneTaskContract(
                choices=("push", "region"), observation="observation", offset=2
            )
        }
    )
    assignment = EnvironmentAssignment(
        EnvironmentSamplingSpec(unit="transition", weights={"push": 1, "region": 1})
    )
    budget = FitBudget(transitions=256)
    body = _encode_environment_plan(
        NexuSession(scenario).plan_fit(assignment, budget=budget, seed=7)
    )
    digest = hashlib.sha256(body).hexdigest()
    inputs = dict(
        scenario=scenario,
        assignment=assignment,
        budget=budget,
        seed=7,
        device="cpu",
        overrides=None,
    )
    with pytest.raises(ValueError, match="bytes differ from approval"):
        _decode_environment_plan(b"not JSON", expected_sha256=digest, **inputs)
    with pytest.raises(ValueError, match="Invalid environment fit plan payload"):
        _decode_environment_plan(b"{}", expected_sha256=hashlib.sha256(b"{}").hexdigest(), **inputs)
    version, bounds, fields = json.loads(body)
    unsupported = json.dumps([version + 1, bounds, fields]).encode()
    with pytest.raises(ValueError, match="Unsupported environment fit plan version"):
        _decode_environment_plan(
            unsupported, expected_sha256=hashlib.sha256(unsupported).hexdigest(), **inputs
        )
    slots = fields[5][0]["slots"]
    push, region = slots.index(0), slots.index(1)
    slots[push], slots[region] = slots[region], slots[push]
    changed = json.dumps([version, bounds, fields]).encode()
    changes = (
        {
            "assignment": replace(
                assignment, sampling=EnvironmentSamplingSpec(unit="transition", weights={"push": 1})
            )
        },
        {"seed": 8},
        {"device": "cuda:0"},
        {"budget": FitBudget(transitions=128)},
    )
    module = importlib.import_module("nexuml.training.local_fit")
    with monkeypatch.context() as simulated_placement:
        simulated_placement.setattr(module, "_device_placement", lambda _: ("gpu", 1))
        with pytest.raises(ValueError, match="current scenario, assignment or geometry"):
            _decode_environment_plan(
                changed, expected_sha256=hashlib.sha256(changed).hexdigest(), **inputs
            )
        for change in changes:
            with pytest.raises(ValueError, match="current scenario, assignment or geometry"):
                _decode_environment_plan(body, expected_sha256=digest, **{**inputs, **change})
