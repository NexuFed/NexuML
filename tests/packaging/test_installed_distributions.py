import importlib.metadata
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    "NEXUML_INSTALLED_DIST_TEST" not in os.environ,
    reason="installed distribution environment was not requested",
)


def _assert_no_source_paths() -> None:
    source_roots = {Path("src").resolve(), Path("library/src").resolve()}
    assert source_roots.isdisjoint(Path(path).resolve() for path in sys.path if path)


def _expected_version() -> str:
    return (
        os.environ.get("NEXUML_EXPECTED_VERSION")
        or tomllib.loads(Path("pyproject.toml").read_text())["project"]["version"]
    )


def test_core_distribution() -> None:
    _assert_no_source_paths()
    with pytest.raises(importlib.metadata.PackageNotFoundError):
        importlib.metadata.distribution("nexuml-library")

    import nexuml
    import torch.nn as nn

    assert nexuml.__version__ == importlib.metadata.version("nexuml") == _expected_version()
    assert nexuml.nn_module(nn.Identity).factory == "torch.nn.modules.linear:Identity"
    subprocess.run([sys.executable, "-I", "-m", "nexuml", "--help"], check=True)


def test_library_distribution() -> None:
    _assert_no_source_paths()
    assert (
        importlib.metadata.version("nexuml-library")
        == importlib.metadata.version("nexuml")
        == _expected_version()
    )
    entry_points = importlib.metadata.entry_points(group="nexuml.libraries")
    base = next((entry for entry in entry_points if entry.name == "base"), None)
    assert base is not None and base.value == "nexuml_library"
    base.load()

    from nexuml.core.discovery import Scanner

    scanner = Scanner()
    scanner.scan_package("nexuml_library")
    discovered = {(item.kind, item.key) for item in scanner.items}
    assert {("layer", "LinearEncoder"), ("scenario", "cifar-resnet")} <= discovered

    from nexuml.data.creator import NexuDataCreator
    from nexuml.data.loaders.definitions import TorchLoader
    from nexuml_library.scenarios.data.synthetic import synthetic_vector_data

    data_spec = synthetic_vector_data(feature_shape=(4,), num_samples=12)
    assert isinstance(data_spec.loader.backend, TorchLoader)

    data_module = NexuDataCreator().build(data_spec, default_batch_size=4)
    data_module.setup("fit")
    features, targets = next(iter(data_module.train_dataloader()))
    assert features.batch_size == (4,)
    assert features["features"].shape == (4, 4)
    assert targets is not None
    assert targets["reconstruction_target"].shape == (4, 4)


def test_library_discovery_does_not_import_robotics() -> None:
    _assert_no_source_paths()
    # Runtime discovery needs declared dependencies, unlike metadata-only artifact checks.
    code = """
import importlib.abc, importlib.util, sys
from pathlib import Path
root = Path(sys.prefix).resolve()
blocked = {'lerobot', 'newton', 'mujoco', 'jax', 'rclpy', 'omni', 'pxr', 'torchrl', 'gymnasium'}
attempts = []
class BlockNative(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        name = fullname.split('.')[0]
        if name in blocked or name.startswith(('isaaclab', 'isaacsim')):
            attempts.append(fullname)
            raise AssertionError('unexpected native import: ' + fullname)
sys.meta_path.insert(0, BlockNative())
import nexuml, nexuml_library
assert Path(nexuml.__file__).resolve().is_relative_to(root)
assert Path(nexuml_library.__file__).resolve().is_relative_to(root)
from nexuml.core.scenario_registry import get_scenario_registry
from nexuml.data.export import LeRobotBackend, get_export_backend
assert get_export_backend("lerobot") is LeRobotBackend
assert get_export_backend("lerobot_lance") is not get_export_backend("lance")
assert LeRobotBackend.__module__.startswith("nexuml_library.")
registry = get_scenario_registry()
assert registry.get('isaac-cartpole-ppo')().interaction is not None
mujoco = registry.get('mujoco-cartpole-ppo')().interaction.environment
assert mujoco.env_name == 'InvertedPendulum-v5'
assert 'mujoco-humanoid-ppo' not in registry.list()
custom = registry.get('isaac-custom-direct-cartpole-ppo')().interaction
module = 'nexuml_library.scenarios.reinforcement.native_tasks.centering_cartpole'
assert custom.environment.task.startswith(module + ':')
task_module = importlib.util.find_spec(module)
assert task_module and Path(task_module.origin).resolve().is_relative_to(root)
assert module not in sys.modules
assert importlib.util.find_spec('nexuml_isaac_tasks') is None
assert not blocked.intersection(sys.modules)
assert not attempts, attempts
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    assert result.returncode == 0, result.stdout + result.stderr
