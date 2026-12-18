"""Named CLI run paths, isolation and continuation."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from nexuml.cli.run_directory import configure_run, run_logging
from nexuml.core.types import ExportSpec, LoggingSpec, MLflowSpec, ScenarioSpec, TensorBoardSpec


@pytest.mark.parametrize("tensorboard_dir", [".experiments/tensorboard", "metrics/tensorboard"])
def test_run_logging_roots_local_paths_only(tmp_path, monkeypatch, tensorboard_dir):
    monkeypatch.setenv("NEXUML_LOGS_ROOT", str(tmp_path / "other"))
    root = tmp_path / "named"
    settings = LoggingSpec(
        tensorboard=TensorBoardSpec(log_dir=tensorboard_dir),
        mlflow=MLflowSpec(tracking_uri="sqlite:.experiments/robotics.db"),
    )
    logging = run_logging(settings, root)
    assert logging.tensorboard.log_dir == str(root / tensorboard_dir)
    assert logging.mlflow.tracking_uri == f"sqlite:///{root / '.experiments/robotics.db'}"
    assert settings.tensorboard.log_dir == tensorboard_dir
    settings.tensorboard.log_dir = str(tmp_path / "absolute")
    settings.mlflow.tracking_uri = "https://example.invalid"
    logging = run_logging(settings, root)
    assert logging.tensorboard.log_dir == settings.tensorboard.log_dir
    assert logging.mlflow.tracking_uri == settings.mlflow.tracking_uri
    assert run_logging(None, root) is None


def test_run_claim_is_exclusive_and_resume_keeps_existing_policy(tmp_path):
    root = tmp_path / "named"

    def claim(_):
        scenario = ScenarioSpec(name="test", exports=[ExportSpec()])
        try:
            configure_run(scenario, root, resumed=False)
        except FileExistsError:
            return None
        return scenario

    with ThreadPoolExecutor(max_workers=2) as executor:
        scenarios = [scenario for scenario in executor.map(claim, range(2)) if scenario is not None]
    assert len(scenarios) == 1
    scenario = scenarios[0]
    policy = Path(scenario.exports[0].output)
    policy.mkdir()
    (policy / "metadata.json").write_text("original")
    configure_run(scenario, root, resumed=True)
    assert Path(scenario.exports[0].output).parent == root
    assert Path(scenario.exports[0].output) != policy
    assert (policy / "metadata.json").read_text() == "original"
